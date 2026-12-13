"""Refine saved DA3 predictions with bundle adjustment (VGGT or RoMa v2 tracks + pycolmap).

Usage (from anywhere; paths are resolved relative to the repo root):
    uv run scripts/run_tto_ba.py <src work dir> <dst work dir> [overrides ...]

    uv run scripts/run_tto_ba.py workspace/evaluation/DA3-SMALL workspace/evaluation/DA3-SMALL-ba datasets=hiroom
    uv run scripts/run_tto_ba.py workspace/evaluation/DA3-SMALL workspace/evaluation/DA3-SMALL-ba-roma datasets=hiroom tracker=roma

tracker=roma needs RoMa v2 (the submodule third_party/RoMaV2, installed by `uv sync` like the other submodules).
Scenes already in <dst work dir>/metric_results are skipped, so use a new <dst work dir> for every setting.

Outputs go to <dst work dir>, mirroring <src work dir> with only the new data:
    model_results/    refined extrinsics and intrinsics per scene (mini_npz/results.npz, with DA3's depth and conf
                      copied over) and gt_meta.npz, so that scripts/eval_tto.py can score pose and reconstruction
    metric_results/   <dataset>_ba.json: the evaluator's pose metrics, with the timings added per scene
                      (not _pose.json, which eval_tto.py writes itself)
"""

import contextlib
import io
import json
import os
import shutil
import sys
import time

# Fragmentation of the CUDA allocator wastes memory on the 8-10 GB GPUs; must be set before CUDA init
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import cv2
import numpy as np
import pycolmap
import torch
from scipy.spatial.transform import Rotation, Slerp
from depth_anything_3.bench.evaluator import Evaluator
from depth_anything_3.bench.utils import compute_pose
from depth_anything_3.utils.geometry import as_homogeneous
from vggt.dependency.np_to_pycolmap import batch_np_matrix_to_pycolmap
from vggt.dependency.track_predict import predict_tracks
from vggt.utils.geometry import unproject_depth_map_to_point_map

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DEFAULTS = {
    "datasets": "",  # comma-separated, default: all in <src>/model_results
    "max_scenes": 0,  # per dataset, 0 = all
    "scenes": "",  # comma-separated scene names, default: all
    "tracker": "vggsfm",  # roma, or none (DA3's own prediction, scored by the same pipeline as a baseline)
    "roma_setting": "precise",  # RoMa's default; turbo, fast, base or precise
    "query_frames": 8,
    "max_query_pts": 4096,
    "max_points": 163840,  # tracker chunk size, lower it if memory runs out
    "fine_tracking": True,
    "autocast": True,  # run the VGGSfM tracker in bf16 (fp16 before Ampere) like VGGT's demo; false = fp32
    "max_reproj": 8.0,  # px at 1024
    "min_inliers": 64,  # per frame, BA is skipped below this
    "loss": "trivial",  # BA loss: trivial, soft_l1 or cauchy
    "loss_scale": 1.0,  # px
    "vis_thresh": 0.2,
    "extra_queries": 0,  # roma: extra query frames for frames that the others see poorly
    "min_visible": 256,  # roma: visible tracks a frame needs to not become a query
    "shared_camera": False,
    "camera": "pinhole",  # pinhole, or radial: one shared radial distortion parameter, estimated by BA (ETH3D's lenses are strongly distorted)
    "refine_focal": True,  # false = BA keeps DA3's focal length
    "pairs": 0,  # roma: match each query only to its k most covisible frames (by DA3's geometry), 0 = all
    "frame_queries": 0,  # roma: match each frame only to its m most covisible query frames (every frame keeps tracks), 0 = off; extra queries use `pairs`
    "query_offset": 0,  # roma: shift the query frames by this many frames
    "depth_fit": "none",  # how the depth follows the refined cameras: none = ratio of the camera spreads, median = same, robust to stray cameras, scene / frame / grid = fitted to BA's triangulated points (one scale / one per frame / a smooth correction per frame)
    "fit_grid": 8,  # depth_fit=grid: nodes per side of the log-depth correction grid of each frame
    "fit_ridge": 10.0,  # depth_fit=grid: pull of each node toward the frame's median scale, in tracks
    "reject": 0.0,  # > 0: frames whose refined camera is further than this many times the median deviation from DA3's get DA3's camera
    "cache_tracks": "",  # directory: save the tracks of every scene there and reuse them, so BA-only settings don't re-track
    "shrink": 0.0,  # blend the refined cameras toward DA3's after BA (0 = off, 1 = DA3's cameras)
    "seed": 0,
    "metric_file": "ba",  # metric_results/<dataset>_<metric_file>.json; "pba" is what scripts/plot_compute.py reads
}

# pycolmap's BA and reconstruction logs are very verbose
pycolmap.logging.minloglevel = 2


def parse_overrides(overrides):
    """key=value pairs, converted to the type of the default."""
    cfg = dict(DEFAULTS)
    for o in overrides:
        key, _, value = o.partition("=")
        if key not in DEFAULTS:
            sys.exit(f"unknown override {key!r}, expected one of {list(DEFAULTS)}")
        default = DEFAULTS[key]
        cfg[key] = value.lower() == "true" if isinstance(default, bool) else type(default)(value)
    return cfg


def track(image_files, pred, cfg, device):
    """Track keypoints through the scene, initialised with DA3's depth and poses."""
    depth, conf, ext, K = pred["depth"], pred["conf"], pred["extrinsics"], pred["intrinsics"]
    N, H, W = depth.shape
    L = max(H, W)  # the tracker needs square images

    imgs = np.stack([cv2.resize(cv2.imread(str(f))[..., ::-1], (W, H), interpolation=cv2.INTER_AREA) for f in image_files])
    images = torch.zeros(N, 3, L, L)
    images[:, :, :H, :W] = torch.from_numpy(imgs).permute(0, 3, 1, 2).float() / 255

    points = unproject_depth_map_to_point_map(depth[..., None], ext, K)
    conf_sq = np.ones((N, L, L), np.float32);       conf_sq[:, :H, :W] = conf
    points_sq = np.zeros((N, L, L, 3), np.float32); points_sq[:, :H, :W] = points

    # VGGT's demo runs the tracker in bf16 (fp16 before Ampere)
    if device.type == "cuda" and cfg["autocast"]:
        autocast = torch.autocast("cuda", dtype=torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16)
    else:
        autocast = contextlib.nullcontext()
    # the tracker prints per query frame
    with torch.no_grad(), autocast, contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        tracks, vis, _, points3d, colors = predict_tracks(
            images.to(device), conf=conf_sq, points_3d=points_sq, keypoint_extractor="aliked+sp",
            max_query_pts=cfg["max_query_pts"], query_frame_num=min(cfg["query_frames"], N),
            max_points_num=cfg["max_points"], fine_tracking=cfg["fine_tracking"])
    return tracks, vis, points3d, colors, L


def adjust(pred, tracks, vis, points3d, colors, L, cfg):
    """Bundle-adjust cameras and points on the tracks: (extrinsics, intrinsics, #points, depth scales or None), None if too few inliers."""
    N = len(tracks)
    rec, _ = batch_np_matrix_to_pycolmap(
        points3d, pred["extrinsics"], pred["intrinsics"], tracks, np.array([L, L]), masks=vis > cfg["vis_thresh"],
        max_reproj_error=cfg["max_reproj"] * L / 1024, min_inlier_per_frame=cfg["min_inliers"],
        shared_camera=cfg["shared_camera"], camera_type="SIMPLE_PINHOLE", points_rgb=colors)
    if rec is None:
        return None
    if cfg["camera"] == "radial":
        for cam in rec.cameras.values():  # VGGT's converter only builds SIMPLE_PINHOLE
            params = list(cam.params)
            cam.model = pycolmap.CameraModelId.SIMPLE_RADIAL
            cam.params = params + [0.0]
    opts = pycolmap.BundleAdjustmentOptions()
    opts.print_summary = False
    opts.refine_extra_params = cfg["camera"] == "radial"
    opts.loss_function_type = getattr(pycolmap.LossFunctionType, cfg["loss"].upper())
    opts.loss_function_scale = cfg["loss_scale"]
    opts.refine_focal_length = cfg["refine_focal"]
    pycolmap.bundle_adjustment(rec, opts)

    ext = np.stack([rec.images[i + 1].cam_from_world.matrix() for i in range(N)]).astype(np.float32)
    cams = [rec.cameras[rec.images[i + 1].camera_id] for i in range(N)]
    K = np.stack([[[c.params[0], 0, c.params[1]], [0, c.params[0], c.params[2]], [0, 0, 1]] for c in cams]).astype(np.float32)
    ratios = depth_ratios(rec, pred["depth"], cfg["depth_fit"], cfg["fit_grid"], cfg["fit_ridge"]) if cfg["depth_fit"] in ("scene", "frame", "grid") else None
    if cfg["shrink"] > 0 or cfg["reject"] > 0:
        ext, K, s = shrink_to_da3(pred, ext, K, cfg["shrink"], cfg["reject"])
        if ratios is not None:
            ratios = ratios * s  # the depth moves with the cameras into DA3's frame
    return ext, K, rec.num_points3D(), ratios


def track_depths(rec, depth):
    """Per frame: pixel positions of the tracks BA triangulated, their depth in BA's frame and DA3's depth there."""
    N, H, W = depth.shape
    out = []
    for i in range(N):
        image = rec.images[i + 1]
        R_t = image.cam_from_world.matrix()
        xs, ys, zb, zd = [], [], [], []
        for p in image.points2D:
            if not p.has_point3D():
                continue
            x, y = p.xy
            xi, yi = int(round(x)), int(round(y))
            if 0 <= xi < W and 0 <= yi < H and depth[i, yi, xi] > 0:
                z = R_t[2, :3] @ rec.points3D[p.point3D_id].xyz + R_t[2, 3]
                if z > 0:
                    xs.append(x), ys.append(y), zb.append(z), zd.append(depth[i, yi, xi])
        out.append(tuple(np.array(v, np.float64) for v in (xs, ys, zb, zd)))
    return out


def fit_grid(xs, ys, logr, H, W, G, ridge):
    """Smooth log-depth correction [H, W]: bilinear G x G grid, ridge regression toward the median, one outlier-trimmed refit."""
    gx, gy = xs / (W - 1) * (G - 1), ys / (H - 1) * (G - 1)
    x0, y0 = np.clip(gx.astype(int), 0, G - 2), np.clip(gy.astype(int), 0, G - 2)
    fx, fy = gx - x0, gy - y0
    B = np.zeros((len(xs), G * G))
    rows = np.arange(len(xs))
    for dx, dy, w in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
        np.add.at(B, (rows, (y0 + dy) * G + x0 + dx), w)
    m = np.median(logr)
    keep = np.ones(len(xs), bool)
    for _ in range(2):
        g = np.linalg.solve(B[keep].T @ B[keep] + ridge * np.eye(G * G), B[keep].T @ logr[keep] + ridge * m)
        res = logr - B @ g
        keep = np.abs(res - np.median(res)) < 3 * (1.4826 * np.median(np.abs(res - np.median(res))) + 1e-6)
    grid = torch.from_numpy(g.reshape(1, 1, G, G).astype(np.float32))
    return torch.nn.functional.interpolate(grid, size=(H, W), mode="bilinear", align_corners=True)[0, 0].numpy()


def depth_ratios(rec, depth, mode, G=8, ridge=10.0):
    """What takes DA3's depth to the depth of BA's 3D points: a scale per frame [N], or a correction map per frame [N, H, W] for mode grid."""
    N, H, W = depth.shape
    data = track_depths(rec, depth)
    logr = [np.log(zb / zd) for _, _, zb, zd in data]
    scene = np.median(np.concatenate(logr)) if any(len(r) for r in logr) else 0.0
    if mode == "scene":
        return np.full(N, np.exp(scene), np.float32)
    if mode == "frame":
        return np.exp([np.median(r) if len(r) >= 50 else scene for r in logr]).astype(np.float32)
    maps = [np.exp(fit_grid(xs, ys, r, H, W, G, ridge)) if len(r) >= 50 else np.full((H, W), np.exp(scene)) for (xs, ys, _, _), r in zip(data, logr)]
    return np.stack(maps).astype(np.float32)


def centres(ext):
    """Camera centres of world-to-camera [N, 3, 4] matrices."""
    return -np.einsum("nji,nj->ni", ext[:, :3, :3], ext[:, :3, 3])


def to_da3_frame(pred, ext):
    """The refined cameras in DA3's world frame (similarity fit, robust to stray cameras): rotations, centres, scale."""
    old = pred["extrinsics"]
    # new -> DA3 world rotation Q: R_new Q^T ~ R_old for every frame
    u, _, vt = np.linalg.svd(np.einsum("nji,njk->ik", ext[:, :3, :3], old[:, :3, :3]))
    Q = (u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt).T
    c_new, c_old = centres(ext), centres(old)
    q = c_new @ Q.T
    q -= np.median(q, 0)  # median after the rotation, so that both clouds are centred in DA3's frame
    d = c_old - np.median(c_old, 0)
    s = float(np.median(np.linalg.norm(d, axis=1)) / max(np.median(np.linalg.norm(q, axis=1)), 1e-12))
    return ext[:, :3, :3] @ Q.T, s * q + np.median(c_old, 0), s


def shrink_to_da3(pred, ext, K, w, reject=0.0):
    """Blend the refined cameras toward DA3's by weight w (frames beyond `reject` times the median deviation: all the way).

    Returns the cameras in DA3's world frame, the intrinsics and the scale of the move into that frame."""
    old = pred["extrinsics"]
    R_al, c_al, s = to_da3_frame(pred, ext)
    c_old = centres(old)
    dev = np.linalg.norm(c_al - c_old, axis=1)
    wi = np.full(len(ext), w)
    if reject > 0:
        wi[dev > reject * max(np.median(dev), 1e-9)] = 1.0
    out = np.zeros_like(ext)
    for i in range(len(ext)):
        rots = Rotation.from_matrix([R_al[i], old[i, :3, :3]])
        R = Slerp([0, 1], rots)(wi[i]).as_matrix()
        c = (1 - wi[i]) * c_al[i] + wi[i] * c_old[i]
        out[i, :3, :3], out[i, :3, 3] = R, -R @ c
    K = K.copy()
    if w > 0:
        K[:, 0, 0] = K[:, 1, 1] = np.exp((1 - w) * np.log(K[:, 0, 0]) + w * np.log(pred["intrinsics"][:, 0, 0]))
    return out, K, s


def depth_scale(ext_old, ext_new, robust=False):
    """BA fixes the scene scale freely, so the refined cameras can be a different size than DA3's: ratio of their spreads.

    The spread is dominated by a single stray camera (one scene: 1.5e6x), robust=True uses the median distance to the median centre."""
    old, new = centres(ext_old), centres(ext_new)
    if robust:
        return float(np.median(np.linalg.norm(new - np.median(new, 0), axis=1)) / max(np.median(np.linalg.norm(old - np.median(old, 0), axis=1)), 1e-9))
    return float(np.linalg.norm(new - new.mean(0)) / max(np.linalg.norm(old - old.mean(0)), 1e-9))


def refine_scene(image_files, pred, cfg, device, cache_file=None):
    """Track and adjust one scene; falls back to DA3's poses if BA is skipped."""
    # the query keypoints are subsampled at random
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])

    # same keys for every scene, so that the evaluator's mean works
    info = {"num_frames": len(pred["depth"]), "num_tracks": 0, "num_points": 0, "track_s": 0.0, "ba_s": 0.0, "opt_s": 0.0, "peak_mem_gib": 0.0, "ba": 0}
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    if cfg["tracker"] == "none":
        return pred["extrinsics"], pred["intrinsics"], info, None
    start = time.perf_counter()
    if cache_file and os.path.exists(cache_file):
        c = np.load(cache_file)
        tracks, vis, points3d, colors, L = c["tracks"], c["vis"], c["points3d"], c["colors"], int(c["L"])
        start -= float(c["track_s"])  # the tracking time of the run that made the cache
    elif cfg["tracker"] == "roma":
        from tracks_roma import track_roma

        tracks, vis, points3d, colors, L = track_roma(image_files, pred, cfg, device)
    else:
        # the tracker's memory scales with max_points, so halve it until the scene fits
        while True:
            try:
                tracks, vis, points3d, colors, L = track(image_files, pred, cfg, device)
                break
            except torch.cuda.OutOfMemoryError:
                if cfg["max_points"] <= 2560:
                    raise
                cfg = dict(cfg, max_points=cfg["max_points"] // 2)
                torch.cuda.empty_cache()
                print(f"[run_tto_ba] tracker out of memory, retrying with max_points={cfg['max_points']}")
    if device.type == "cuda":
        torch.cuda.synchronize()
        info["peak_mem_gib"] = torch.cuda.max_memory_allocated() / 2**30
    info.update(num_tracks=int(tracks.shape[1]), track_s=time.perf_counter() - start)
    if cache_file and not os.path.exists(cache_file):
        os.makedirs(os.path.dirname(cache_file), exist_ok=True)
        np.savez(cache_file, tracks=tracks, vis=vis, points3d=points3d, colors=colors, L=L, track_s=info["track_s"])

    start = time.perf_counter()
    result = adjust(pred, tracks, vis, points3d, colors, L, cfg)
    info.update(ba_s=time.perf_counter() - start)
    info["opt_s"] = info["track_s"] + info["ba_s"]  # the column compare_tto.py shows
    if result is None:
        return pred["extrinsics"], pred["intrinsics"], info, None
    ext, K, num_points, ratios = result
    info.update(num_points=num_points, ba=1)
    return ext, K, info, ratios


def main():
    if len(sys.argv) < 3 or sys.argv[1].startswith("-"):
        sys.exit(__doc__)
    src, dst, cfg = sys.argv[1], sys.argv[2], parse_overrides(sys.argv[3:])
    sys.stdout.reconfigure(line_buffering=True)  # per-scene lines show up in redirected logs
    os.chdir(REPO_ROOT)

    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    results_dir = os.path.join(src, "model_results")
    datasets = [d for d in cfg["datasets"].split(",") if d] or sorted(os.listdir(results_dir))

    for dataset in datasets:
        data_dir = os.path.join(results_dir, dataset)
        metric_path = os.path.join(dst, "metric_results", f"{dataset}_{cfg['metric_file']}.json")
        metrics = json.load(open(metric_path)) if os.path.exists(metric_path) else {}
        metrics.pop("mean", None)  # recomputed after every scene, so an interrupted run can be resumed

        scenes = sorted(os.path.dirname(p) for p, _, _ in os.walk(data_dir) if os.path.basename(p) == "unposed")
        for i, scene_dir in enumerate(scenes[: cfg["max_scenes"] or None]):
            scene = os.path.relpath(scene_dir, data_dir)
            if cfg["scenes"] and scene not in cfg["scenes"].split(","):
                continue
            if scene in metrics:
                continue
            exports = os.path.join(scene_dir, "unposed", "exports")
            gt = dict(np.load(os.path.join(exports, "gt_meta.npz"), allow_pickle=True))
            pred = dict(np.load(os.path.join(exports, "mini_npz", "results.npz")))

            try:
                cache = os.path.join(cfg["cache_tracks"], dataset, scene + ".npz") if cfg["cache_tracks"] else None
                ext, K, info, ratios = refine_scene(gt["image_files"], pred, cfg, device, cache)
            except Exception as e:  # not stored, so a rerun retries it
                print(f"[run_tto_ba] {dataset} {i + 1}/{len(scenes)} {scene} FAILED: {e!r}")
                torch.cuda.empty_cache()
                continue

            out = os.path.join(dst, "model_results", dataset, scene, "unposed", "exports", "mini_npz")
            os.makedirs(out, exist_ok=True)
            # the evaluator takes the scale from the poses, so DA3's depth has to follow the rescaling of the cameras
            np.savez(os.path.join(out, "results.npz"), depth=pred["depth"] * ((ratios[:, None, None] if ratios.ndim == 1 else ratios) if ratios is not None else depth_scale(pred["extrinsics"], ext, cfg["depth_fit"] == "median")), conf=pred["conf"], extrinsics=ext, intrinsics=K)
            shutil.copy(os.path.join(exports, "gt_meta.npz"), os.path.join(out, "..", "gt_meta.npz"))

            # same pose metric and json format as the evaluator
            pose = compute_pose(torch.from_numpy(as_homogeneous(ext)), torch.from_numpy(as_homogeneous(gt["extrinsics"])))
            metrics[scene] = Evaluator._to_float_dict({**pose, **info})
            Evaluator._dump_json(metric_path, {**metrics, "mean": Evaluator._mean_of_dicts(metrics.values())})
            print(f"[run_tto_ba] {dataset} {i + 1}/{len(scenes)} {scene}: {metrics[scene]}")


if __name__ == "__main__":
    main()
