"""Gradient-based photometric TTO in the latent state of Solv3R (jgkwak/solv3r).

Usage (from anywhere; paths are resolved relative to the repo root):
    .venv/bin/python scripts/run_tto_latent.py <src work dir> <dst work dir> [key=value ...]
    # src: a Solv3R run of run_bench.py (e.g. workspace/evaluation/solv3r_C4), dst: e.g. workspace/tto/solv3r_C4/lat_it25
    .venv/bin/python scripts/run_tto_latent.py workspace/evaluation/solv3r_C4 workspace/tto/solv3r_C4/lat_it25 calls=4 iters=25 subset=dev

Per scene: encode the images and run `calls` solver calls (as run_bench.py did), then optimise a residual delta on the
state z (Adam) so that the depth and cameras decoded from z + delta make each frame, warped into its nearest
neighbours, match in intensity (grey Huber, blur levels 4, 2, 1 px, `iters` Adam steps each). Every step decodes only
the frames it needs through the heads with gradients (camera head of the sources and their neighbours, depth head of
the sources). Cameras come from the camera head's pose encoding (differentiable); the rays fit of the benchmark protocol
is not, so `auc*_init` (the saved prediction, rays fit) and `auc*_before` (the same state, pose encoding) both appear.

Outputs mirror run_tto_pba.py (model_results/, metric_results/<dataset>_pba.json), so eval_tto.py and plot_compute.py
read them. Finished scenes are skipped. Untested code: tune lr first on a few scenes.
"""

import json
import math
import os
import shutil
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "third_party", "solv3r"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from depth_anything_3.bench.evaluator import Evaluator
from depth_anything_3.bench.utils import compute_pose
from depth_anything_3.utils.geometry import as_homogeneous
import run_tto_pba as pba
from run_tto_pba import DEV, gaussian_blur, huber, vgg_features
from solv3r import Solv3R, load_images
from solv3r.model import autocast
from solv3r.network.cameras import pose_enc_to_extri_intri

DEFAULTS = {
    "subset": "",  # dev | held-out | "" (then datasets, max_scenes, first_scene, scenes)
    "datasets": "",
    "max_scenes": 0,
    "first_scene": 0,
    "scenes": "",
    "calls": 16,  # solver calls before the TTO (the C of the source run)
    "iters": 25,  # Adam steps per blur level
    "lr": 3e-3,  # Adam learning rate of delta, in units of the RMS of z
    "sources": 6,  # source frames per step
    "nbrs": 3,  # neighbours per source (nearest camera centres of the initial decode)
    "stride": 4,  # pixel stride of the loss grid
    "huber": 0.1,  # Huber threshold on intensity in [0, 1]
    "features": "grey",  # grey | vgg (feature-metric: VGG16 features, PCA-reduced to feat_dim channels)
    "feat_dim": 8,
    "occ": 0.0,  # > 0: occlusion test of the loss (relative depth, as run_tto_pba's occ_thresh)
    "tto_cams": False,  # fix the cameras to those of the output-space photometric TTO (T = 25) of the saved prediction and optimise the depth only
    "reg": 0.0,  # > 0: reg x mean |log depth - log initial depth| (keeps the depth near the start)
    "seed": 0,
    "save": True,
}
SIGMAS = (4.0, 2.0, 1.0)


def parse_overrides(overrides):
    cfg = dict(DEFAULTS)
    for o in overrides:
        key, _, value = o.partition("=")
        if key not in DEFAULTS:
            sys.exit(f"unknown override {key!r}, expected one of {list(DEFAULTS)}")
        default = DEFAULTS[key]
        cfg[key] = value.lower() == "true" if isinstance(default, bool) else type(default)(value)
    return cfg


def camera_poses(model, z, ctx, idx):
    """c2w [R|t] [n, 3, 4] and intrinsics [n, 3, 3] of views idx from the camera head (differentiable)."""
    with autocast():
        pose_enc = model.net.camera_head(model.net.ray_head.tokens(z[idx], ctx.pos[idx])[:, 0])
    ext, K = pose_enc_to_extri_intri(pose_enc[None].float(), (ctx.H, ctx.W))
    return ext[0], K[0]


def depth_maps(model, z, ctx, idx):
    """Depth [n, H, W] of views idx from the depth head (differentiable)."""
    net = model.net
    with autocast():
        out, _ = net.depth_head(z[idx], H=ctx.H, W=ctx.W, patch_start_idx=net.patch_start_idx, pos=ctx.pos[idx])
    return torch.exp(out.movedim(1, -1)[..., 0].float().clamp(max=15.0))


def photo_loss(grey, depth, ext, K, src_pos, nbr_pos, stride, c):
    """Mean Huber residual of the sources' pixels warped into their neighbours. grey [S, D, H, W] (all frames of the
    scene; D = 1 intensities, or D feature channels), depth [n_src, H, W]; ext and K are those of the views listed in
    src_pos / nbr_pos (rows of ext and K)."""
    H, W = depth.shape[-2:]
    ys, xs = torch.meshgrid(torch.arange(stride // 2, H, stride, device=depth.device), torch.arange(stride // 2, W, stride, device=depth.device), indexing="ij")
    pix = torch.stack([xs + 0.5, ys + 0.5, torch.ones_like(xs, dtype=torch.float)], 0).float().flatten(1)  # [3, n]
    total, count = 0.0, 0.0
    for a, (i, js) in enumerate(zip(src_pos, nbr_pos)):
        d = depth[a][ys, xs].flatten()
        cam = torch.linalg.solve(K[i], pix) * d  # [3, n] in the source camera
        world = ext[i, :, :3] @ cam + ext[i, :, 3:]
        ref = grey[i][:, ys, xs].flatten(1)  # [D, n]
        for j, g_j in js:
            cam_j = ext[j, :, :3].T @ (world - ext[j, :, 3:])
            uvw = K[j] @ cam_j
            z = uvw[2]
            uv = uvw[:2] / z.clamp_min(1e-3)
            grid = torch.stack([uv[0] / W * 2 - 1, uv[1] / H * 2 - 1], -1)[None, None]
            val = F.grid_sample(g_j[None], grid, mode="bilinear", padding_mode="zeros", align_corners=False)[0, :, 0, :]  # [D, n]
            ok = ((z > 1e-3) & (grid[0, 0, :, 0].abs() < 1) & (grid[0, 0, :, 1].abs() < 1)).float()
            total = total + (huber(ref - val, c) * ok).sum()
            count = count + ok.sum() * ref.shape[0]
    return total / count.clamp_min(1.0)


def photo_loss_occ(grey, depth, ext, K, src_pos, nbr_pos, stride, c, ndepth, occ):
    """run_tto_latent.photo_loss with an occlusion test: a source pixel is skipped when its depth in the neighbour exceeds the neighbour's own
    depth map there by more than the factor 1 + occ (run_tto_pba's occ_thresh). ndepth [rows of ext, H, W]: the neighbours' (frozen) depth."""
    H, W = depth.shape[-2:]
    ys, xs = torch.meshgrid(torch.arange(stride // 2, H, stride, device=depth.device), torch.arange(stride // 2, W, stride, device=depth.device), indexing="ij")
    pix = torch.stack([xs + 0.5, ys + 0.5, torch.ones_like(xs, dtype=torch.float)], 0).float().flatten(1)
    total, count = 0.0, 0.0
    for a, (i, js) in enumerate(zip(src_pos, nbr_pos)):
        d = depth[a][ys, xs].flatten()
        world = ext[i, :, :3] @ (torch.linalg.solve(K[i], pix) * d) + ext[i, :, 3:]
        ref = grey[i][:, ys, xs].flatten(1)
        for j, g_j in js:
            uvw = K[j] @ (ext[j, :, :3].T @ (world - ext[j, :, 3:]))
            z = uvw[2]
            uv = uvw[:2] / z.clamp_min(1e-3)
            grid = torch.stack([uv[0] / W * 2 - 1, uv[1] / H * 2 - 1], -1)[None, None]
            val = F.grid_sample(g_j[None], grid, mode="bilinear", padding_mode="zeros", align_corners=False)[0, :, 0, :]
            dj = F.grid_sample(ndepth[j][None, None], grid, mode="bilinear", padding_mode="zeros", align_corners=False)[0, 0, 0]
            ok = ((z > 1e-3) & (grid[0, 0, :, 0].abs() < 1) & (grid[0, 0, :, 1].abs() < 1) & (z.detach() < dj * (1 + occ))).float()
            total = total + (pba.huber(ref - val, c) * ok).sum()
            count = count + ok.sum() * ref.shape[0]
    return total / count.clamp_min(1.0)


def refine_scene(image_files, pred, cfg, model, device):
    torch.manual_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    images = load_images([str(f) for f in image_files])
    S, _, H, W = images.shape
    assert pred["depth"].shape == (S, H, W), (pred["depth"].shape, (S, H, W))

    if cuda:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    ctx = model.encode(images)
    z0 = model.solve(ctx, calls=cfg["calls"]).detach()
    if cuda:
        torch.cuda.synchronize()
    solve_s = time.perf_counter() - t0

    maps0 = images.to(device).mean(1, keepdim=True) if cfg["features"] == "grey" else vgg_features(images.to(device), cfg["feat_dim"])
    levels = [gaussian_blur(maps0, s).cpu() for s in SIGMAS]  # on the CPU: 100 frames of 8 channels x 3 levels are 1.8 GB; each step moves the frames it needs
    del maps0
    z0f = z0.float()
    scale = z0f.pow(2).mean().sqrt()
    all_idx = torch.arange(S, device=device)

    def decode_all(delta):
        z = z0f + scale * delta
        parts = []
        with torch.no_grad(), autocast():
            for i in range(0, S, 8):  # chunks of 8 views: all 100 at once do not fit in 10 GB
                parts.append(model.net.decode(z[i : i + 8], H, W, ctx.pos[i : i + 8]))
            out = {k: torch.cat([p[k] for p in parts]) for k in ("depth", "depth_conf", "pose_enc")}
            ext, K = pose_enc_to_extri_intri(out["pose_enc"][None].float(), (H, W))
        return out, ext[0], K[0]

    delta = torch.zeros_like(z0f, requires_grad=True)
    t1 = time.perf_counter()
    out0, ext0, K0 = decode_all(delta.detach())
    tto = None
    if cfg["tto_cams"]:  # cameras (and the depth of the occlusion test) of the output-space TTO
        tto, _, _ = pba.refine_scene(image_files, pred, pba.parse_overrides(["iters=25"]), device)
        if cuda:
            torch.cuda.empty_cache()
        ext_fix = torch.from_numpy(np.linalg.inv(as_homogeneous(tto["extrinsics"]))[:, :3]).float().to(device)
        K_fix = torch.from_numpy(tto["intrinsics"]).float().to(device)
    depth_ref = torch.from_numpy(tto["depth"] if tto is not None else out0["depth"][..., 0].float().cpu().numpy()).float().to(device)  # occlusion test
    depth_init = out0["depth"][..., 0].float()
    with torch.no_grad():  # neighbours: nearest camera centres of the initial decode (or of the TTO)
        centres = (ext_fix if tto is not None else ext0)[:, :, 3]
        dist = torch.cdist(centres, centres) + torch.eye(S, device=device) * 1e9
        nbr_of = dist.topk(min(cfg["nbrs"], S - 1), largest=False).indices.cpu().numpy()
    opt = torch.optim.Adam([delta], lr=cfg["lr"])
    hist = []
    n_src = min(cfg["sources"], S)
    for level, g in enumerate(levels):
        for it in range(cfg["iters"]):
            src = np.sort(rng.choice(S, n_src, replace=False))
            used = sorted(set(src.tolist()) | set(nbr_of[src].flatten().tolist()))
            pos_of = {v: p for p, v in enumerate(used)}
            used_t = torch.tensor(used, device=device)
            src_t = torch.tensor(src, device=device)
            z = z0f + scale * delta
            ext, K = (ext_fix[used_t], K_fix[used_t]) if tto is not None else camera_poses(model, z, ctx, used_t)
            depth = depth_maps(model, z, ctx, src_t)
            gu = g[used_t.cpu()].to(device)
            nbr_pos = [[(pos_of[int(j)], gu[pos_of[int(j)]]) for j in nbr_of[s]] for s in src]
            args = (gu, depth, ext, K, [pos_of[int(s)] for s in src], nbr_pos, cfg["stride"], cfg["huber"])
            loss = photo_loss_occ(*args, depth_ref[used_t], cfg["occ"]) if cfg["occ"] > 0 else photo_loss(*args)
            if cfg["reg"] > 0:
                loss = loss + cfg["reg"] * (torch.log(depth[:, ::8, ::8].clamp_min(1e-6)) - torch.log(depth_init[src_t][:, ::8, ::8].clamp_min(1e-6))).abs().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            hist.append({"level": level, "it": it, "loss": float(loss), "t": time.perf_counter() - t0})
    out1, ext1, K1 = decode_all(delta.detach())
    if cuda:
        torch.cuda.synchronize()
    opt_s = time.perf_counter() - t1

    def to_pred(out, ext, K):
        c2w = as_homogeneous(ext.cpu().numpy())
        return {
            "depth": out["depth"][..., 0].float().cpu().numpy().astype(np.float32),
            "extrinsics": np.linalg.inv(c2w)[:, :3].astype(np.float32),
            "intrinsics": K.cpu().numpy().astype(np.float32),
            "conf": out["depth_conf"].float().cpu().numpy(),
        }

    before, after = to_pred(out0, ext0, K0), to_pred(out1, ext1, K1)
    if tto is not None:  # the cameras are the TTO's, the depth is the optimised head's
        after = {**after, "extrinsics": tto["extrinsics"].astype(np.float32), "intrinsics": tto["intrinsics"].astype(np.float32)}
    info = {
        "solve_s": solve_s,
        "opt_s": opt_s,
        "peak_mem_gib": torch.cuda.max_memory_allocated() / 2**30 if cuda else 0.0,
        "loss_first": hist[0]["loss"],
        "loss_last": hist[-1]["loss"],
        "delta_rms": float(delta.detach().pow(2).mean().sqrt()),
    }
    return before, after, info, hist


def main():
    if len(sys.argv) < 3 or sys.argv[1].startswith("-"):
        sys.exit(__doc__)
    src, dst, cfg = sys.argv[1], sys.argv[2], parse_overrides(sys.argv[3:])
    sys.stdout.reconfigure(line_buffering=True)
    os.chdir(REPO_ROOT)
    os.makedirs(dst, exist_ok=True)
    with open(os.path.join(dst, "pba_config.json"), "w") as f:
        json.dump({**cfg, "method": "latent"}, f, indent=2)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Solv3R.from_pretrained(device=device)
    results_dir = os.path.join(src, "model_results")
    datasets = [d for d in cfg["datasets"].split(",") if d] or (list(DEV) if cfg["subset"] else sorted(os.listdir(results_dir)))

    for dataset in datasets:
        first, count = cfg["first_scene"], cfg["max_scenes"]
        if cfg["subset"]:
            if dataset not in DEV:
                continue
            first, count = (0, DEV[dataset]) if cfg["subset"] == "dev" else (DEV[dataset], 0)
        data_dir = os.path.join(results_dir, dataset)
        metric_path = os.path.join(dst, "metric_results", f"{dataset}_pba.json")
        hist_path = os.path.join(dst, "metric_results", f"{dataset}_pba_hist.jsonl")
        os.makedirs(os.path.dirname(metric_path), exist_ok=True)
        metrics = json.load(open(metric_path)) if os.path.exists(metric_path) else {}
        metrics.pop("mean", None)

        scenes = sorted(os.path.dirname(p) for p, _, _ in os.walk(data_dir) if os.path.basename(p) == "unposed")
        for i, scene_dir in enumerate(scenes[first : first + count if count else None], first):
            scene = os.path.relpath(scene_dir, data_dir)
            if (cfg["scenes"] and scene not in cfg["scenes"].split(",")) or scene in metrics:
                continue
            exports = os.path.join(scene_dir, "unposed", "exports")
            gt = dict(np.load(os.path.join(exports, "gt_meta.npz"), allow_pickle=True))
            pred = dict(np.load(os.path.join(exports, "mini_npz", "results.npz")))
            try:
                before, after, info, hist = refine_scene(gt["image_files"], pred, cfg, model, device)
            except torch.cuda.OutOfMemoryError as e:
                print(f"[run_tto_latent] {dataset} {i + 1}/{len(scenes)} {scene} FAILED: {e!r}")
                torch.cuda.empty_cache()
                continue
            if cfg["save"]:
                out_exports = os.path.join(dst, "model_results", dataset, scene, "unposed", "exports")
                os.makedirs(os.path.join(out_exports, "mini_npz"), exist_ok=True)
                np.savez(os.path.join(out_exports, "mini_npz", "results.npz"), **after)
                shutil.copy(os.path.join(exports, "gt_meta.npz"), os.path.join(out_exports, "gt_meta.npz"))

            gt_ext = torch.from_numpy(as_homogeneous(gt["extrinsics"]))
            score = lambda p: compute_pose(torch.from_numpy(as_homogeneous(p["extrinsics"])), gt_ext)  # noqa: E731
            pose, pose_b, pose_0 = score(after), score(before), score(pred)
            rec = {**pose, **{f"{k}_before": v for k, v in pose_b.items()}, **{f"{k}_init": v for k, v in pose_0.items()}, **info}
            metrics[scene] = Evaluator._to_float_dict(rec)
            Evaluator._dump_json(metric_path, {**metrics, "mean": Evaluator._mean_of_dicts(metrics.values())})
            with open(hist_path, "a") as f:
                f.write(json.dumps({"scene": scene, "hist": hist}) + "\n")
            m = metrics[scene]
            print(
                f"[run_tto_latent] {dataset} {i + 1}/{len(scenes)} {scene}: auc03 init {m['auc03_init']:.3f} before {m['auc03_before']:.3f} "
                f"-> {m['auc03']:.3f}  auc30 {m['auc30_init']:.3f}/{m['auc30_before']:.3f}->{m['auc30']:.3f} "
                f"loss {m['loss_first']:.4f}->{m['loss_last']:.4f} solve {m['solve_s']:.2f}s tto {m['opt_s']:.1f}s mem {m['peak_mem_gib']:.2f}G"
            )
        if metrics:
            mean = Evaluator._mean_of_dicts(metrics.values())
            print(f"[run_tto_latent] {dataset} mean: " + " ".join(f"{k} {v:.4f}" for k, v in mean.items()))


if __name__ == "__main__":
    main()
