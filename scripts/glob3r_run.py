"""Glob3R (third_party/Glob3R: aigc3d/Glob3R, Deng et al., NeurIPS 2026, arXiv 2607.09225, "Global Structure-from-Motion
With 3D Foundation Models") on the benchmark's pose scenes: the "learned matching head + global SfM" baseline next to
GMR, RoMa v2 + BA, GLUEMAP and COLMAP.

Glob3R per scene: a frozen Pi3X on windows of 2 x window_size views (stride window_size) predicts poses, point maps and
confidences; keyframes chosen by overlap; its trained matching head predicts dense warps keyframe -> the window's frames
(coarse at stride 4, refined to full resolution); 1024 confident keyframe pixels per window become tracks; SALAD
retrieval adds loop edges; maximum spanning tree init -> rotation averaging (L1 + IRLS) -> global positioning -> 3 rounds
of BA with reprojection filtering + a final BA (one shared camera with a simple radial k1). Its released unordered
configuration (scripts/run_dataset.py preset "eth3d", the only unordered one: 1024 points, tracking_conf 0.3, loop_conf
0.2, min_overlap 0.2, window_size 10 = the paper's N = 20, --running_keyframe) on every dataset: the benchmark gives
image sets (DTU and ETH3D unordered; the others sampled frames), as for COLMAP and GLUEMAP. A scene with <= window_size
frames (HiRoom has 10-frame scenes) gets window_size = N // 2, as its README says for short inputs.
Runs Glob3R's own unordered.reconstruct per scene; nothing in third_party/Glob3R changes. Runtime wrappers (below) only
cache the Pi3X model across scenes, time the loading steps and read the optimiser's final state: the per-frame depth
its --save_dense export uses (the Pi3X point map's z, rescaled per camera to the final BA by its own
recompute_depth_scales), for recon F1.

Writes (runs in the Glob3R env, scripts/setup_glob3r.sh; Slurm scripts/slurm_glob3r.sh):
- <dst>/scenes/<ds>/<scene>.npz: extrinsics [N, 3, 4] world-to-camera (identity where unregistered), intrinsics [N, 3, 3]
  in native pixels, registered [N], distortion [N] (k1), info: opt_s = the scene's wall time without model / image
  loading (after one untimed warm-up), stage times. Scored by scripts/colmap_score.py (as COLMAP and GLUEMAP).
- <dst>/model_results/<ds>/<scene>/unposed/exports/{mini_npz/results.npz, gt_meta.npz}: the evaluator's format (depth,
  conf at Glob3R's network resolution, its pinhole intrinsics at that resolution, extrinsics world-to-camera), scored
  for recon F1 by scripts/eval_tto.py <src> <dst> hiroom,7scenes,scannetpp,eth3d recon_unposed (fusion is pinhole, as
  for every other method: k1 is not used there). Unregistered frames get depth 0 (nothing fused) and an identity pose
  (an outlier for the evaluator's RANSAC Umeyama alignment).
- <dst>/work/<ds>/<scene>/: Glob3R's own outputs (poses_final.txt, intrinsics.txt, distortions.txt, points.ply).

    source scripts/glob3r_env.sh
    $GLOB3R_ENV/bin/python scripts/glob3r_run.py workspace/evaluation/dvlt workspace/tto/glob3r/default \
        datasets=hiroom,7scenes,scannetpp,dtu64,eth3d [scenes=a,b] [num_points=1024 ...]
knowledge: glob3r-baseline.
"""
import json
import os
import shutil
import sys
import tempfile
import time
import traceback

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GLOB3R = os.path.join(REPO, "third_party", "Glob3R")

DEFAULTS = {
    "datasets": "hiroom,7scenes,scannetpp,dtu64,eth3d",
    "scenes": "",  # comma-separated scene names (relative to the dataset dir); empty: all
    "warmup": 1,  # run the first scene once untimed on its first warmup_frames frames (CUDA, the JIT csr_ops build)
    "warmup_frames": 16,
    # its released unordered preset (scripts/run_dataset.py "eth3d")
    "num_points": 1024,
    "tracking_conf": 0.3,
    "loop_conf": 0.2,
    "min_overlap": 0.2,
    "depth_conf": 0.1,
    "window_size": 10,
    "keep_work": 1,  # keep Glob3R's own output dir per scene (poses, intrinsics, sparse points.ply; small)
}
INFO_KEYS = ["opt_s", "load_s", "num_reg", "num_frames", "reg_rate", "window_size", "num_fallback", "num_frozen"]

T = {"load": 0.0}  # seconds spent loading images / the retrieval model inside reconstruct (subtracted from opt_s)
CAP = {}  # the optimiser's final state of the current scene


def scene_dirs(src, ds):  # as scripts/colmap_sfm.py (which imports pycolmap, absent from this env)
    root = os.path.join(src, "model_results", ds)
    return sorted(os.path.relpath(os.path.dirname(p), root) for p, _, _ in os.walk(root) if os.path.basename(p) == "unposed")


def timed(fn):
    def wrap(*a, **k):
        t0 = time.perf_counter()
        try:
            return fn(*a, **k)
        finally:
            T["load"] += time.perf_counter() - t0
    return wrap


def install(model):
    """Runtime wrappers on Glob3R's unordered pipeline (its code unchanged)."""
    import torch
    from glob3r.inference import unordered
    from glob3r.optimization import reconstruction

    unordered.load_model = lambda ckpt, device: model  # loaded once, outside the timing
    unordered.load_loop_detector = timed(unordered.load_loop_detector)  # SALAD + DINOv2 weights from disk
    unordered.load_images = timed(unordered.load_images)
    unordered.load_original_images = timed(unordered.load_original_images)

    order = unordered.order_image_batches

    def order_image_batches(*a, **k):
        out = order(*a, **k)
        CAP["reorder"] = list(out[0])
        return out

    unordered.order_image_batches = order_image_batches

    refine = reconstruction.ReconstructionOptimizer.refine_reconstruction

    def refine_reconstruction(self, save_path=None, save_dense=False, imgs=None, **k):
        refine(self, save_path, False, imgs, **k)  # its BA rounds and sparse outputs; the dense export below instead
        # of its points_dense.ply: the same depth (z of the Pi3X point map x its per-camera scale to the final BA)
        self.recompute_depth_scales()
        depth = self.point_clouds_local[..., 2].float() * self.scale[:, None, None].float()
        CAP.update(depth=depth.cpu().numpy(), conf=self.point_conf.float().cpu().numpy(),
                   ext=self.extrinsic_estimated.double().cpu().numpy(), K=self.intrinsics.double().cpu().numpy(),
                   dist=self.distortion_coefficients.double().cpu().numpy().reshape(self.N, -1)[:, 0],
                   scale_wh=(float(self.scale_w), float(self.scale_h)), hw=(int(self.h), int(self.w)),
                   fallback=list(getattr(self, "fallback_image_indices", [])),
                   frozen=list(getattr(self, "ba_frozen_camera_indices", [])))
        torch.cuda.synchronize()

    reconstruction.ReconstructionOptimizer.refine_reconstruction = refine_reconstruction
    return unordered.reconstruct


def parse(args):
    cfg = dict(DEFAULTS)
    for a in args:
        k, v = a.split("=", 1)
        if k not in cfg:
            sys.exit(f"unknown option {k}")
        cfg[k] = type(cfg[k])(v)
    return cfg


def run_scene(reconstruct, cfg, files, work):
    """Glob3R on the files (linked as 0000.ext, ... in frame order); returns (state or None, window size, s, load s)."""
    import torch
    from glob3r.inference.cli import build_parser

    img_dir = tempfile.mkdtemp(prefix="glob3r_img_")
    for i, f in enumerate(files):
        os.symlink(os.path.abspath(f), os.path.join(img_dir, f"{i:04d}{os.path.splitext(f)[1].lower()}"))
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    ws = cfg["window_size"] if len(files) > cfg["window_size"] else len(files) // 2
    args = build_parser(unordered=True).parse_args([
        "--unordered", "--data_path", img_dir, "--save_path", work, "--ckpt", os.environ["GLOB3R_CKPT"],
        "--weights_dir", os.environ["GLOB3R_WEIGHTS"], "--running_keyframe", "--window_size", str(ws),
        "--anchor_imgs_per_window", "1", "--num_points", str(cfg["num_points"]),
        "--tracking_conf", str(cfg["tracking_conf"]), "--loop_conf", str(cfg["loop_conf"]),
        "--min_overlap", str(cfg["min_overlap"]), "--depth_conf", str(cfg["depth_conf"])])
    CAP.clear()
    T["load"] = 0.0
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    ok = True
    try:
        reconstruct(args)
    except Exception:  # a pipeline error counts as no reconstruction
        traceback.print_exc()
        ok = False
    torch.cuda.synchronize()
    s = time.perf_counter() - t0
    shutil.rmtree(img_dir, ignore_errors=True)
    torch.cuda.empty_cache()
    return (dict(CAP) if ok and "depth" in CAP and "reorder" in CAP else None), ws, s, T["load"]


def main():
    src, dst, cfg = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2]), parse(sys.argv[3:])
    sys.stdout.reconfigure(line_buffering=True)
    root = os.getcwd()  # gt_meta's image paths are relative to the repo root
    os.chdir(GLOB3R)  # its relative imports of bundled code (dinov2 hub dir) resolve from the package itself
    import torch
    from glob3r.inference.common import load_model

    os.makedirs(dst, exist_ok=True)
    git = os.popen(f"git -C {GLOB3R} rev-parse --short HEAD").read().strip()
    json.dump({**cfg, "glob3r_commit": git, "torch": torch.__version__, "gpu": torch.cuda.get_device_name()},
              open(os.path.join(dst, "glob3r_config.json"), "w"), indent=2)
    t0 = time.perf_counter()
    model = load_model(os.environ["GLOB3R_CKPT"], torch.device("cuda"))
    print(f"[glob3r] model loaded in {time.perf_counter() - t0:.1f} s on {torch.cuda.get_device_name()}, torch "
          f"{torch.__version__}, Glob3R {git}")
    reconstruct = install(model)

    only = set(s for s in cfg["scenes"].split(",") if s)
    todo = [(ds, sc) for ds in [d for d in cfg["datasets"].split(",") if d] for sc in scene_dirs(src, ds)
            if (not only or sc in only) and not os.path.exists(os.path.join(dst, "scenes", ds, sc + ".npz"))]
    gt_path = lambda ds, sc: os.path.join(src, "model_results", ds, sc, "unposed", "exports", "gt_meta.npz")  # noqa: E731
    if todo and cfg["warmup"]:
        ds, sc = todo[0]
        files = [os.path.join(root, str(f)) for f in np.load(gt_path(ds, sc), allow_pickle=True)["image_files"]]
        files = files[:cfg["warmup_frames"] or None]
        _, _, s, _ = run_scene(reconstruct, cfg, files, os.path.join(dst, "work", "_warmup"))
        shutil.rmtree(os.path.join(dst, "work", "_warmup"), ignore_errors=True)
        print(f"[glob3r] warm-up on {ds} {sc} ({len(files)} frames): {s:.1f} s")
    for ds, sc in todo:
        gt = np.load(gt_path(ds, sc), allow_pickle=True)
        files = [os.path.join(root, str(f)) for f in gt["image_files"]]
        n = len(files)
        work = os.path.join(dst, "work", ds, sc)
        st, ws, s, load_s = run_scene(reconstruct, cfg, files, work)
        ext = np.tile(np.eye(4)[:3], (n, 1, 1))
        K, reg, dist = np.tile(np.eye(3), (n, 1, 1)), np.zeros(n, bool), np.zeros(n)
        if st is not None:
            r = st["reorder"]
            inv = [r.index(i) for i in range(n)]  # position of original frame i in Glob3R's retrieval order
            e = st["ext"][inv][:, :3, :4]
            reg = np.isfinite(e).all(axis=(1, 2))
            ext[reg] = e[reg]
            K, dist = st["K"][inv], st["dist"][inv]
            sw, sh = st["scale_wh"]
            Kn = K.copy()
            Kn[:, 0, :] /= sw  # network resolution (the image resized per axis, nothing cropped: all inputs are
            Kn[:, 1, :] /= sh  # landscape or square, so its crop mode never crops)
            assert st["hw"][0] <= 518, st["hw"]
            depth = np.nan_to_num(st["depth"][inv], nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
            depth[depth < 0] = 0
            depth[~reg] = 0  # an unregistered frame has no pose: it adds nothing to the fusion
            out = os.path.join(dst, "model_results", ds, sc, "unposed", "exports")
            os.makedirs(os.path.join(out, "mini_npz"), exist_ok=True)
            np.savez_compressed(os.path.join(out, "mini_npz", "results.npz"), depth=depth,
                                conf=st["conf"][inv].astype(np.float32), extrinsics=ext.astype(np.float32),
                                intrinsics=Kn.astype(np.float32))
            shutil.copy(gt_path(ds, sc), os.path.join(out, "gt_meta.npz"))
        info = {"opt_s": s - load_s, "load_s": load_s, "num_reg": int(reg.sum()), "num_frames": n,
                "reg_rate": float(reg.mean()), "window_size": ws,
                "num_fallback": len(st["fallback"]) if st else 0, "num_frozen": len(st["frozen"]) if st else 0}
        assert list(info) == INFO_KEYS
        p = os.path.join(dst, "scenes", ds, sc + ".npz")
        os.makedirs(os.path.dirname(p), exist_ok=True)
        np.savez(p, extrinsics=ext.astype(np.float64), intrinsics=K, registered=reg, distortion=dist,
                 info=json.dumps({**info, "camera": {"model": "SIMPLE_RADIAL", "k1": [round(float(x), 5) for x in dist[:1]]}}))
        if not cfg["keep_work"]:
            shutil.rmtree(work, ignore_errors=True)
        print(f"[glob3r] {ds} {sc}: {'ok' if st else 'FAILED'} {reg.sum()}/{n} frames in {s - load_s:.1f} s "
              f"(+ loading {load_s:.1f} s), window {ws}, k1 {dist[0]:.4f}, fallback {info['num_fallback']}, "
              f"frozen {info['num_frozen']}")


if __name__ == "__main__":
    main()
