"""Recon F1 at several distance thresholds, with precision and recall apart, and camera / depth oracles, on saved predictions.

The DA3 benchmark scores recon_unposed at one threshold (5 cm indoor, 25 cm ETH3D). This script re-uses each dataset's own
fuse3d / eval3d unchanged and only (1) records the two nearest-neighbour distance arrays eval3d computes (prediction -> GT
= precision side, GT -> prediction = recall side), so every threshold comes from the same fused cloud and the same query,
and (2) for the oracles, replaces the depth just before TSDF fusion. Variants:

  ours     our cameras + our depth: the recon_unposed cloud (exports/fuse/pcd.ply, fused when the run was scored by
           eval_tto.py; fused here if missing). Same numbers as the benchmark at the default threshold (up to the
           unseeded point sampling, ~1e-4).
  gtcam    GT cameras (poses + intrinsics) + our depth, scale-aligned: the benchmark's recon_posed fusion.
  gtdepth  our cameras (Sim(3)-aligned poses, our intrinsics) + GT depth: recon_unposed fusion with the depth of every
           frame replaced by the GT depth on the same pixels (where our masked depth is > 0; GT depth loaders of
           lpba_depth_oracle.gt_depth). Isolates the camera error.
  gtall    GT cameras + GT depth on the same pixels: the ceiling of fusion + evaluation (TSDF voxel, GT depth vs GT
           mesh, 7-Scenes' unregistered Kinect depth); needs only one run.

Usage: .venv/bin/python scripts/f1_sweep.py <work dir> [variant=ours] [datasets=hiroom,7scenes,scannetpp,eth3d] [scenes=a,b]
       .venv/bin/python scripts/f1_sweep.py --table <work dir>[:variant] ...
Writes <work dir>/metric_results/f1sweep_<variant>_<dataset>.json (per scene: acc, comp and precision / recall / F1 at
every threshold of THRESHOLDS, metres; resumable per dataset). Fused oracle clouds go to exports/fuse_<variant>/pcd.ply.
--table prints mean precision / recall / F1 over the 4 sets at the default threshold times FACTORS (indoor 1 / 2 / 5 / 10 /
20 cm, ETH3D 5 / 10 / 25 / 50 / 100 cm) plus the absolute 1 / 2 / 5 / 10 / 20 cm columns. CPU only (CUDA_VISIBLE_DEVICES="").
"""
import functools
import json
import os
import sys

import numpy as np
from scipy.spatial import KDTree

KDTree.query = functools.partialmethod(KDTree.query, workers=-1)  # as run_bench.py / eval_tto.py: identical distances
os.environ.setdefault("DA3_LOG_LEVEL", "WARN")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASETS = ["hiroom", "7scenes", "scannetpp", "eth3d"]
DEFAULT_T = {"hiroom": 0.05, "7scenes": 0.05, "scannetpp": 0.05, "eth3d": 0.25}
THRESHOLDS = [0.01, 0.02, 0.05, 0.1, 0.2, 0.25, 0.5, 1.0]
FACTORS = [0.2, 0.4, 1.0, 2.0, 4.0]
ABS = [0.01, 0.02, 0.05, 0.1, 0.2]
VARIANTS = {"ours": ("recon_unposed", False), "gtcam": ("recon_posed", False), "gtdepth": ("recon_unposed", True),
            "gtall": ("recon_posed", True)}

# ---------------------------------------------------------------- runtime patches (third_party stays untouched)
# installed by install() only for scoring, so that --table needs neither DA3 nor open3d (the login node lacks libgomp)
RECORD = []
_nn = _fuse = Evaluator = gt_depth = None


def nn_recorded(verts1, verts2):
    d = _nn(verts1, verts2)
    RECORD.append(d)
    return d


GT_FILES = None  # image files of the scene being fused with GT depth (gtdepth / gtall), else None


def fuse_gt_depth(volume, depths, images, intrinsics, extrinsics, *args, **kwargs):
    if GT_FILES is not None:
        assert len(GT_FILES) == len(depths), (len(GT_FILES), len(depths))
        H, W = depths.shape[1:3]
        depths = np.stack([np.where(d > 0, gt_depth(f, H, W), 0.0).astype(d.dtype) for f, d in zip(GT_FILES, depths)])
    return _fuse(volume, depths, images, intrinsics, extrinsics, *args, **kwargs)


def install():
    global _nn, _fuse, Evaluator, gt_depth
    from depth_anything_3.bench import utils as bu
    from depth_anything_3.bench.datasets import eth3d, hiroom, scannetpp, sevenscenes
    from depth_anything_3.bench.evaluator import Evaluator
    from lpba_depth_oracle import gt_depth
    _nn, _fuse = bu.nn_correspondance, bu.fuse_depth_to_tsdf
    for m in [bu, eth3d, hiroom, scannetpp, sevenscenes]:
        if hasattr(m, "nn_correspondance"):
            m.nn_correspondance = nn_recorded
        if hasattr(m, "fuse_depth_to_tsdf"):
            m.fuse_depth_to_tsdf = fuse_gt_depth


# ---------------------------------------------------------------- scoring
def scenes_in(work_dir, dataset):
    root = os.path.join(work_dir, "model_results", dataset)
    return sorted(os.path.relpath(os.path.dirname(p), root) for p, _, files in os.walk(root)
                  if os.path.basename(p) == "unposed" and os.path.exists(os.path.join(p, "exports", "mini_npz", "results.npz")))


def sweep(d_pred, d_gt):
    out = {"acc": float(np.mean(d_pred)), "comp": float(np.mean(d_gt)), "n_pred": int(d_pred.size), "n_gt": int(d_gt.size)}
    for t in THRESHOLDS:
        p, r = float(np.mean(d_pred < t)), float(np.mean(d_gt < t))
        out[f"{t:g}"] = {"p": p, "r": r, "f": 2 * p * r / (p + r) if p + r > 0 else 0.0}
    return out


def run(work_dir, variant, datasets, only):
    global GT_FILES
    mode, use_gt = VARIANTS[variant]
    for ds in datasets:
        out_path = os.path.join(work_dir, "metric_results", f"f1sweep_{variant}_{ds}.json")
        if os.path.exists(out_path) and not only:
            print(f"[sweep] {ds} {variant}: done")
            continue
        scenes = [s for s in scenes_in(work_dir, ds) if not only or s in only]
        ev = Evaluator(work_dir=work_dir, datas=[ds], modes=[mode], scenes=scenes, num_fusion_workers=1)
        dataset = ev.datasets[ds]
        res = {}
        for scene in scenes:
            exports = os.path.join(work_dir, "model_results", ds, scene, "unposed", "exports")
            result_path = os.path.join(exports, "mini_npz", "results.npz")
            fuse_path = os.path.join(exports, "fuse" if variant == "ours" else f"fuse_{variant}", "pcd.ply")
            if not os.path.exists(fuse_path):
                meta = np.load(os.path.join(exports, "gt_meta.npz"), allow_pickle=True)
                GT_FILES = [str(f) for f in meta["image_files"]] if use_gt else None
                try:
                    dataset.fuse3d(scene, result_path, fuse_path, mode)
                finally:
                    GT_FILES = None
            RECORD.clear()
            base = dataset.eval3d(scene, fuse_path)
            assert len(RECORD) >= 2, f"no distances recorded for {ds} {scene}"
            r = sweep(RECORD[-2], RECORD[-1])
            r["fscore_bench"] = float(base["fscore"])  # the evaluator's own value at the default threshold (check)
            res[scene] = r
            t0 = f"{DEFAULT_T[ds]:g}"
            print(f"[sweep] {ds} {scene} {variant}: F1@{t0} {100 * r[t0]['f']:.1f} (bench {100 * base['fscore']:.1f}) "
                  f"P {100 * r[t0]['p']:.1f} R {100 * r[t0]['r']:.1f}")
        if not only:
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            json.dump(res, open(out_path, "w"), indent=1)


# ---------------------------------------------------------------- table
def load(work_dir, variant):
    out = {}
    for ds in DATASETS:
        p = os.path.join(work_dir, "metric_results", f"f1sweep_{variant}_{ds}.json")
        if os.path.exists(p):
            out[ds] = json.load(open(p))
    return out


def mean_at(R, ts_by_ds, key):
    """Mean over the 4 sets of the per-set scene mean of `key` at the threshold ts_by_ds[ds] (nan if a set is missing)."""
    vals = []
    for ds in DATASETS:
        if ds not in R:
            return float("nan")
        vals.append(np.mean([s[f"{ts_by_ds[ds]:g}"][key] for s in R[ds].values()]))
    return 100 * float(np.mean(vals))


def table(specs):
    head = ["run", "variant"] + [f"F1 x{f:g}" for f in FACTORS] + [f"P x{f:g}" for f in FACTORS] + [f"R x{f:g}" for f in FACTORS] \
        + [f"F1 {100 * t:g}cm" for t in ABS]
    print("| " + " | ".join(head) + " |")
    print("|" + "---|" * len(head))
    for spec in specs:
        work_dir, _, variant = spec.partition(":")
        variant = variant or "ours"
        R = load(work_dir, variant)
        rel = [{ds: f * DEFAULT_T[ds] for ds in DATASETS} for f in FACTORS]
        cells = [mean_at(R, t, k) for k in ("f", "p", "r") for t in rel] + [mean_at(R, {ds: t for ds in DATASETS}, "f") for t in ABS]
        name = os.path.relpath(work_dir, REPO_ROOT) if os.path.isabs(work_dir) else work_dir
        print(f"| {name} | {variant} | " + " | ".join(f"{c:.1f}" for c in cells) + " |")
    print(f"\nx f = f times the benchmark threshold (indoor 5 cm, ETH3D 25 cm); cm columns = the same absolute threshold on "
          f"every set (ScanNet++ is downsampled to 2 cm, so its values below 2 cm say little). Mean over the 4 sets "
          f"{', '.join(DATASETS)} of the per-set scene mean.")
    # per set: F1 (P / R) at x1, F1 at x2 and x4, and the evaluator's own F1 (check against the benchmark tables)
    print("\n| run | variant | " + " | ".join(f"{ds} F1 (P/R) x1 | x2 | x4" for ds in DATASETS) + " | bench F1 |")
    print("|" + "---|" * (3 + 3 * len(DATASETS)))
    for spec in specs:
        work_dir, _, variant = spec.partition(":")
        variant = variant or "ours"
        R = load(work_dir, variant)
        cells, bench = [], []
        for ds in DATASETS:
            if ds not in R:
                cells += ["-"] * 3
                continue
            m = {f: {k: 100 * np.mean([s[f"{f * DEFAULT_T[ds]:g}"][k] for s in R[ds].values()]) for k in "fpr"}
                 for f in (1.0, 2.0, 4.0)}
            cells += [f"{m[1.0]['f']:.1f} ({m[1.0]['p']:.1f}/{m[1.0]['r']:.1f})", f"{m[2.0]['f']:.1f}", f"{m[4.0]['f']:.1f}"]
            bench.append(100 * np.mean([s["fscore_bench"] for s in R[ds].values()]))
        name = os.path.relpath(work_dir, REPO_ROOT) if os.path.isabs(work_dir) else work_dir
        b = f"{np.mean(bench):.1f}" if len(bench) == len(DATASETS) else "-"
        print(f"| {name} | {variant} | " + " | ".join(cells) + f" | {b} |")


def main():
    os.chdir(REPO_ROOT)
    sys.stdout.reconfigure(line_buffering=True)
    if len(sys.argv) > 1 and sys.argv[1] == "--table":
        return table(sys.argv[2:])
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    cfg = {"variant": "ours", "datasets": ",".join(DATASETS), "scenes": ""}
    for a in sys.argv[2:]:
        k, _, v = a.partition("=")
        assert k in cfg, f"unknown option {k}"
        cfg[k] = v
    assert cfg["variant"] in VARIANTS, cfg["variant"]
    install()
    run(sys.argv[1], cfg["variant"], cfg["datasets"].split(","), [s for s in cfg["scenes"].split(",") if s])


if __name__ == "__main__":
    main()
