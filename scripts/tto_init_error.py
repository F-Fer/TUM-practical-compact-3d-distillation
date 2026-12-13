"""Recovery curve of the photometric TTO against the error of its start: rotations of the prediction perturbed by 0..40 degrees, then the TTO.

Usage: .venv/bin/python scripts/tto_init_error.py <src work dir> <out.jsonl> [angles=0,2,5,10,20,40] [seeds=2] [opts="iters=25"] [datasets=...]

Every camera of every dev scene gets a rotation of exactly <angle> degrees about a random axis, about its own centre (so the camera centres stay), then
`refine_scene` (the defaults of run_tto_pba.py plus `opts`) runs on the perturbed prediction. One line per scene and angle and seed: pose AUC of the start
and after the TTO. Resumable. Used with the DA3, DéjàView, Solv3R, VGGT and π³ predictions of the benchmark runs.
"""

import json
import os
import sys

import numpy as np
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import run_tto_pba as pba
from depth_anything_3.bench.utils import compute_pose
from depth_anything_3.utils.geometry import as_homogeneous


def rot_about(axis, deg):
    a = np.deg2rad(deg)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(a) * k + (1 - np.cos(a)) * k @ k


def perturb(ext, deg, rng):
    out = ext.astype(np.float64).copy()
    for i in range(len(out)):
        axis = rng.normal(size=3)
        d = rot_about(axis / np.linalg.norm(axis), deg)
        out[i, :3, :3] = d @ out[i, :3, :3]
        out[i, :3, 3] = d @ out[i, :3, 3]  # camera centre unchanged
    return out.astype(np.float32)


def auc(ext, gt_ext):
    m = compute_pose(torch.from_numpy(as_homogeneous(ext)), gt_ext)
    return {k: float(v) for k, v in m.items() if k.startswith("auc")}


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    src, out_path = sys.argv[1], sys.argv[2]
    opt = {"angles": "0,2,5,10,20,40", "seeds": "2", "opts": "iters=25", "datasets": ",".join(pba.DEV)}
    for a in sys.argv[3:]:
        k, _, v = a.partition("=")
        opt[k] = v
    sys.stdout.reconfigure(line_buffering=True)
    os.chdir(REPO_ROOT)
    device = torch.device("cuda")
    cfg = pba.parse_overrides(opt["opts"].split())
    done = set()
    if os.path.exists(out_path):
        done = {(r["dataset"], r["scene"], r["angle"], r["seed"]) for r in map(json.loads, open(out_path))}
    for dataset in opt["datasets"].split(","):
        data_dir = os.path.join(src, "model_results", dataset)
        scenes = sorted(os.path.dirname(p) for p, _, _ in os.walk(data_dir) if os.path.basename(p) == "unposed")[: pba.DEV[dataset]]
        for scene_dir in scenes:
            scene = os.path.relpath(scene_dir, data_dir)
            exports = os.path.join(scene_dir, "unposed", "exports")
            gt = dict(np.load(os.path.join(exports, "gt_meta.npz"), allow_pickle=True))
            pred = dict(np.load(os.path.join(exports, "mini_npz", "results.npz")))
            gt_ext = torch.from_numpy(as_homogeneous(gt["extrinsics"]))
            for angle in [float(x) for x in opt["angles"].split(",")]:
                for seed in range(1 if angle == 0 else int(opt["seeds"])):
                    if (dataset, scene, angle, seed) in done:
                        continue
                    start = dict(pred, extrinsics=perturb(pred["extrinsics"], angle, np.random.default_rng(1000 * seed + 7))) if angle else pred
                    try:
                        out, info, _ = pba.refine_scene(gt["image_files"], start, cfg, device)
                    except torch.cuda.OutOfMemoryError as e:
                        print(f"[init] {dataset} {scene} {angle} FAILED: {e!r}"[:200])
                        torch.cuda.empty_cache()
                        continue
                    r = {"dataset": dataset, "scene": scene, "angle": angle, "seed": seed, "pred": auc(pred["extrinsics"], gt_ext), "init": auc(start["extrinsics"], gt_ext),
                         "tto": auc(out["extrinsics"], gt_ext), "opt_s": info.get("opt_s")}
                    with open(out_path, "a") as f:
                        f.write(json.dumps(r) + "\n")
                    print(f"[init] {dataset} {scene} {angle:g}deg s{seed}: auc03 {100 * r['init']['auc03']:.1f} -> {100 * r['tto']['auc03']:.1f}  auc30 {100 * r['init']['auc30']:.1f} -> {100 * r['tto']['auc30']:.1f}")


if __name__ == "__main__":
    main()
