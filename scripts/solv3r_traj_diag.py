"""Trajectory diagnostic of the Solv3R calls: is the jump from a cheap state (k calls) to the C = 16 state simple enough to learn or extrapolate?

Usage: .venv/bin/python scripts/solv3r_traj_diag.py <src work dir> <out.jsonl> [datasets=hiroom] [subset=dev] [kmax=16]
(src: any run_bench.py work dir; it only provides the scene list and gt_meta.npz, e.g. workspace/evaluation/dvlt)

Per scene it logs, for k = 1..kmax: the camera-head AUC@3 / AUC@30 of the state after k calls, the relative step size, and
  avg_a_b   the state averaged over calls a..b (inner-loop-inference style), decoded
  rank      singular-value energy of (z_kmax - z_k) over the token axis (how many directions carry the jump), for k = 4, 6, 8
  lin_<k>   the jump predicted by the previous step, z_k + g * (z_k - z_{k-1}) with g from a least-squares fit on this scene (oracle upper bound for
            a linear / momentum extrapolator; fixed-point acceleration of the earlier study gained nothing, this checks the per-scene optimum)
"""

import json
import os
import sys
import time

import numpy as np
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "third_party", "solv3r"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import run_tto_pba as pba
from depth_anything_3.utils.geometry import as_homogeneous
from solv3r import Solv3R, load_images
from solv3r.model import autocast
from solv3r_latent_study import decode_np, score

DEFAULTS = {"datasets": "hiroom", "subset": "dev", "kmax": 16, "scenes": ""}


def parse(args):
    cfg = dict(DEFAULTS)
    for a in args:
        k, _, v = a.partition("=")
        if k not in DEFAULTS:
            sys.exit(f"unknown override {k!r}")
        cfg[k] = type(DEFAULTS[k])(v)
    return cfg


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    src, out_path, cfg = sys.argv[1], sys.argv[2], parse(sys.argv[3:])
    sys.stdout.reconfigure(line_buffering=True)
    os.chdir(REPO_ROOT)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Solv3R.from_pretrained(device=device)
    done = set()
    if os.path.exists(out_path):
        done = {(json.loads(l)["dataset"], json.loads(l)["scene"]) for l in open(out_path)}
    K = cfg["kmax"]
    for dataset in cfg["datasets"].split(","):
        data_dir = os.path.join(src, "model_results", dataset)
        scenes = sorted(os.path.dirname(p) for p, _, _ in os.walk(data_dir) if os.path.basename(p) == "unposed")
        scenes = scenes[: pba.DEV[dataset]] if cfg["subset"] == "dev" else scenes[pba.DEV[dataset]:]
        for scene_dir in scenes:
            scene = os.path.relpath(scene_dir, data_dir)
            if (cfg["scenes"] and scene not in cfg["scenes"].split(",")) or (dataset, scene) in done:
                continue
            gt = dict(np.load(os.path.join(scene_dir, "unposed", "exports", "gt_meta.npz"), allow_pickle=True))
            gt_ext = torch.from_numpy(as_homogeneous(gt["extrinsics"]))
            t0 = time.perf_counter()
            try:
                images = load_images([str(f) for f in gt["image_files"]])
                ctx = model.encode(images)
                zs = [model.start(ctx)]
                with autocast():
                    for _ in range(K):
                        zs.append(model.step(zs[-1], ctx).float())
                row = {"dataset": dataset, "scene": scene, "S": int(images.shape[0]), "auc": {}, "step": {}, "avg": {}, "rank": {}, "lin": {}}
                for k in range(1, K + 1):
                    row["auc"][k] = score(decode_np(model, zs[k], ctx), gt_ext)
                    row["step"][k] = float((zs[k] - zs[k - 1]).norm() / zs[k - 1].norm())
                for a, b in [(5, 8), (7, 8), (9, 16), (13, 16), (3, 8), (1, 8), (4, 8)]:
                    zavg = torch.stack(zs[a:b + 1]).mean(0)
                    row["avg"][f"{a}_{b}"] = score(decode_np(model, zavg, ctx), gt_ext)
                zK = zs[K]
                for k in (4, 6, 8):
                    d = (zK - zs[k]).reshape(-1, zK.shape[-1])  # [S*N, D]
                    sv = torch.linalg.svdvals(d[:: max(1, d.shape[0] // 4096)])  # subsample tokens: the spectrum is over channels
                    e = (sv ** 2).cumsum(0) / (sv ** 2).sum()
                    row["rank"][k] = {r: float(e[r - 1]) for r in (1, 2, 4, 8, 16, 32, 64)}
                    # per-scene optimal momentum: z_k + g (z_k - z_{k-1}), g by least squares to z_K - z_k
                    s = (zs[k] - zs[k - 1]).flatten()
                    g = float((s @ (zK - zs[k]).flatten()) / (s @ s))
                    row["lin"][k] = {"g": g, **score(decode_np(model, zs[k] + g * (zs[k] - zs[k - 1]), ctx), gt_ext)}
            except torch.cuda.OutOfMemoryError as e:
                print(f"[traj] {dataset} {scene} FAILED: {e!r}"[:200])
                torch.cuda.empty_cache()
                continue
            row["time_s"] = time.perf_counter() - t0
            with open(out_path, "a") as f:
                f.write(json.dumps(row) + "\n")
            print(f"[traj] {dataset} {scene} S={row['S']} ({row['time_s']:.0f}s): auc@3 k=4/8/16 "
                  + "/".join(f"{100 * row['auc'][k]['auc03']:.1f}" for k in (4, 8, K))
                  + " avg5_8 {:.1f} lin8 {:.1f} (g {:.2f}) rank8@8 {:.2f}".format(
                      100 * row["avg"]["5_8"]["auc03"], 100 * row["lin"][8]["auc03"], row["lin"][8]["g"], row["rank"][8][8]))


if __name__ == "__main__":
    main()
