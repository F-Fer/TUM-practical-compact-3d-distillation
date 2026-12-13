"""Does the fixed-point iteration of Solv3R accelerate? Pose AUC after k block calls for plain calls vs relaxed / Anderson-accelerated calls.

Usage: .venv/bin/python scripts/solv3r_accel.py <src work dir> <out.jsonl> [key=value ...]   (src: e.g. workspace/evaluation/solv3r_C8)

A call is z' = T(z) (T = block(., x0)). Methods, each scored with the camera head after every call (compute = number of T evaluations):
  plain          z_{k+1} = T(z_k)
  relax<w>       z_{k+1} = z_k + w (T(z_k) - z_k)            (w > 1: over-relaxation)
  anderson<m>    z_{k+1} = sum_i a_i T(z_i), a minimising |sum_i a_i (T(z_i) - z_i)| over the last m + 1 iterates, sum a_i = 1
Camera pose AUC@3 / AUC@30 of the camera head (not the rays fit of run_bench.py, so numbers are comparable with solv3r_x0_fit.py, not with results/solv3r/summary.md).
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
from depth_anything_3.bench.utils import compute_pose
from depth_anything_3.utils.geometry import as_homogeneous
from solv3r import Solv3R, load_images
from solv3r.model import autocast
from solv3r.network.cameras import pose_enc_to_extri_intri

DEFAULTS = {"datasets": "hiroom,dtu64,eth3d,7scenes,scannetpp", "calls": 16, "methods": "plain,relax1.5,relax2,anderson3,anderson5", "scenes": "", "reg": 1e-6}


def step(model, z, ctx):
    with torch.no_grad(), autocast():
        return model.net.block(z, ctx.x0, ctx.pos).float()


def pose_auc(model, z, ctx, gt_ext):
    with torch.no_grad(), autocast():
        enc = model.net.decode_cameras(z, ctx.pos)
    c2w, _ = pose_enc_to_extri_intri(enc[None].float(), (ctx.H, ctx.W))
    ext = np.linalg.inv(as_homogeneous(c2w[0].cpu().numpy()))[:, :3]
    m = compute_pose(torch.from_numpy(as_homogeneous(ext)), torch.from_numpy(as_homogeneous(gt_ext)))
    return float(m["auc03"]), float(m["auc30"])


def run_method(model, ctx, z0, gt_ext, name, n, reg):
    z, curve, res = z0.clone(), [], []
    hist_x, hist_g = [], []  # Anderson: iterates and their images
    for k in range(n):
        tz = step(model, z, ctx)
        res.append(float((tz - z).norm() / z.norm()))
        if name == "plain":
            z = tz
        elif name.startswith("relax"):
            z = z + float(name[5:]) * (tz - z)
        else:
            m = int(name[8:])
            hist_x.append(z.flatten())
            hist_g.append(tz.flatten())
            hist_x, hist_g = hist_x[-(m + 1):], hist_g[-(m + 1):]
            F = torch.stack([g - x for x, g in zip(hist_x, hist_g)], 1)  # [d, j]
            A = F.T @ F
            A = A + reg * A.diagonal().mean() * torch.eye(A.shape[0], device=A.device)
            a = torch.linalg.solve(A, torch.ones(A.shape[0], device=A.device))
            a = a / a.sum()
            z = (torch.stack(hist_g, 1) @ a).reshape(z.shape)
        curve.append(pose_auc(model, z, ctx, gt_ext))
    return curve, res


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    src, out_path = sys.argv[1], sys.argv[2]
    cfg = dict(DEFAULTS)
    for a in sys.argv[3:]:
        k, _, v = a.partition("=")
        cfg[k] = type(DEFAULTS[k])(v)
    sys.stdout.reconfigure(line_buffering=True)
    os.chdir(REPO_ROOT)
    device = torch.device("cuda")
    model = Solv3R.from_pretrained(device=device)
    done = set()
    if os.path.exists(out_path):
        done = {(json.loads(l)["dataset"], json.loads(l)["scene"]) for l in open(out_path)}
    for dataset in cfg["datasets"].split(","):
        data_dir = os.path.join(src, "model_results", dataset)
        scenes = sorted(os.path.dirname(p) for p, _, _ in os.walk(data_dir) if os.path.basename(p) == "unposed")[: pba.DEV[dataset]]
        for scene_dir in scenes:
            scene = os.path.relpath(scene_dir, data_dir)
            if (cfg["scenes"] and scene not in cfg["scenes"].split(",")) or (dataset, scene) in done:
                continue
            gt = dict(np.load(os.path.join(scene_dir, "unposed", "exports", "gt_meta.npz"), allow_pickle=True))
            images = load_images([str(f) for f in gt["image_files"]])
            try:
                ctx = model.encode(images)
                z0 = model.start(ctx).float()
                out = {}
                t0 = time.perf_counter()
                for name in cfg["methods"].split(","):
                    curve, res = run_method(model, ctx, z0, gt["extrinsics"], name, cfg["calls"], cfg["reg"])
                    out[name] = {"auc03": [c[0] for c in curve], "auc30": [c[1] for c in curve], "res": res}
            except torch.cuda.OutOfMemoryError as e:
                print(f"[acc] {dataset} {scene} FAILED: {e!r}"[:200])
                torch.cuda.empty_cache()
                continue
            with open(out_path, "a") as f:
                f.write(json.dumps({"dataset": dataset, "scene": scene, "cfg": cfg, "views": int(images.shape[0]), "methods": out, "time": time.perf_counter() - t0}) + "\n")
            print(f"[acc] {dataset} {scene} ({images.shape[0]} views): " + " ".join(f"{k} k4 {100 * v['auc03'][3]:.0f} k8 {100 * v['auc03'][7]:.0f} k16 {100 * v['auc03'][-1]:.0f}" for k, v in out.items()), flush=True)


if __name__ == "__main__":
    main()
