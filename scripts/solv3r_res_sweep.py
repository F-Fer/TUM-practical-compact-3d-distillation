"""Backbone at a lower input resolution + photometric TTO: does the TTO recover the pose precision that the cheaper forward pass loses?

Usage: .venv/bin/python scripts/solv3r_res_sweep.py <src work dir> <out.jsonl> [calls=8,16] [scales=1.0,0.75,0.5] [datasets=...] [subset=dev]
(src: any run_bench.py work dir; it only provides the scene list and gt_meta.npz, e.g. workspace/evaluation/dvlt)

Per scene, C and scale s (the model size of load_images, long side 504, times s, rounded to multiples of 14): encode + C calls timed with a CUDA sync (`fwd_s`),
camera-head decode, pose AUC@3 / AUC@30 of the start, then the photometric TTO (run_tto_pba defaults, T = 25) in two ways:
  low   TTO on the low-resolution prediction and images (cheap: everything runs at the small size)
  up    TTO at the full 504 resolution: depth and confidence upsampled bilinearly, intrinsics scaled, images at full size
          (only for s < 1; the TTO then costs what it costs at full size, the backbone is the only saving)
The first scene is run once untimed as a warm-up. Pose only; reconstruction F1 is the next step if pose holds.
"""

import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "third_party", "solv3r"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import run_tto_pba as pba
from depth_anything_3.utils.geometry import as_homogeneous
from solv3r import Solv3R, load_images
from solv3r.model import autocast
from solv3r_latent_study import decode_np, score

DEFAULTS = {"calls": "8,16", "scales": "1.0,0.75,0.5", "datasets": "hiroom,7scenes,scannetpp,dtu64,eth3d", "subset": "dev", "tto_iters": 25}


def sync():
    torch.cuda.synchronize()


def timed(fn):
    sync()
    t0 = time.perf_counter()
    out = fn()
    sync()
    return out, time.perf_counter() - t0


def upsample(pred, H, W):
    h, w = pred["depth"].shape[-2:]
    up = lambda x: F.interpolate(torch.from_numpy(x)[:, None], size=(H, W), mode="bilinear", align_corners=False)[:, 0].numpy()
    K = pred["intrinsics"].copy()
    K[:, 0] *= W / w
    K[:, 1] *= H / h
    return {**pred, "depth": up(pred["depth"]), "conf": up(pred["conf"]), "intrinsics": K.astype(np.float32)}


def one_scene(model, files, gt_ext, cfg, device, calls, scale, full_images):
    H0, W0 = full_images.shape[-2:]
    size = (max(14, round(H0 * scale / 14) * 14), max(14, round(W0 * scale / 14) * 14))
    images = full_images if scale == 1.0 else load_images([str(f) for f in files], size=size)
    ctx, enc_s = timed(lambda: model.encode(images))
    z, solve_s = timed(lambda: model.solve(ctx, calls=calls))
    pred, dec_s = timed(lambda: decode_np(model, z, ctx))
    pba_cfg = pba.parse_overrides([f"iters={cfg['tto_iters']}"])
    row = {"calls": calls, "scale": scale, "size": list(size), "S": int(images.shape[0]), "fwd_s": enc_s + solve_s, "enc_s": enc_s, "solve_s": solve_s, "dec_s": dec_s,
           "start": score(pred, gt_ext)}
    (out, info, _), t = timed(lambda: pba.refine_scene(files, pred, pba_cfg, device, images=images))
    row["low"] = {**score(out, gt_ext), "tto_s": t}
    torch.cuda.empty_cache()
    if scale < 1.0:
        up_pred = upsample(pred, H0, W0)
        (out, info, _), t = timed(lambda: pba.refine_scene(files, up_pred, pba_cfg, device, images=full_images))
        row["up"] = {**score(out, gt_ext), "tto_s": t}
        torch.cuda.empty_cache()
    return row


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
        done = {(r["dataset"], r["scene"], r["calls"], r["scale"]) for r in map(json.loads, open(out_path))}
    warm = False
    for dataset in cfg["datasets"].split(","):
        data_dir = os.path.join(src, "model_results", dataset)
        scenes = sorted(os.path.dirname(p) for p, _, _ in os.walk(data_dir) if os.path.basename(p) == "unposed")
        n = pba.DEV[dataset]
        scenes = scenes[:n] if cfg["subset"] == "dev" else scenes[n:]
        for scene_dir in scenes:
            scene = os.path.relpath(scene_dir, data_dir)
            gt = dict(np.load(os.path.join(scene_dir, "unposed", "exports", "gt_meta.npz"), allow_pickle=True))
            gt_ext = torch.from_numpy(as_homogeneous(gt["extrinsics"]))
            files = [str(f) for f in gt["image_files"]]
            full_images = None
            for calls in [int(c) for c in cfg["calls"].split(",")]:
                for scale in [float(s) for s in cfg["scales"].split(",")]:
                    if (dataset, scene, calls, scale) in done:
                        continue
                    try:
                        if full_images is None:
                            full_images = load_images(files)
                        if not warm:
                            one_scene(model, files, gt_ext, cfg, device, calls, scale, full_images)
                            warm = True
                        row = one_scene(model, files, gt_ext, cfg, device, calls, scale, full_images)
                    except torch.cuda.OutOfMemoryError as e:
                        print(f"[res] {dataset} {scene} C={calls} s={scale} FAILED: {e!r}"[:200])
                        torch.cuda.empty_cache()
                        continue
                    row.update(dataset=dataset, scene=scene)
                    with open(out_path, "a") as f:
                        f.write(json.dumps(row) + "\n")
                    a = lambda d: f"{100 * d['auc03']:.1f}"
                    print(f"[res] {dataset} {scene} S={row['S']} C={calls} s={scale} {row['size']}: fwd {row['fwd_s']:.2f}s start {a(row['start'])} | "
                          f"TTO low {a(row['low'])} ({row['low']['tto_s']:.2f}s)" + (f" up {a(row['up'])} ({row['up']['tto_s']:.2f}s)" if "up" in row else ""))


if __name__ == "__main__":
    main()
