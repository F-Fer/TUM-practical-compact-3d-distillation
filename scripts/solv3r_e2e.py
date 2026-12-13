"""End-to-end time from disk, per scene: baseline (sequential image loading, all views at C = 16, photometric TTO) against ours (threaded image loading, the adaptive rule:
keyframes K = 48 + 8 cached calls for scenes with S > 52, all views at C = 16 otherwise, photometric TTO), measured in one process on the same scenes.

Usage: .venv/bin/python scripts/solv3r_e2e.py <src work dir> <out.jsonl> [subset=heldout] [datasets=7scenes,scannetpp,dtu64,eth3d] [seed=0] [draft=0|1]
Per scene: the files are read once untimed (OS cache warm for both loaders), then t_seq = solv3r load_images, t_thr = load_images_threaded (8 workers); both pipelines use the loaded tensor
(the TTO gets it in memory). total = load + forward (encode + calls + localisation + decode, CUDA-synced) + TTO wall time. Pose AUC@3 / AUC@30 after the TTO are stored as a sanity check.
The first scene is run once untimed as a warm-up. draft=1: `ours` loads with reduced-size JPEG decoding (not bit-identical; compare its AUC with the draft=0 run).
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
import solv3r_keyframe as kf
from depth_anything_3.utils.geometry import as_homogeneous
from fast_images import load_images_threaded
from solv3r import Solv3R, load_images


def timed(fn):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = fn()
    torch.cuda.synchronize()
    return out, time.perf_counter() - t0


def main():
    src, out_path = sys.argv[1], sys.argv[2]
    cfg = {"subset": "heldout", "datasets": "7scenes,scannetpp,dtu64,eth3d", "seed": "0", "draft": "0"}
    for a in sys.argv[3:]:
        k, _, v = a.partition("=")
        cfg[k] = v
    sys.stdout.reconfigure(line_buffering=True)
    kf.SEED = int(cfg["seed"])
    os.chdir(REPO_ROOT)
    device = torch.device("cuda")
    model = Solv3R.from_pretrained(device=device)
    done = set()
    if os.path.exists(out_path):
        done = {(r["dataset"], r["scene"]) for r in map(json.loads, open(out_path))}
    warm = False
    for dataset in cfg["datasets"].split(","):
        data_dir = os.path.join(src, "model_results", dataset)
        scenes = sorted(os.path.dirname(p) for p, _, _ in os.walk(data_dir) if os.path.basename(p) == "unposed")
        n = pba.DEV[dataset]
        scenes = scenes[:n] if cfg["subset"] == "dev" else scenes[n:]
        for scene_dir in scenes:
            scene = os.path.relpath(scene_dir, data_dir)
            if (dataset, scene) in done:
                continue
            gt = dict(np.load(os.path.join(scene_dir, "unposed", "exports", "gt_meta.npz"), allow_pickle=True))
            gt_ext = torch.from_numpy(as_homogeneous(gt["extrinsics"]))
            files = [str(f) for f in gt["image_files"]]
            S = len(files)
            for f in files:  # warm the OS cache for both loaders
                with open(f, "rb") as fh:
                    fh.read()
            try:
                if not warm:
                    im = load_images(files)
                    kf.full_row(model, files, gt_ext, im, device, 16)
                    warm = True
                images, t_seq = timed(lambda: load_images(files))
                base = kf.full_row(model, files, gt_ext, images, device, 16)
                images2, t_thr = timed(lambda: load_images_threaded(files, workers=8, draft=cfg["draft"] == "1"))
                ours = kf.key_row(model, files, gt_ext, images2, device, 48, 16, 8, 16) if S > 52 else kf.full_row(model, files, gt_ext, images2, device, 16)
            except torch.cuda.OutOfMemoryError as e:
                print(f"[e2e] {dataset} {scene} FAILED: {e!r}"[:200])
                torch.cuda.empty_cache()
                continue
            row = {"dataset": dataset, "scene": scene, "S": S, "mode": ours["mode"],
                   "base": {"load_s": t_seq, "fwd_s": base["fwd_s"], "tto_s": base["tto"]["tto_s"], "auc03": base["tto"]["auc03"], "auc30": base["tto"]["auc30"]},
                   "ours": {"load_s": t_thr, "fwd_s": ours["fwd_s"], "tto_s": ours["tto"]["tto_s"], "auc03": ours["tto"]["auc03"], "auc30": ours["tto"]["auc30"]}}
            for k in ("base", "ours"):
                row[k]["total_s"] = row[k]["load_s"] + row[k]["fwd_s"] + row[k]["tto_s"]
            with open(out_path, "a") as f:
                f.write(json.dumps(row) + "\n")
            b, o = row["base"], row["ours"]
            print(f"[e2e] {dataset} {scene} S={S} ({ours['mode']}): base {b['total_s']:.2f}s (load {b['load_s']:.2f} fwd {b['fwd_s']:.2f} tto {b['tto_s']:.2f}) AUC@3 {100 * b['auc03']:.1f} | "
                  f"ours {o['total_s']:.2f}s (load {o['load_s']:.2f} fwd {o['fwd_s']:.2f} tto {o['tto_s']:.2f}) AUC@3 {100 * o['auc03']:.1f}")


if __name__ == "__main__":
    main()
