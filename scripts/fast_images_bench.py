"""Does threaded image loading give the same tensor as solv3r.images.load_images, and how much time does it save?

Usage: .venv/bin/python scripts/fast_images_bench.py <src work dir> <out.jsonl> [datasets=7scenes,scannetpp,eth3d,dtu64,hiroom] [workers=1,4,8] [repeats=3]
Per dev scene, for the sequential solv3r loader and the threaded one at each worker count: seconds per call (min over repeats, files in the OS cache after the first call; the very
first read of a scene, with a cold cache, is stored as `cold_s` for the sequential loader), and torch.equal of the output against the sequential loader.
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
from fast_images import load_images_threaded
from solv3r import load_images


def main():
    src, out_path = sys.argv[1], sys.argv[2]
    cfg = {"datasets": "7scenes,scannetpp,eth3d,dtu64,hiroom", "workers": "1,4,8", "repeats": "3"}
    for a in sys.argv[3:]:
        k, _, v = a.partition("=")
        cfg[k] = v
    sys.stdout.reconfigure(line_buffering=True)
    os.chdir(REPO_ROOT)
    workers = [int(w) for w in cfg["workers"].split(",")]
    for dataset in cfg["datasets"].split(","):
        data_dir = os.path.join(src, "model_results", dataset)
        scenes = sorted(os.path.dirname(p) for p, _, _ in os.walk(data_dir) if os.path.basename(p) == "unposed")[: pba.DEV[dataset]]
        for scene_dir in scenes:
            gt = dict(np.load(os.path.join(scene_dir, "unposed", "exports", "gt_meta.npz"), allow_pickle=True))
            files = [str(f) for f in gt["image_files"]]
            t0 = time.perf_counter()
            ref = load_images(files)
            row = {"dataset": dataset, "scene": os.path.relpath(scene_dir, data_dir), "S": len(files), "cold_s": time.perf_counter() - t0, "seq_s": None, "threads": {}}
            best = 1e9
            for _ in range(int(cfg["repeats"])):
                t0 = time.perf_counter()
                load_images(files)
                best = min(best, time.perf_counter() - t0)
            row["seq_s"] = best
            for w in workers:
                best = 1e9
                for _ in range(int(cfg["repeats"])):
                    t0 = time.perf_counter()
                    out = load_images_threaded(files, workers=w)
                    best = min(best, time.perf_counter() - t0)
                row["threads"][w] = {"s": best, "equal": bool(out.shape == ref.shape and torch.equal(out, ref))}
            with open(out_path, "a") as f:
                f.write(json.dumps(row) + "\n")
            print(f"[img] {dataset} {row['scene']} S={row['S']}: cold {row['cold_s']:.2f}s seq {row['seq_s']:.2f}s | " + " ".join(f"{w}t {v['s']:.2f}s eq={v['equal']}" for w, v in row["threads"].items()))


if __name__ == "__main__":
    main()
