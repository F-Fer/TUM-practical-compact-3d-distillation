"""Forward time and peak GPU memory of Solv3R against the number of views S: all views at C = 16 against keyframes (K evenly spaced, C1 calls) + cached localisation of the rest.

Usage: .venv/bin/python scripts/solv3r_scaling_time.py <src work dir> <out.jsonl> [views=50,100,200,400,800] [K=48] [C=16] [C2=8] [chunk=16] [scene=...]
(src: any run_bench.py work dir; only the images of one ScanNet++ dev scene are used, tiled with a random permutation to reach S views: the content does not change the
timing, and the benchmark has at most 100 frames per scene, so no quality can be measured beyond 100)

Per S and method, with a CUDA sync: encode, calls, localisation, decode seconds, peak allocated GiB; an out-of-memory run is stored as `oom`. The first run is an untimed warm-up.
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

from solv3r import Solv3R, load_images
from solv3r.model import Context, autocast
from solv3r_latent_study import decode_np

DEFAULTS = {"views": "50,100,200,400,800", "K": 48, "C": 16, "C2": 8, "chunk": 16, "scene": "scannetpp"}


def timed(fn):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = fn()
    torch.cuda.synchronize()
    return out, time.perf_counter() - t0


def decode_cost(model, z, ctx, chunk=64):
    """Camera + dense decode, chunked over views (decode_np holds all views at once)."""
    out = []
    for a in range(0, z.shape[0], chunk):
        out.append(decode_np(model, z[a:a + chunk], ctx.subset(slice(a, a + chunk))))
    return out


def run_full(model, images, C):
    ctx, enc = timed(lambda: model.encode(images))
    z, solve = timed(lambda: model.solve(ctx, calls=C))
    _, dec = timed(lambda: decode_cost(model, z.float(), ctx))
    return {"enc_s": enc, "key_s": solve, "loc_s": 0.0, "dec_s": dec}


def run_key(model, images, K, C, C2, chunk):
    S = images.shape[0]
    kidx = np.unique(np.linspace(0, S - 1, K).round().astype(int))
    ridx = np.array([i for i in range(S) if i not in set(kidx.tolist())])
    (ctx_k, ctx_r), enc = timed(lambda: (model.encode(images[kidx]), model.encode(images[ridx], reference_first=False)))
    zk, key = timed(lambda: model.solve(ctx_k, calls=C))

    def localise():
        zs = []
        with autocast():
            cache = model.cache(zk, ctx_k)
            for a in range(0, len(ridx), chunk):
                sub = ctx_r.subset(slice(a, a + chunk))
                z = model.start(sub)
                for _ in range(C2):
                    z = model.step_cached(z, sub, cache)
                zs.append(z.float())
        return torch.cat(zs)

    zr, loc = timed(localise)
    z_all, ctx_all = torch.cat([zk.float(), zr]), Context.cat([ctx_k, ctx_r])
    _, dec = timed(lambda: decode_cost(model, z_all, ctx_all))
    return {"enc_s": enc, "key_s": key, "loc_s": loc, "dec_s": dec}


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
    model = Solv3R.from_pretrained(device=torch.device("cuda"))
    data_dir = os.path.join(src, "model_results", cfg["scene"])
    scene_dir = sorted(os.path.dirname(p) for p, _, _ in os.walk(data_dir) if os.path.basename(p) == "unposed")[0]
    files = [str(f) for f in dict(np.load(os.path.join(scene_dir, "unposed", "exports", "gt_meta.npz"), allow_pickle=True))["image_files"]]
    base = load_images(files)
    rng = np.random.default_rng(0)
    done = set()
    if os.path.exists(out_path):
        done = {(r["S"], r["method"]) for r in map(json.loads, open(out_path))}
    warm = False
    for S in [int(s) for s in cfg["views"].split(",")]:
        images = base[torch.from_numpy(np.concatenate([rng.permutation(len(base)) for _ in range(S // len(base) + 1)])[:S])]
        for method in ("full", "key"):
            if (S, method) in done:
                continue
            fn = (lambda: run_full(model, images, cfg["C"])) if method == "full" else (lambda: run_key(model, images, cfg["K"], cfg["C"], cfg["C2"], cfg["chunk"]))
            row = {"S": S, "method": method, "K": cfg["K"] if method == "key" else S, "C": cfg["C"], "C2": cfg["C2"] if method == "key" else 0}
            try:
                if not warm:
                    fn()
                    warm = True
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                row.update(fn())
                row["fwd_s"] = row["enc_s"] + row["key_s"] + row["loc_s"] + row["dec_s"]
                row["peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
            except torch.cuda.OutOfMemoryError:
                row["oom"] = True
                torch.cuda.empty_cache()
            with open(out_path, "a") as f:
                f.write(json.dumps(row) + "\n")
            print(f"[scaling] S={S} {method}: " + ("OOM" if row.get("oom") else f"fwd {row['fwd_s']:.2f}s (enc {row['enc_s']:.2f} key {row['key_s']:.2f} loc {row['loc_s']:.2f} dec {row['dec_s']:.2f}) peak {row['peak_gib']:.1f} GiB"))


if __name__ == "__main__":
    main()
