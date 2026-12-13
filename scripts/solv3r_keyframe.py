"""Keyframes + cached localisation: run the Solv3R calls on K evenly spaced keyframes only, then place all other views with a few calls against the held keyframes'
cached keys / values (Solv3R.cache / step_cached: cost proportional to the number of new views), decode every view, photometric TTO on all of them.
The global attention of the calls grows with the square of the number of views, so the large scenes (7-Scenes, ScanNet++ at 100 frames, DTU-64) carry most of the
compute; "views-scaling" says pose quality saturates at 32-64 views.

Usage: .venv/bin/python scripts/solv3r_keyframe.py <src work dir> <out.jsonl> [datasets=7scenes,scannetpp,dtu64,eth3d] [subset=dev] [configs=...]
  configs: "K:C1:C2" separated by commas, e.g. 32:16:4,32:16:8,20:16:8,48:16:8; a scene with S <= K + 4 is skipped for that config (nothing to save).
  Baselines per scene: all views, C calls (`full`, C = 8 and 16).
  loader=exact|threaded|draft: image loading (solv3r's loader, the bit-identical thread pool, reduced-size JPEG decode; scripts/fast_images.py).
  save=<dir>: also write the start and the TTO predictions of every config to <dir>/<tag>_start and <dir>/<tag>_tto (tag full8, key32_16_8, ...) in the layout of a
  run_bench.py work dir, to be scored with scripts/eval_tto.py (recon F1); the warm-up pass also writes, harmlessly, the first scene.
Per row: pose AUC@3 / AUC@30 of the start and after the photometric TTO (images handed over in memory, T = 25), and the times of encode, keyframe calls, cached
localisation, decode, TTO (CUDA-synced). The first scene is run once untimed as a warm-up. Pose only; the reconstruction F1 follows if pose holds.
"""

import json
import os
import shutil
import sys
import time

import numpy as np
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "third_party", "solv3r"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import run_tto_pba as pba
from depth_anything_3.utils.geometry import as_homogeneous
from fast_images import load_images_threaded
from solv3r import Solv3R, load_images
from solv3r.model import Context, autocast
from solv3r_latent_study import decode_np, score

DEFAULTS = {"datasets": "7scenes,scannetpp,dtu64,eth3d", "subset": "dev", "configs": "32:16:4,32:16:8,20:16:8,48:16:8", "full_calls": "8,16", "chunk": 16, "tto_iters": 25, "save": "", "seed": 0, "loader": "exact", "scenes": ""}


SEED = 0  # the photometric TTO's seed (seed=<n>); the calls are deterministic


def sync():
    torch.cuda.synchronize()


def timed(fn):
    sync()
    t0 = time.perf_counter()
    out = fn()
    sync()
    return out, time.perf_counter() - t0


def tto_row(files, pred, gt_ext, images, device, save=None):
    """save: (work dir prefix, dataset, scene, gt_meta path): the start prediction goes to <prefix>_start and the TTO output to <prefix>_tto in the layout of a
    run_bench.py work dir, so that eval_tto.py can score the reconstruction (the start and the TTO output share the decode of this script)."""
    cfg = pba.parse_overrides(["iters=25", f"seed={SEED}"])
    (out, _, _), t = timed(lambda: pba.refine_scene(files, pred, cfg, device, images=images))
    torch.cuda.empty_cache()
    if save:
        prefix, dataset, scene, meta = save
        for suffix, d in (("_start", pred), ("_tto", {**out, "conf": pred["conf"]})):
            exports = os.path.join(prefix + suffix, "model_results", dataset, scene, "unposed", "exports")
            os.makedirs(os.path.join(exports, "mini_npz"), exist_ok=True)
            np.savez(os.path.join(exports, "mini_npz", "results.npz"), **{k: d[k] for k in ("depth", "conf", "extrinsics", "intrinsics")})
            shutil.copy(meta, os.path.join(exports, "gt_meta.npz"))
    return {**score(out, gt_ext), "tto_s": t}


def full_row(model, files, gt_ext, images, device, calls, save=None):
    ctx, enc_s = timed(lambda: model.encode(images))
    z, solve_s = timed(lambda: model.solve(ctx, calls=calls))
    pred, dec_s = timed(lambda: decode_np(model, z, ctx))
    return {"mode": "full", "K": int(images.shape[0]), "C1": calls, "C2": 0, "enc_s": enc_s, "key_s": solve_s, "loc_s": 0.0, "dec_s": dec_s,
            "fwd_s": enc_s + solve_s + dec_s, "start": score(pred, gt_ext), "tto": tto_row(files, pred, gt_ext, images, device, save)}


def solve_key(model, images, K, C1, C2, chunk):
    """Keyframes + cached localisation without any ground truth: (prediction dict in frame order, seconds of the stages)."""
    S = images.shape[0]
    kidx = np.unique(np.linspace(0, S - 1, K).round().astype(int))
    ridx = np.array([i for i in range(S) if i not in set(kidx.tolist())])

    def encode_all():
        return model.encode(images[kidx]), model.encode(images[ridx], reference_first=False)

    (ctx_k, ctx_r), enc_s = timed(encode_all)
    zk, key_s = timed(lambda: model.solve(ctx_k, calls=C1))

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

    zr, loc_s = timed(localise)
    z_all = torch.cat([zk.float(), zr])
    ctx_all = Context.cat([ctx_k, ctx_r])
    pred, dec_s = timed(lambda: decode_np(model, z_all, ctx_all))
    order = np.concatenate([kidx, ridx])  # row j of the prediction belongs to frame order[j]
    inv = np.argsort(order)
    pred = {k: v[inv] for k, v in pred.items()}
    return pred, {"K": int(len(kidx)), "enc_s": enc_s, "key_s": key_s, "loc_s": loc_s, "dec_s": dec_s}


def key_row(model, files, gt_ext, images, device, K, C1, C2, chunk, save=None):
    pred, t = solve_key(model, images, K, C1, C2, chunk)
    return {"mode": "key", "K": t["K"], "C1": C1, "C2": C2, "enc_s": t["enc_s"], "key_s": t["key_s"], "loc_s": t["loc_s"], "dec_s": t["dec_s"],
            "fwd_s": t["enc_s"] + t["key_s"] + t["loc_s"] + t["dec_s"], "start": score(pred, gt_ext), "tto": tto_row(files, pred, gt_ext, images, device, save)}


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    src, out_path = sys.argv[1], sys.argv[2]
    cfg = dict(DEFAULTS)
    for a in sys.argv[3:]:
        k, _, v = a.partition("=")
        cfg[k] = type(DEFAULTS[k])(v)
    sys.stdout.reconfigure(line_buffering=True)
    global SEED
    SEED = cfg["seed"]
    os.chdir(REPO_ROOT)
    device = torch.device("cuda")
    model = Solv3R.from_pretrained(device=device)
    done = set()
    if os.path.exists(out_path):
        done = {(r["dataset"], r["scene"], r["mode"], r["K"], r["C1"], r["C2"]) for r in map(json.loads, open(out_path))}
    jobs = [("full", 0, int(c), 0) for c in cfg["full_calls"].split(",")] + [("key",) + tuple(int(x) for x in c.split(":")) for c in cfg["configs"].split(",") if c]
    warm = False
    for dataset in cfg["datasets"].split(","):
        data_dir = os.path.join(src, "model_results", dataset)
        scenes = sorted(os.path.dirname(p) for p, _, _ in os.walk(data_dir) if os.path.basename(p) == "unposed")
        n = pba.DEV[dataset]
        scenes = scenes[:n] if cfg["subset"] == "dev" else scenes[n:]
        for scene_dir in scenes:
            scene = os.path.relpath(scene_dir, data_dir)
            if cfg["scenes"] and scene not in cfg["scenes"].split(","):
                continue
            gt = dict(np.load(os.path.join(scene_dir, "unposed", "exports", "gt_meta.npz"), allow_pickle=True))
            gt_ext = torch.from_numpy(as_homogeneous(gt["extrinsics"]))
            files = [str(f) for f in gt["image_files"]]
            images = load_images(files) if cfg["loader"] == "exact" else load_images_threaded(files, workers=8, draft=cfg["loader"] == "draft")
            S = images.shape[0]
            for mode, K, C1, C2 in jobs:
                if mode == "key" and S <= K + 4:
                    continue
                key = (dataset, scene, mode, S if mode == "full" else K, C1, C2)
                if key in done:
                    continue
                tag = f"full{C1}" if mode == "full" else f"key{K}_{C1}_{C2}"
                save = (os.path.join(cfg["save"], tag), dataset, scene, os.path.join(scene_dir, "unposed", "exports", "gt_meta.npz")) if cfg["save"] else None
                run = (lambda: full_row(model, files, gt_ext, images, device, C1, save)) if mode == "full" else (lambda: key_row(model, files, gt_ext, images, device, K, C1, C2, cfg["chunk"], save))
                try:
                    if not warm:
                        run()
                        warm = True
                    row = run()
                except torch.cuda.OutOfMemoryError as e:
                    print(f"[key] {dataset} {scene} {mode} K={K} C1={C1} C2={C2} FAILED: {e!r}"[:200])
                    torch.cuda.empty_cache()
                    continue
                row.update(dataset=dataset, scene=scene, S=int(S))
                with open(out_path, "a") as f:
                    f.write(json.dumps(row) + "\n")
                a = lambda d: f"{100 * d['auc03']:.1f}/{100 * d['auc30']:.1f}"
                print(f"[key] {dataset} {scene} S={S} {mode} K={row['K']} C1={C1} C2={C2}: fwd {row['fwd_s']:.2f}s (enc {row['enc_s']:.2f} key {row['key_s']:.2f} loc {row['loc_s']:.2f} dec {row['dec_s']:.2f}) "
                      f"start {a(row['start'])} TTO {a(row['tto'])} ({row['tto']['tto_s']:.2f}s)")


if __name__ == "__main__":
    main()
