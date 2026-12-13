"""Reconstruct a scene from a folder of images: threaded image loading, Solv3R (keyframes + cached localisation for scenes with many views, all views otherwise), photometric TTO,
cameras and depth saved. The pipeline measured in knowledge/ideas/keyframe-localisation.md and fast-image-loading.md (adaptive rule, 4.97 -> 2.1-2.9 s per scene from disk).

Usage: .venv/bin/python scripts/solv3r_reconstruct.py <image folder or several image files> <out.npz> [K=48] [C=16] [C2=8] [tto=1] [draft=1] [seed=0] [chunk=16]
  scenes with more than K + 4 views: C calls on K evenly spaced keyframes, then the other views placed with C2 cached calls; fewer views: C calls on all of them.
  out.npz: extrinsics [S,3,4] (world to camera, the frame of view 0), intrinsics [S,3,3], depth [S,H,W], conf [S,H,W], image_files; the views are in the order of the folder's file names (numbers by value) or of the given files.
Prints the seconds of every stage (loading, encode, calls, localisation, decode, TTO, saving).
"""

import glob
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
from fast_images import load_images_threaded
from solv3r import Solv3R
from solv3r.images import EXTENSIONS, _file_order
from solv3r_latent_study import decode_np


def list_images(args):
    """A folder: its images in file-name order (numbers by value). Explicit files: exactly in the given order (the first view is the reference and defines the world frame)."""
    if len(args) == 1 and os.path.isdir(args[0]):
        return sorted((f for f in glob.glob(os.path.join(args[0], "*")) if f.lower().endswith(EXTENSIONS)), key=_file_order)
    return list(args)


def main():
    pos = [a for a in sys.argv[1:] if "=" not in a]
    opts = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
    if len(pos) < 2:
        sys.exit(__doc__)
    files, out_path = list_images(pos[:-1]), pos[-1]
    K, C, C2, chunk = int(opts.get("K", 48)), int(opts.get("C", 16)), int(opts.get("C2", 8)), int(opts.get("chunk", 16))
    use_tto, draft = opts.get("tto", "1") == "1", opts.get("draft", "1") == "1"
    kf.SEED = int(opts.get("seed", 0))
    os.chdir(REPO_ROOT)
    device = torch.device("cuda")
    model = Solv3R.from_pretrained(device=device)
    t = {}
    images, t["load_s"] = kf.timed(lambda: load_images_threaded(files, workers=8, draft=draft))
    S = images.shape[0]
    if S > K + 4:
        pred, st = kf.solve_key(model, images, K, C, C2, chunk)
        mode = f"keyframes {st['K']} + {C2} cached calls"
    else:
        ctx, enc = kf.timed(lambda: model.encode(images))
        z, calls = kf.timed(lambda: model.solve(ctx, calls=C))
        pred, dec = kf.timed(lambda: decode_np(model, z, ctx))
        st, mode = {"enc_s": enc, "key_s": calls, "loc_s": 0.0, "dec_s": dec}, f"all views, {C} calls"
    t.update({k: v for k, v in st.items() if k.endswith("_s")})
    if use_tto:
        (out, _, _), t["tto_s"] = kf.timed(lambda: pba.refine_scene(files, pred, pba.parse_overrides(["iters=25", f"seed={kf.SEED}"]), device, images=images))
        pred = {**out, "conf": pred["conf"]}
    t0 = time.perf_counter()
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    np.savez(out_path, extrinsics=pred["extrinsics"], intrinsics=pred["intrinsics"], depth=pred["depth"], conf=pred["conf"], image_files=np.array(files))
    t["save_s"] = time.perf_counter() - t0
    print(f"[reconstruct] {S} views, {mode}{', photometric TTO' if use_tto else ''}: " + " ".join(f"{k[:-2]} {v:.2f}s" for k, v in t.items()) + f" | total {sum(t.values()):.2f}s -> {out_path}")


if __name__ == "__main__":
    main()
