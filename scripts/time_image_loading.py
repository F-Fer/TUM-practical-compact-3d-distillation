"""Image decoding time per benchmark pose scene, with the reader of each pipeline, so that the compute plots can exclude
image loading for every method (knowledge/evaluation.md, timing conventions). GMR, RoMa v2 + BA, the forward passes and
Glob3R are timed after their images are loaded; COLMAP's and GLUEMAP's wall times include the decoding, which
scripts/plot_roma.py subtracts with these times.

Readers: colmap = pycolmap.Bitmap.read as grey (COLMAP's ImageReader for SIFT; run with .venv-colmap-cuda), pil =
PIL Image.open(...).convert("RGB") (GLUEMAP's load_fn), cv2 = cv2.imread (GMR's sba_fast.load_images, without its
resize). The frames are the scene's gt_meta image_files (what every method reads). The files are read once to warm the
page cache, then every image is decoded one after the other in one thread, twice; a scene's time is the faster pass.

    <python> scripts/time_image_loading.py <colmap|pil|cv2> [out dir, default workspace/tto/image_loading]
Writes <out dir>/<reader>.json: {"reader", "host", "datasets": {ds: {scene: {"load_s", "num_frames", "mpix"}}}}.
Slurm: scripts/slurm_image_loading.sh. knowledge: colmap-baseline, gluemap-baseline.
"""
import json
import os
import socket
import sys
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(REPO, "workspace", "evaluation", "dvlt")  # gt_meta.npz per scene, as colmap_sfm.py / gluemap_run.py
POSE = ["hiroom", "7scenes", "scannetpp", "dtu64", "eth3d"]


def reader(name):
    """Decodes one file and returns its size in pixels."""
    if name == "colmap":
        import pycolmap

        def read(f):
            b = pycolmap.Bitmap.read(f, False)
            assert b is not None, f
            w, h = b.width, b.height
            return (w() if callable(w) else w) * (h() if callable(h) else h)
    elif name == "pil":
        from PIL import Image

        def read(f):
            im = Image.open(f).convert("RGB")
            return im.width * im.height
    elif name == "cv2":
        import cv2

        cv2.setNumThreads(1)

        def read(f):
            a = cv2.imread(f)
            return a.shape[0] * a.shape[1]
    else:
        raise SystemExit(f"unknown reader {name}")
    return read


def scene_dirs(ds):  # as scripts/colmap_sfm.py (which imports pycolmap, absent from the main env's version used here)
    root = os.path.join(SRC, "model_results", ds)
    return sorted(os.path.relpath(os.path.dirname(p), root) for p, _, _ in os.walk(root) if os.path.basename(p) == "unposed")


def main():
    name = sys.argv[1]
    out_dir = sys.argv[2] if len(sys.argv) > 2 else os.path.join(REPO, "workspace", "tto", "image_loading")
    os.chdir(REPO)  # gt_meta's image_files are relative to the repo root
    read = reader(name)
    res = {}
    for ds in POSE:
        res[ds] = {}
        for sc in scene_dirs(ds):
            files = [str(f) for f in np.load(os.path.join(SRC, "model_results", ds, sc, "unposed", "exports", "gt_meta.npz"),
                                             allow_pickle=True)["image_files"]]
            for f in files:  # warm the page cache: decoding, not disk or NFS, is measured
                with open(f, "rb") as fh:
                    fh.read()
            ts = []
            for _ in range(2):
                t0 = time.perf_counter()
                px = sum(read(f) for f in files)
                ts.append(time.perf_counter() - t0)
            res[ds][sc] = {"load_s": min(ts), "num_frames": len(files), "mpix": px / 1e6}
            print(f"[{name}] {ds} {sc}: {len(files)} frames, {px / 1e6 / len(files):.1f} MP each, {min(ts):.2f} s", flush=True)
        print(f"[{name}] {ds}: mean {np.mean([v['load_s'] for v in res[ds].values()]):.2f} s per scene", flush=True)
    every = [v["load_s"] for d in res.values() for v in d.values()]
    print(f"[{name}] all {len(every)} scenes: mean {np.mean(every):.2f} s per scene")
    os.makedirs(out_dir, exist_ok=True)
    json.dump({"reader": name, "host": socket.gethostname(), "datasets": res}, open(os.path.join(out_dir, f"{name}.json"), "w"),
              indent=1)


if __name__ == "__main__":
    main()
