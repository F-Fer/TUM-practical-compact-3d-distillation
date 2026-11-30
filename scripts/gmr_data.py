"""Training windows of the GMR refiner (knowledge/ideas/guided-match-refinement.md): one layout for every dataset.

<root>/<window>/<frame>.jpg, <frame>_depth.png, meta.npz, DONE
  meta.npz: frames [N] (file stems), K [N, 3, 3] at the image resolution (pixel centres at integer coordinates),
            E [N, 3, 4] world-to-camera (OpenCV axes), image_hw, source, split, depth_format
  depth:    uint16 PNG at any resolution, 0 = unknown; depth_format "mm" (default: millimetres) or "f16" (the bits of a
            float16 depth in metres, for outdoor ranges beyond 65 m)
Written by scripts/gmr_prep_hypersim.py, gmr_prep_tartanair.py; the ARKit windows of lpba_prep_arkit_pose.py
(+ gmr_arkit_interp.py) use an older meta.npz (ts, K as fx fy cx cy, traj as axis-angle + translation) that
load_window converts.

    .venv/bin/python scripts/gmr_data.py check <window dir> ...   # multi-view depth consistency (GT check)
"""

import os
import sys

import cv2
import numpy as np
from PIL import Image


def read_meta(d):
    m = dict(np.load(os.path.join(d, "meta.npz")))
    if "traj" in m:  # ARKit windows of lpba_prep_arkit_pose.py, as scripts/gmr_train.load_arkit reads them
        frames = [str(t) for t in m["ts"]]
        K = np.tile(np.eye(3), (len(frames), 1, 1))
        K[:, 0, 0], K[:, 1, 1], K[:, 0, 2], K[:, 1, 2] = m["K"][:, 0], m["K"][:, 1], m["K"][:, 2], m["K"][:, 3]
        E = np.stack([np.concatenate([cv2.Rodrigues(q[:3].astype(np.float64))[0], q[3:, None]], 1) for q in m["traj"]])
        w, h = Image.open(os.path.join(d, f"{frames[0]}.jpg")).size
        return dict(frames=frames, K=K, E=E, image_hw=np.array([h, w]), source="arkit", split="train", depth_format="mm")
    m["frames"] = [str(f) for f in m["frames"]]
    m["K"], m["E"] = m["K"].astype(np.float64), m["E"].astype(np.float64)
    m.setdefault("depth_format", "mm")
    for k in ("source", "split", "depth_format"):
        m[k] = str(m[k])
    return m


def read_depth(path, fmt):
    a = np.asarray(Image.open(path))
    if fmt == "f16":
        return a.astype(np.uint16).view(np.float16).astype(np.float32)
    return a.astype(np.float32) / 1000.0


def write_depth(path, depth, fmt):
    """depth: float metres, 0 / non-finite = unknown."""
    depth = np.where(np.isfinite(depth) & (depth > 0), depth, 0)
    if fmt == "f16":
        a = depth.astype(np.float16).view(np.uint16)
    else:
        a = np.where(depth < 65.5, np.round(depth * 1000), 0).astype(np.uint16)
    Image.fromarray(a).save(path)


def load_window(d, images=True):
    """meta (read_meta), images [N] (PIL RGB) or None, depth [N, h, w] float32 metres (0 = unknown)."""
    m = read_meta(d)
    imgs = [Image.open(os.path.join(d, f"{f}.jpg")).convert("RGB") for f in m["frames"]] if images else None
    dep = np.stack([read_depth(os.path.join(d, f"{f}_depth.png"), m["depth_format"]) for f in m["frames"]])
    return m, imgs, dep


def scale_K(K, hw_from, hw_to):
    """Intrinsics [.., 3, 3] for an image resized from hw_from to hw_to (pixel centres at integer coordinates)."""
    K = np.array(K, dtype=np.float64, copy=True)
    sy, sx = hw_to[0] / hw_from[0], hw_to[1] / hw_from[1]
    K[..., 0, 0] *= sx
    K[..., 0, 1] *= sx
    K[..., 1, 1] *= sy
    K[..., 0, 2] = (K[..., 0, 2] + 0.5) * sx - 0.5
    K[..., 1, 2] = (K[..., 1, 2] + 0.5) * sy - 0.5
    return K


def check(d, pairs=24, max_gap=3, seed=0, verbose=True):
    """Median relative depth error of frame i's points projected into a nearby frame j where the GT depth of j agrees
    within 10 % (the rest counts as occluded). Validates poses + intrinsics + depth together: ~0.05 % for exact
    synthetic GT, ~1 % for LiDAR."""
    m, _, dep = load_window(d, images=False)
    N, h, w = dep.shape
    K = scale_K(m["K"], m["image_hw"], (h, w))
    E = m["E"]
    rng = np.random.default_rng(seed)
    v, u = np.mgrid[0:h, 0:w]
    errs = []
    for _ in range(pairs):
        i = int(rng.integers(N))
        j = int(np.clip(i + rng.integers(-max_gap, max_gap + 1), 0, N - 1))
        ok = dep[i] > 0
        if i == j or ok.sum() < 100:
            continue
        X = np.linalg.inv(K[i]) @ np.stack([u[ok], v[ok], np.ones(ok.sum())]) * dep[i][ok]
        Xj = E[j, :, :3] @ (E[i, :, :3].T @ (X - E[i, :, 3:])) + E[j, :, 3:]
        p = K[j] @ Xj
        pu, pv = p[0] / p[2], p[1] / p[2]
        inb = (Xj[2] > 0) & (pu >= 0) & (pu <= w - 1) & (pv >= 0) & (pv <= h - 1)
        dj = dep[j][np.round(pv[inb]).astype(int), np.round(pu[inb]).astype(int)]
        rel = np.abs(Xj[2][inb] - dj) / np.maximum(dj, 1e-6)
        vis = (dj > 0) & (rel < 0.1)
        if vis.sum() > 100:
            errs.append((float(np.median(rel[vis])), float(vis.mean()), i, j))
    med = float(np.median([e[0] for e in errs])) if errs else float("nan")
    if verbose:
        for e in errs[:6]:
            print(f"  frames {e[2]}->{e[3]}: median rel. depth error {100 * e[0]:.2f} % ({100 * e[1]:.0f} % consistent)")
        print(f"  {os.path.basename(d.rstrip('/'))}: median over {len(errs)} pairs {100 * med:.3f} %")
    return med


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "check":
        for d in sys.argv[2:]:
            check(d)
    else:
        sys.exit(__doc__)
