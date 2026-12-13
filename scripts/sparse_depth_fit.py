"""Sparse-anchored smooth depth correction (SwiftNDC-style): triangulate cached RoMa tracks with the TTO cameras (frozen) and fit, per frame, a smooth log-depth correction of the TTO depth to the triangulated points.

Usage: .venv/bin/python scripts/sparse_depth_fit.py <base TTO dir> <tracks cache dir> <dst dir> arms=frame,g2,g4,g8,g4_r100 [datasets=...] [min_views=3] [max_err=2.0]
  tracks cache: the `cache_tracks=<dir>` of run_tto_ba.py (<dir>/<dataset>/<scene>.npz with tracks [N, P, 2] in pixels of the prediction and vis [N, P]).
Arms: `frame` = one scale per frame (median of the log ratio), `g<G>[_r<ridge>]` = bilinear G x G grid per frame (run_tto_ba.fit_grid, ridge toward the median, default 10).
Tracks used: seen in >= min_views frames with a median reprojection error < max_err px and positive depth in every view; frames with < 50 such points keep the scene median.
Writes <dst>/<arm>/model_results/... in the benchmark layout (cameras, confidence untouched).
"""

import os
import shutil
import sys

import numpy as np
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from run_tto_ba import fit_grid


def triangulate(tracks, vis, K, ext, min_views, max_err, device):
    """tracks [N, P, 2] px, vis [N, P] -> points [P, 3], z [N, P] (depth in each view), ok [P]."""
    t = torch.from_numpy(tracks).float().to(device)
    v = torch.from_numpy(vis > 0.5).float().to(device)
    Kt, E = torch.from_numpy(K).float().to(device), torch.from_numpy(ext).float().to(device)
    xn = (t[..., 0] - Kt[:, None, 0, 2]) / Kt[:, None, 0, 0]
    yn = (t[..., 1] - Kt[:, None, 1, 2]) / Kt[:, None, 1, 1]
    P1, P2, P3 = E[:, 0], E[:, 1], E[:, 2]  # [N, 4] rows of [R | t]
    A = torch.cat([xn[..., None] * P3[:, None] - P1[:, None], yn[..., None] * P3[:, None] - P2[:, None]], 0) * torch.cat([v, v], 0)[..., None]  # [2N, P, 4]
    X = torch.linalg.svd(A.permute(1, 0, 2))[2][:, -1]
    X = X[:, :3] / X[:, 3:4].clamp_min(1e-9) * torch.where(X[:, 3:4].abs() < 1e-9, 0.0, 1.0)
    Y = torch.einsum("nij,pj->npi", E[:, :3, :3], X) + E[:, None, :3, 3]
    z = Y[..., 2]
    px = Kt[:, None, 0, 0] * Y[..., 0] / z.clamp_min(1e-6) + Kt[:, None, 0, 2]
    py = Kt[:, None, 1, 1] * Y[..., 1] / z.clamp_min(1e-6) + Kt[:, None, 1, 2]
    err = ((px - t[..., 0]) ** 2 + (py - t[..., 1]) ** 2).sqrt()
    err = torch.where(v > 0, err, torch.full_like(err, float("nan")))
    ok = (v.sum(0) >= min_views) & (torch.nanmedian(err, 0).values < max_err) & ((z > 0) | (v == 0)).all(0)
    return z.cpu().numpy(), ok.cpu().numpy(), v.cpu().numpy() > 0


def correct(depth, tracks, z, ok, seen, arm):
    N, H, W = depth.shape
    data = []
    for i in range(N):
        sel = np.where(ok & seen[i])[0]
        xs, ys = tracks[i, sel, 0].astype(np.float64), tracks[i, sel, 1].astype(np.float64)
        xi, yi = np.round(xs).astype(int), np.round(ys).astype(int)
        inside = (xi >= 0) & (xi < W) & (yi >= 0) & (yi < H)
        xs, ys, xi, yi, sel = xs[inside], ys[inside], xi[inside], yi[inside], sel[inside]
        zd = depth[i, yi, xi].astype(np.float64)
        good = zd > 0
        data.append((xs[good], ys[good], np.log(z[i, sel[good]] / zd[good])))
    scene = np.median(np.concatenate([d[2] for d in data])) if any(len(d[2]) for d in data) else 0.0
    out = []
    for xs, ys, r in data:
        if len(r) < 50:
            out.append(np.full((H, W), scene))
        elif arm == "frame":
            out.append(np.full((H, W), np.median(r)))
        else:
            G, _, ridge = arm[1:].partition("_r")
            out.append(fit_grid(xs, ys, r, H, W, int(G), float(ridge) if ridge else 10.0))
    return depth * np.exp(np.stack(out)).astype(np.float32)


def main():
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    base_dir, cache_dir, dst = sys.argv[1:4]
    opt = {"arms": "frame,g2,g4,g8,g4_r100", "datasets": "hiroom,7scenes,scannetpp,eth3d,dtu", "min_views": "3", "max_err": "2.0"}
    for a in sys.argv[4:]:
        k, _, v = a.partition("=")
        opt[k] = v
    sys.stdout.reconfigure(line_buffering=True)
    device = torch.device("cuda")
    for dataset in opt["datasets"].split(","):
        root = os.path.join(base_dir, "model_results", dataset)
        scenes = sorted(os.path.dirname(p) for p, _, _ in os.walk(root) if os.path.basename(p) == "unposed")
        for scene_dir in scenes:
            scene = os.path.relpath(scene_dir, root)
            cache = os.path.join(cache_dir, dataset, scene + ".npz")
            if not os.path.exists(cache):
                print(f"[sparse] {dataset} {scene}: no track cache, skipped")
                continue
            exports = os.path.join(scene_dir, "unposed", "exports")
            base = dict(np.load(os.path.join(exports, "mini_npz", "results.npz")))
            c = np.load(cache)
            z, ok, seen = triangulate(c["tracks"], c["vis"], base["intrinsics"], base["extrinsics"], int(opt["min_views"]), float(opt["max_err"]), device)
            for arm in opt["arms"].split(","):
                depth = correct(base["depth"], c["tracks"], z, ok, seen, arm)
                out_exports = os.path.join(dst, "sparse_" + arm, "model_results", dataset, scene, "unposed", "exports")
                os.makedirs(os.path.join(out_exports, "mini_npz"), exist_ok=True)
                np.savez(os.path.join(out_exports, "mini_npz", "results.npz"), **{**base, "depth": depth})
                shutil.copy(os.path.join(exports, "gt_meta.npz"), os.path.join(out_exports, "gt_meta.npz"))
            print(f"[sparse] {dataset} {scene}: {int(ok.sum())} of {ok.size} tracks triangulated")


if __name__ == "__main__":
    main()
