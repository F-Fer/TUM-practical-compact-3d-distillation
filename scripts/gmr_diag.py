"""GMR with a per-match record against the ground truth: where do the matches the BA uses go wrong?

    .venv/bin/python scripts/gmr_diag.py <src work dir> <dst work dir> [gmr_ba options ...]
    e.g. scripts/gmr_diag.py workspace/evaluation/dvlt workspace/tto/dvlt/gmr_diag/base version=base subset=all save=0

Runs scripts/gmr_ba.py unchanged (same options, same metrics in <dst>/metric_results) with two runtime wrappers:
- refine_pairs: every observation it returns (the matches that enter the BA: overlap confidence above vis_thresh,
  inside the image) is checked against the true correspondence from the GT depth and GT cameras (HiRoom, ScanNet++,
  ETH3D, 7-Scenes; DTU has no GT depth here): e1 = refined match - true target (px at the prediction resolution),
  e0 = the geometric warp of the current geometry - true target (the refiner's input), gt_ok = the GT says the point is
  visible in that frame (source pixel has GT depth, target inside, not occluded by more than 3 %). ETH3D's GT depth is
  of the raw (distorted) DSLR images and the projection is pinhole, so its errors include the lens distortion; 7-Scenes'
  Kinect depth is not registered to the colour images: read both as rough.
- refine_scene: the cameras at the start of every round (round 0 = the feed-forward prediction) and at the end.
Writes <dst>/diag/<ds>/<scene>.npz: obs_* per observation (round, src, dst frame, src pixel, e0, e1, gt_ok, shift;
the source observation of each point is not stored: it is the point's own pixel), at most `MAX_OBS` per round (random,
seeded), R_rounds / t_rounds [rounds + 1, N, 3, (3)], gt_ext [N, 3, 4], H, W, n_obs per round before subsampling.
knowledge: guided-match-refinement (precise vs base on HiRoom).
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gmr_ba as g  # noqa: E402
from lpba_depth_oracle import try_gt  # noqa: E402

MAX_OBS = 400_000
S = {}  # state of the current scene


def project_gt(gd, gR, gt_, gK, i, j, su):
    """True target pixel of source pixel su [M, 2] of frame i [M] in frame j [M]; ok [M] as in gmr_ba.gt_correspondence."""
    N, H, W = gd.shape
    ui, vi = su[:, 0].round().long().clamp(0, W - 1), su[:, 1].round().long().clamp(0, H - 1)
    dg = gd[i, vi, ui]
    ray = torch.stack([(su[:, 0] - gK[i, 0, 2]) / gK[i, 0, 0], (su[:, 1] - gK[i, 1, 2]) / gK[i, 1, 1], torch.ones_like(dg)], -1) * dg[:, None]
    Xw = torch.einsum("mji,mj->mi", gR[i], ray - gt_[i])
    Xc = torch.einsum("mij,mj->mi", gR[j], Xw) + gt_[j]
    z = Xc[:, 2].clamp_min(1e-6)
    tg = torch.stack([gK[j, 0, 0] * Xc[:, 0] / z + gK[j, 0, 2], gK[j, 1, 1] * Xc[:, 1] / z + gK[j, 1, 2]], -1)
    ok = (dg > 0) & (Xc[:, 2] > 1e-6) & (tg[:, 0] >= 0) & (tg[:, 0] <= W - 1) & (tg[:, 1] >= 0) & (tg[:, 1] <= H - 1)
    dj = gd[j, tg[:, 1].round().long().clamp(0, H - 1), tg[:, 0].round().long().clamp(0, W - 1)]
    ok &= (dj > 0) & ((Xc[:, 2] - dj).abs() < 0.03 * dj)
    return tg, ok


def project_cur(depth, R, t, K, i, j, su):
    """Target of source pixel su under the current geometry (the warp the refiners start from)."""
    d = g.sf.bilinear(depth, i, su)
    ray = torch.stack([(su[:, 0] - K[i, 0, 2]) / K[i, 0, 0], (su[:, 1] - K[i, 1, 2]) / K[i, 1, 1], torch.ones_like(d)], -1) * d[:, None]
    Xw = torch.einsum("mji,mj->mi", R[i], ray - t[i])
    Xc = torch.einsum("mij,mj->mi", R[j], Xw) + t[j]
    z = Xc[:, 2].clamp_min(1e-6)
    return torch.stack([K[j, 0, 0] * Xc[:, 0] / z + K[j, 0, 2], K[j, 1, 1] * Xc[:, 1] / z + K[j, 1, 2]], -1)


_refine_pairs = g.refine_pairs


def refine_pairs(m, feats, depth, R, t, K, nb, cfg, Hl, Wl):
    out = _refine_pairs(m, feats, depth, R, t, K, nb, cfg, Hl, Wl)
    rnd = len(S["R"])
    S["R"].append(R.detach().double().cpu().numpy())
    S["t"].append(t.detach().double().cpu().numpy())
    if out is None:
        return out
    fr, ptt, uv, X, shift, prec = out
    dev = fr.device
    # the first observation of each point is its source pixel (refine_pairs appends the source block, then the matches)
    first = torch.full((int(ptt.max()) + 1,), len(ptt), device=dev, dtype=torch.long)
    first = first.scatter_reduce(0, ptt, torch.arange(len(ptt), device=dev), "amin")
    is_src = torch.zeros(len(ptt), dtype=torch.bool, device=dev)
    is_src[first] = True
    o = torch.nonzero(~is_src)[:, 0]
    i, j = fr[first[ptt[o]]], fr[o]
    su, tu = uv[first[ptt[o]]], uv[o]
    S["n_obs"].append(len(o))
    if len(o) > MAX_OBS:
        gen = torch.Generator(device="cpu").manual_seed(rnd)
        keep = torch.randperm(len(o), generator=gen)[:MAX_OBS].to(dev)
        o, i, j, su, tu = o[keep], i[keep], j[keep], su[keep], tu[keep]
    sh = shift[o - torch.searchsorted(torch.nonzero(is_src)[:, 0], o, right=True)] if len(shift) == int((~is_src).sum()) else torch.full_like(su[:, 0], float("nan"))
    t0 = project_cur(depth, R, t, K, i, j, su)
    rec = {"round": torch.full_like(i, rnd), "src": i, "dst": j, "su": su, "shift": sh}
    if S["gt"] is not None:
        tg, ok = project_gt(*S["gt"], i, j, su)
        rec.update(e0=(t0 - tg).norm(dim=-1), e1=(tu - tg).norm(dim=-1), gt_ok=ok)
    S["obs"].append({k: v.detach().cpu() for k, v in rec.items()})
    return out


_refine_scene = g.refine_scene


def refine_scene(files, pred, cfg):
    N, H, W = pred["depth"].shape
    S.update(R=[], t=[], obs=[], n_obs=[], gt=None)
    gd = try_gt(files, H, W)
    if gd is not None:
        import cv2

        h0, w0 = cv2.imread(str(files[0])).shape[:2]
        gK = cfg["_gt_K"].astype(np.float64).copy()
        gK[:, 0] *= W / w0
        gK[:, 1] *= H / h0
        gE = cfg["_gt_ext"]
        S["gt"] = tuple(torch.from_numpy(np.ascontiguousarray(x)).float().cuda() for x in (gd, gE[:, :3, :3], gE[:, :3, 3], gK))
    ext, K, depth, info = _refine_scene(files, pred, cfg)
    out = os.path.join(S["dst"], "diag", S["ds"], S["scene"] + ".npz")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    cat = {k: torch.cat([o[k] for o in S["obs"]]).numpy() for k in S["obs"][0]} if S["obs"] else {}
    R_f, t_f = ext[:, :3, :3].astype(np.float64), ext[:, :3, 3].astype(np.float64)
    np.savez_compressed(out, R_rounds=np.stack(S["R"] + [R_f]), t_rounds=np.stack(S["t"] + [t_f]),
                        gt_ext=cfg["_gt_ext"][:, :3].astype(np.float64), H=H, W=W, n_obs=np.array(S["n_obs"]),
                        **{"obs_" + k: (v.astype(np.float32) if v.dtype == np.float64 else v) for k, v in cat.items()})
    return ext, K, depth, info


def main():
    g.refine_pairs = refine_pairs
    g.refine_scene = refine_scene
    S["dst"] = os.path.abspath(sys.argv[2])
    # the dataset and scene of the output file: gmr_ba.main passes refine_scene only the files, so take them from the
    # gt_meta.npz it loads just before (np.load is wrapped for that, unchanged otherwise)
    _np_load = np.load

    def load(p, *a, **k):  # gmr_ba.main loads <scene>/unposed/exports/gt_meta.npz first for every scene
        p_ = str(p)
        if p_.endswith(os.path.join("unposed", "exports", "gt_meta.npz")):
            parts = p_.split(os.sep)
            mr = parts.index("model_results")
            S["ds"], S["scene"] = parts[mr + 1], "/".join(parts[mr + 2 : -3])
        return _np_load(p, *a, **k)

    g.np.load = load
    g.main()


if __name__ == "__main__":
    main()
