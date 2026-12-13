"""Error correlation and ensemble accuracy of RELATIVE poses between frame pairs, the quantity the pose AUC is built on (no global alignment involved).

Usage: .venv/bin/python scripts/error_relative.py <out.json> [subset=dev|heldout] [models=S16,S8,V12,V8,L,G,B,S] [pairs=300]
Per scene: all frame pairs (i < j) when S <= 25, else `pairs` random pairs (seeded). For a model with world-to-camera rotations R and translations t, the relative pose of j in the frame of i is
R_ij = R_j R_i^T, t_ij = t_j - R_ij t_i; against the ground truth: rotation error = angle of R_ij R_gt_ij^T (vector: its axis-angle), translation-direction error = angle between the unit vectors
of t_ij (vector: their difference, sign-aligned). Reported pooled over the pairs of all scenes: accuracy@3 = share of pairs with max(rotation error, direction error) < 3 deg (the AUC@3 integrand at
its upper threshold), accuracy@1, median error, and for every pair of models the uncentred correlation of the rotation / direction error vectors. Camera ensembles are the cameras of
scripts/ensemble_init.py's `ensemble` (averaged in the frame of the first model), evaluated the same way.
"""

import json
import os
import sys
from itertools import combinations

import numpy as np
from scipy.spatial.transform import Rotation

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import ensemble_init as ei
import run_tto_pba as pba
from depth_anything_3.utils.geometry import as_homogeneous

ENS = [("S16", "V12"), ("S16", "L"), ("S16", "G"), ("V12", "L"), ("V12", "G"), ("L", "G")]
DEFAULTS = {"subset": "dev", "datasets": "hiroom,7scenes,scannetpp,dtu64,eth3d", "models": "S16,S8,V12,V8,L,G,B,S", "pairs": "300"}


def rel(ext, I, J):
    E = as_homogeneous(np.asarray(ext, np.float64))
    R, t = E[:, :3, :3], E[:, :3, 3]
    Rij = np.einsum("nij,nkj->nik", R[J], R[I])
    tij = t[J] - np.einsum("nij,nj->ni", Rij, t[I])
    return Rij, tij / np.maximum(np.linalg.norm(tij, axis=1, keepdims=True), 1e-12)


def pair_errors(ext, gt, I, J):
    Rm, um = rel(ext, I, J)
    Rg, ug = rel(gt, I, J)
    rv = Rotation.from_matrix(np.einsum("nij,nkj->nik", Rm, Rg)).as_rotvec()
    sign = np.sign((um * ug).sum(1, keepdims=True))
    sign[sign == 0] = 1
    dv = um * sign - ug
    ang = np.degrees(np.arccos(np.clip(np.abs((um * ug).sum(1)), -1, 1)))
    return rv, dv, np.maximum(np.degrees(np.linalg.norm(rv, axis=1)), ang)


def main():
    out_path = sys.argv[1]
    cfg = dict(DEFAULTS)
    for a in sys.argv[2:]:
        k, _, v = a.partition("=")
        cfg[k] = v
    os.chdir(REPO_ROOT)
    models = cfg["models"].split(",")
    rng = np.random.default_rng(0)
    acc = {m: {"rv": [], "dv": [], "err": [], "scene": []} for m in models}
    ens = {e: {"err": []} for e in ENS}
    for dataset in cfg["datasets"].split(","):
        data_dir = os.path.join("workspace/evaluation/dvlt", "model_results", dataset)
        scenes = sorted(os.path.dirname(p) for p, _, _ in os.walk(data_dir) if os.path.basename(p) == "unposed")
        n = pba.DEV[dataset]
        for scene_dir in (scenes[:n] if cfg["subset"] == "dev" else scenes[n:]):
            scene = os.path.relpath(scene_dir, data_dir)
            rel_dir = os.path.join("model_results", dataset, scene, "unposed", "exports")
            gt = dict(np.load(os.path.join("workspace/evaluation/dvlt", rel_dir, "gt_meta.npz"), allow_pickle=True))
            gte = gt["extrinsics"][:, :3].astype(np.float64)
            S = len(gte)
            if S < 4:
                continue
            I, J = np.triu_indices(S, 1)
            if len(I) > int(cfg["pairs"]):
                sel = rng.choice(len(I), int(cfg["pairs"]), replace=False)
                I, J = I[sel], J[sel]
            preds = {}
            for m in models:
                p = os.path.join(ei.DIRS[m], rel_dir, "mini_npz", "results.npz")
                if os.path.exists(p):
                    z = np.load(p)
                    if z["extrinsics"].shape[0] == S:
                        preds[m] = {"extrinsics": z["extrinsics"], "depth": np.zeros((S, 2, 2), np.float32), "intrinsics": z["intrinsics"], "conf": np.zeros((S, 2, 2), np.float32)}
            if len(preds) < 2:
                continue
            for m, p in preds.items():
                rv, dv, err = pair_errors(p["extrinsics"], gte, I, J)
                acc[m]["rv"].append(rv); acc[m]["dv"].append(dv); acc[m]["err"].append(err); acc[m]["scene"].append(f"{dataset}/{scene}")
            for e in ENS:
                if all(m in preds for m in e):
                    ee = ei.ensemble({m: preds[m] for m in e}, e)
                    ens[e]["err"].append((f"{dataset}/{scene}", pair_errors(ee["extrinsics"], gte, I, J)[2]))
    res = {"subset": cfg["subset"], "models": {}, "corr": {}, "ens": {}}
    for m in models:
        if acc[m]["err"]:
            e = np.concatenate(acc[m]["err"])
            res["models"][m] = {"n_pairs": len(e), "acc3": float((e < 3).mean()), "acc1": float((e < 1).mean()), "median_deg": float(np.median(e))}
    for a, b in combinations([m for m in models if acc[m]["err"]], 2):
        common = [s for s in acc[a]["scene"] if s in set(acc[b]["scene"])]
        ia = {s: i for i, s in enumerate(acc[a]["scene"])}; ib = {s: i for i, s in enumerate(acc[b]["scene"])}
        o = {"n_scenes": len(common)}
        for key in ("rv", "dv"):
            ea = np.concatenate([acc[a][key][ia[s]] for s in common]); eb = np.concatenate([acc[b][key][ib[s]] for s in common])
            o[f"rho_{key}"] = float((ea * eb).sum() / np.sqrt((ea ** 2).sum() * (eb ** 2).sum()))
        # both wrong together: share of pairs where both members exceed 3 deg, and where exactly one does
        xa = np.concatenate([acc[a]["err"][ia[s]] for s in common]) >= 3; xb = np.concatenate([acc[b]["err"][ib[s]] for s in common]) >= 3
        o["both_wrong"] = float((xa & xb).mean()); o["only_one_wrong"] = float((xa ^ xb).mean())
        res["corr"][f"{a}-{b}"] = o
    for e, d in ens.items():
        if d["err"]:
            sc = [s for s, _ in d["err"]]
            err = np.concatenate([x for _, x in d["err"]])
            member = {}
            for m in e:
                idx = {s: i for i, s in enumerate(acc[m]["scene"])}
                member[m] = float((np.concatenate([acc[m]["err"][idx[s]] for s in sc]) < 3).mean())
            res["ens"]["+".join(e)] = {"n_pairs": len(err), "acc3": float((err < 3).mean()), "acc1": float((err < 1).mean()), "median_deg": float(np.median(err)), "members_acc3": member}
    json.dump(res, open(out_path, "w"), indent=1)
    print(f"[rel] subset {cfg['subset']}")
    for m, v in res["models"].items():
        print(f"[rel] {m:4s} pairs {v['n_pairs']:6d} acc@3 {100 * v['acc3']:.1f}% acc@1 {100 * v['acc1']:.1f}% median {v['median_deg']:.2f} deg")
    for k, v in res["corr"].items():
        print(f"[rel] {k:7s} rho_rot {v['rho_rv']:.2f} rho_dir {v['rho_dv']:.2f} | both >=3deg {100 * v['both_wrong']:.1f}% only one {100 * v['only_one_wrong']:.1f}%")
    for k, v in res["ens"].items():
        print(f"[rel] ens {k:7s} acc@3 {100 * v['acc3']:.1f}% (members " + " ".join(f"{m} {100 * a:.1f}%" for m, a in v["members_acc3"].items()) + f") acc@1 {100 * v['acc1']:.1f}% median {v['median_deg']:.2f}")


if __name__ == "__main__":
    main()
