"""Optimal camera-averaging weights from the measured error covariance of the models (generalised least squares), estimated on the DEV scenes.

Usage: .venv/bin/python scripts/ensemble_weights.py <out.json>
Per dev scene and model the cameras are aligned to the ground truth (scripts/error_correlation.py `errors`) and the per-camera rotation-error vectors are pooled over the scenes where all models of a set exist.
For a set M the covariance Sigma_ab = mean(e_a . e_b) gives the weights w = Sigma^-1 1 / (1^T Sigma^-1 1) (the minimum-variance unbiased combination of errors with this covariance); negative
weights are clipped to 0 and the rest renormalised. Also stored: the inverse-variance weights (diagonal Sigma only), the covariance matrix and the RMS error (deg) of the weighted average predicted
by Sigma for each set, next to the equal-weight prediction. The weights are applied to the held-out scenes by scripts/ensemble_init.py (ens=S16+L~, ...).
"""

import json
import os
import sys

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import ensemble_init as ei
import error_correlation as ec
import run_tto_pba as pba

SETS = [("S16", "L"), ("S16", "V12"), ("S16", "G"), ("V12", "L"), ("V12", "G"), ("L", "G"), ("S16", "V12", "L"), ("S16", "L", "G"), ("V12", "L", "G"), ("S16", "V12", "L", "G")]


def main():
    out_path = sys.argv[1]
    os.chdir(REPO_ROOT)
    models = sorted({m for s in SETS for m in s})
    E = {m: {} for m in models}
    for dataset in ["hiroom", "7scenes", "scannetpp", "dtu64", "eth3d"]:
        data_dir = os.path.join("workspace/evaluation/dvlt", "model_results", dataset)
        scenes = sorted(os.path.dirname(p) for p, _, _ in os.walk(data_dir) if os.path.basename(p) == "unposed")[: pba.DEV[dataset]]
        for scene_dir in scenes:
            scene = os.path.relpath(scene_dir, data_dir)
            rel = os.path.join("model_results", dataset, scene, "unposed", "exports")
            gt = dict(np.load(os.path.join("workspace/evaluation/dvlt", rel, "gt_meta.npz"), allow_pickle=True))
            gtp = {"extrinsics": gt["extrinsics"][:, :3].astype(np.float32)}
            S = len(gtp["extrinsics"])
            if S < 4:
                continue
            for m in models:
                p = os.path.join(ei.DIRS[m], rel, "mini_npz", "results.npz")
                if os.path.exists(p):
                    z = np.load(p)
                    if z["extrinsics"].shape[0] == S:
                        E[m][f"{dataset}/{scene}"] = ec.errors({"extrinsics": z["extrinsics"]}, gtp)[0]
    res = {}
    for M in SETS:
        common = sorted(set.intersection(*[set(E[m]) for m in M]))
        if not common:
            continue
        X = [np.concatenate([E[m][s] for s in common]) for m in M]
        Sig = np.array([[float((a * b).sum(1).mean()) for b in X] for a in X])
        inv1 = np.linalg.solve(Sig + 1e-12 * np.eye(len(M)), np.ones(len(M)))
        w = inv1 / inv1.sum()
        wc = np.clip(w, 0, None)
        wc /= wc.sum()
        wd = 1 / np.diag(Sig)
        wd /= wd.sum()
        var = lambda v: float(v @ Sig @ v)
        eq = np.ones(len(M)) / len(M)
        res["+".join(M)] = {"n_scenes": len(common), "weights": dict(zip(M, map(float, wc))), "weights_unclipped": dict(zip(M, map(float, w))), "weights_invvar": dict(zip(M, map(float, wd))),
                            "cov": Sig.tolist(), "rms_deg": {"members": {m: float(np.degrees(np.sqrt(Sig[i, i]))) for i, m in enumerate(M)}, "equal": float(np.degrees(np.sqrt(var(eq)))),
                                                             "weighted": float(np.degrees(np.sqrt(var(wc)))), "invvar": float(np.degrees(np.sqrt(var(wd))))}}
        r = res["+".join(M)]
        print(f"[w] {'+'.join(M):12s} n={len(common):2d} weights " + " ".join(f"{m} {wc[i]:.2f}" for i, m in enumerate(M)) + f" | predicted rms: " + " ".join(f"{m} {v:.2f}" for m, v in r["rms_deg"]["members"].items())
              + f" | equal {r['rms_deg']['equal']:.2f} weighted {r['rms_deg']['weighted']:.2f} invvar {r['rms_deg']['invvar']:.2f}")
    json.dump(res, open(out_path, "w"), indent=1)


if __name__ == "__main__":
    main()
