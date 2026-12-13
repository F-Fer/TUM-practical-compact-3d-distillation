"""Are the pose errors of different models different, so that averaging their cameras makes sense? Measured on saved benchmark predictions against the ground truth.

Usage: .venv/bin/python scripts/error_correlation.py <out.json> [subset=dev|heldout] [datasets=hiroom,7scenes,scannetpp,dtu64,eth3d] [models=S16,S8,V12,V8,L,G,B,S]
For every scene and model the cameras are aligned to the ground truth (rotation by Kabsch over the camera orientations, scale and translation by least squares over the centres, the same
alignment as scripts/ensemble_init.py uses between models), then per camera: rotation error (axis-angle vector of R_model R_gt^T, radians) and centre error (3-vector divided by the RMS spread
of the ground-truth centres of the scene). Reported (pooled over all cameras of all scenes, and the mean of the per-scene values):
  rms_rot_deg, rms_cen    root-mean-square error of every model;
  rho_rot, rho_cen         uncentred correlation of the error vectors of two models, sum(e_a . e_b) / sqrt(sum|e_a|^2 sum|e_b|^2): 1 = the same error, 0 = independent;
  ens: the camera ensemble of ensemble_init.ensemble (cameras averaged in the frame of the first model) aligned to the GT the same way, its RMS rotation error, the error that independent / the
       measured correlated errors would give for the mean of two models, sqrt((s_a^2 + s_b^2 + 2 cov) / 4), and the share of scenes in which model a has the lower rotation error than model b.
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

PAIRS_ENS = [("S16", "V12"), ("S16", "L"), ("S16", "G"), ("S16", "B"), ("V12", "L"), ("V12", "G"), ("L", "G"), ("S8", "V8")]
DEFAULTS = {"subset": "dev", "datasets": "hiroom,7scenes,scannetpp,dtu64,eth3d", "models": "S16,S8,V12,V8,L,G,B,S"}


def errors(pred, gt):
    """Per camera rotation-error vectors [S,3] (rad) and centre-error vectors [S,3] (scene-normalised) of `pred` aligned to the ground truth `gt`."""
    R, c = ei.align(pred, gt)
    Rg, cg = ei.cam(gt)
    rot = Rotation.from_matrix(np.einsum("nij,nkj->nik", R, Rg)).as_rotvec()
    scale = np.sqrt(((cg - cg.mean(0)) ** 2).sum(1).mean())
    return rot, (c - cg) / max(scale, 1e-9)


def main():
    out_path = sys.argv[1]
    cfg = dict(DEFAULTS)
    for a in sys.argv[2:]:
        k, _, v = a.partition("=")
        cfg[k] = v
    os.chdir(REPO_ROOT)
    models = cfg["models"].split(",")
    E = {m: {"rot": [], "cen": [], "scene": []} for m in models}
    ens = {p: {"rot": [], "scene": []} for p in PAIRS_ENS}
    n_scenes = 0
    for dataset in cfg["datasets"].split(","):
        data_dir = os.path.join("workspace/evaluation/dvlt", "model_results", dataset)
        scenes = sorted(os.path.dirname(p) for p, _, _ in os.walk(data_dir) if os.path.basename(p) == "unposed")
        n = pba.DEV[dataset]
        scenes = scenes[:n] if cfg["subset"] == "dev" else scenes[n:]
        for scene_dir in scenes:
            scene = os.path.relpath(scene_dir, data_dir)
            rel = os.path.join("model_results", dataset, scene, "unposed", "exports")
            gt = dict(np.load(os.path.join("workspace/evaluation/dvlt", rel, "gt_meta.npz"), allow_pickle=True))
            gtp = {"extrinsics": gt["extrinsics"][:, :3].astype(np.float32)}
            S = len(gt["image_files"])
            preds = {}
            for m in models:
                p = os.path.join(ei.DIRS[m], rel, "mini_npz", "results.npz")
                if os.path.exists(p):
                    z = np.load(p)
                    if z["extrinsics"].shape[0] == S:
                        preds[m] = {"extrinsics": z["extrinsics"], "depth": z["depth"][:1], "intrinsics": z["intrinsics"], "conf": z["conf"][:1]}
            if S < 4 or len(preds) < 2:
                continue
            n_scenes += 1
            for m, p in preds.items():
                rot, cen = errors(p, gtp)
                E[m]["rot"].append(rot)
                E[m]["cen"].append(cen)
                E[m]["scene"].append(f"{dataset}/{scene}")
            for pair in PAIRS_ENS:
                if all(m in preds for m in pair):
                    e = ei.ensemble({m: {**preds[m], "depth": np.zeros((S, 2, 2), np.float32)} for m in pair}, pair)
                    ens[pair]["rot"].append(errors(e, gtp)[0])
                    ens[pair]["scene"].append(f"{dataset}/{scene}")
    res = {"n_scenes": n_scenes, "subset": cfg["subset"], "models": {}, "pairs": {}, "ens": {}}
    for m in models:
        if E[m]["rot"]:
            r = np.concatenate(E[m]["rot"])
            c = np.concatenate(E[m]["cen"])
            res["models"][m] = {"n_scenes": len(E[m]["rot"]), "n_cams": len(r), "rms_rot_deg": float(np.degrees(np.sqrt((r ** 2).sum(1).mean()))),
                                "median_rot_deg": float(np.degrees(np.median(np.linalg.norm(r, axis=1)))), "rms_cen": float(np.sqrt((c ** 2).sum(1).mean()))}
    for a, b in combinations([m for m in models if E[m]["rot"]], 2):
        common = [s for s in E[a]["scene"] if s in set(E[b]["scene"])]
        if not common:
            continue
        ia = {s: i for i, s in enumerate(E[a]["scene"])}
        ib = {s: i for i, s in enumerate(E[b]["scene"])}
        out = {"n_scenes": len(common)}
        for key in ("rot", "cen"):
            ea = np.concatenate([E[a][key][ia[s]] for s in common])
            eb = np.concatenate([E[b][key][ib[s]] for s in common])
            out[f"rho_{key}"] = float((ea * eb).sum() / np.sqrt((ea ** 2).sum() * (eb ** 2).sum()))
            per = [float((E[a][key][ia[s]] * E[b][key][ib[s]]).sum() / max(np.sqrt((E[a][key][ia[s]] ** 2).sum() * (E[b][key][ib[s]] ** 2).sum()), 1e-12)) for s in common]
            out[f"rho_{key}_scene_mean"] = float(np.mean(per))
        ra, rb = [np.concatenate([E[m]["rot"][i[s]] for s in common]) for m, i in ((a, ia), (b, ib))]
        sa2, sb2, cov = (ra ** 2).sum(1).mean(), (rb ** 2).sum(1).mean(), (ra * rb).sum(1).mean()
        out["rms_pred_mean_deg"] = float(np.degrees(np.sqrt((sa2 + sb2 + 2 * cov) / 4)))
        out["rms_if_independent_deg"] = float(np.degrees(np.sqrt((sa2 + sb2) / 4)))
        out["share_a_better"] = float(np.mean([np.linalg.norm(E[a]["rot"][ia[s]], axis=1).mean() < np.linalg.norm(E[b]["rot"][ib[s]], axis=1).mean() for s in common]))
        res["pairs"][f"{a}-{b}"] = out
    for (a, b), d in ens.items():
        if d["rot"]:
            r = np.concatenate(d["rot"])
            res["ens"][f"{a}+{b}"] = {"n_scenes": len(d["rot"]), "rms_rot_deg": float(np.degrees(np.sqrt((r ** 2).sum(1).mean()))), "median_rot_deg": float(np.degrees(np.median(np.linalg.norm(r, axis=1))))}
    json.dump(res, open(out_path, "w"), indent=1)
    print(f"[corr] {n_scenes} scenes ({cfg['subset']})")
    for m, v in res["models"].items():
        print(f"[corr] {m:4s} n={v['n_scenes']:2d} rms rot {v['rms_rot_deg']:.2f} deg median {v['median_rot_deg']:.2f} rms centre {v['rms_cen']:.3f}")
    for k, v in res["pairs"].items():
        print(f"[corr] {k:7s} n={v['n_scenes']:2d} rho_rot {v['rho_rot']:.2f} (scene mean {v['rho_rot_scene_mean']:.2f}) rho_cen {v['rho_cen']:.2f} | mean of the two: predicted rms {v['rms_pred_mean_deg']:.2f} deg (independent {v['rms_if_independent_deg']:.2f}) | a better in {100 * v['share_a_better']:.0f}% of scenes")
    for k, v in res["ens"].items():
        print(f"[corr] ens {k:7s} n={v['n_scenes']:2d} measured rms rot {v['rms_rot_deg']:.2f} deg median {v['median_rot_deg']:.2f}")


if __name__ == "__main__":
    main()
