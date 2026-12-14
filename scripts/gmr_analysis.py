"""Per-scene and per-pair data of GMR and the baselines on the 81 pose scenes, for the analysis report
(results/gmr/analysis/). No GPU, no evaluator import (numpy only, runs on the login node).

    .venv/bin/python scripts/gmr_analysis.py [out dir, default results/gmr/analysis]

Writes:
- scenes.json: {dataset: {scene: {"frames", "gt_rot_med" (median GT relative rotation over all pairs, deg),
  "gt_rot_max", methods: {name: {auc30, auc03, auc01, f1, time_s}}}}}; auc on the evaluator's pair errors (max of the
  relative rotation and translation-direction angle over all pairs after aligning to frame 0), f1 = recon_unposed
  F-score (HiRoom, 7-Scenes, ScanNet++, ETH3D), time = TTO / pipeline s per scene.
- pairs.npz: per scene the pair errors (deg) of DéjàView alone and the GMR versions + the GT rotation angle of the pair:
  keys "<ds>|<scene>|<what>".
The pair errors are recomputed here from the saved cameras (numpy copy of depth_anything_3.bench.utils.compute_pose)
and checked against each run's stored auc03: equal within 0.01 (the rest: 7-Scenes' near-static pairs at the bin
edges, where the evaluator's float32 quaternions round small rotations, up to 0.3 deg).
"""
import json
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
W = os.path.join(REPO, "workspace")
SETS = ["hiroom", "7scenes", "scannetpp", "dtu64", "eth3d"]
RECON = ["hiroom", "7scenes", "scannetpp", "eth3d"]
GMR = {"turbo": "k_e2s3_288", "fast": "k_m288", "base": "k_m384", "precise": "k_w2"}
GMR_S = {"turbo": "v_wide288_e2", "fast": "v_wide288", "base": "v_lite384", "precise": "k_w2"}
# name -> (run dir with metric_results/<ds>_pba.json (or _pose.json), saved predictions for pair errors?)
METHODS = {
    "DéjàView alone": (f"{W}/evaluation/dvlt", True),
    **{f"GMR {v}": (f"{W}/tto/dvlt/gmrv_all/{r}", True) for v, r in GMR.items()},
    "DA3-SMALL alone": (f"{W}/evaluation/DA3-SMALL", False),
    **{f"DA3-SMALL GMR {v}": (f"{W}/tto/DA3-SMALL/gmrv_all/{r}", False) for v, r in GMR_S.items()},
    "RoMa v2 + BA": (f"{W}/tto/dvlt/roma/turbo_q8k", False),
    "COLMAP": (f"{W}/tto/colmap/incremental", False),
    "GLUEMAP (Pi3)": (f"{W}/tto/gluemap/pi3", False),
    "GLUEMAP (DéjàView)": (f"{W}/tto/gluemap/dvlt", False),
    "Glob3R": (f"{W}/tto/glob3r/default", False),
}


def load(p):
    if not os.path.exists(p):
        return {}
    d = json.load(open(p))
    return {k: v for k, v in d.items() if k != "mean" and isinstance(v, dict)}


def geodesic(D):
    """Rotation angle (deg) of rotation matrices [M, 3, 3]. The evaluator takes it from float32 quaternions, which
    agrees within 0.3 deg (checked on 7-Scenes heads)."""
    return np.degrees(np.arccos(np.clip((np.trace(D, axis1=1, axis2=2) - 1) / 2, -1, 1)))


def hom(e):
    """[N, 3|4, 4] -> [N, 4, 4] with the rotation projected onto SO(3): 7-Scenes' GT rotations are not orthonormal
    (det ~1.0007), which breaks the trace formula (angles clipped to 0) and the transpose as inverse."""
    e = np.asarray(e, np.float64)
    out = np.tile(np.eye(4), (len(e), 1, 1))
    out[:, :3] = e[:, :3]
    U, _, Vt = np.linalg.svd(out[:, :3, :3])
    out[:, :3, :3] = U @ Vt
    return out


def inv(P):
    out = np.tile(np.eye(4, dtype=P.dtype), (len(P), 1, 1))
    Rt = np.transpose(P[:, :3, :3], (0, 2, 1))
    out[:, :3, :3] = Rt
    out[:, :3, 3] = -np.einsum("mij,mj->mi", Rt, P[:, :3, 3])
    return out


def pair_errors(ext, gte):
    """Rotation and translation-direction angle errors (deg) of all pairs i < j, as compute_pose."""
    P, G = hom(ext), hom(gte)
    P, G = P @ inv(P[:1]), G @ inv(G[:1])
    i1, i2 = np.triu_indices(len(P), 1)
    rg, rp = inv(G[i1]) @ G[i2], inv(P[i1]) @ P[i2]
    r = geodesic(np.transpose(rg[:, :3, :3], (0, 2, 1)) @ rp[:, :3, :3])
    a, b = rg[:, :3, 3], rp[:, :3, 3]
    a = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-15)
    b = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-15)
    lt = np.clip(1 - (a * b).sum(1) ** 2, 1e-15, None)
    t = np.degrees(np.arccos(np.sqrt(1 - lt)))
    t = np.minimum(t, np.abs(180 - t))
    return r, t, rg


def auc(e, k):
    h, _ = np.histogram(e, bins=np.arange(k + 1))
    return float(np.mean(np.cumsum(h / len(e))))


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(REPO, "results", "gmr", "analysis")
    os.makedirs(out, exist_ok=True)
    scenes, pairs, worst = {}, {}, 0.0
    for ds in SETS:
        ref = load(f"{W}/tto/dvlt/gmrv_all/k_m384/metric_results/{ds}_pba.json")
        scenes[ds] = {}
        per = {m: (load(f"{d}/metric_results/{ds}_pba.json") or load(f"{d}/metric_results/{ds}_pose.json"),
                   load(f"{d}/metric_results/{ds}_recon_unposed.json")) for m, (d, _) in METHODS.items()}
        for sc in sorted(ref):
            gt = np.load(f"{W}/evaluation/dvlt/model_results/{ds}/{sc}/unposed/exports/gt_meta.npz", allow_pickle=True)
            gte = gt["extrinsics"]
            r0, t0, rg = pair_errors(gte, gte)
            gt_rot = geodesic(rg[:, :3, :3])
            rec = {"frames": int(len(gte)), "gt_rot_med": float(np.median(gt_rot)), "gt_rot_max": float(gt_rot.max()),
                   "methods": {}}
            pairs[f"{ds}|{sc}|gt_rot"] = gt_rot.astype(np.float32)
            for m, (d, has_pred) in METHODS.items():
                pose, recon = per[m]
                if sc not in pose:
                    continue
                v = pose[sc]
                a01 = v.get("auc01")
                if m == "DéjàView alone":
                    a01 = ref[sc]["auc01_init"]
                elif m == "DA3-SMALL alone":
                    a01 = load(f"{W}/tto/DA3-SMALL/gmrv_all/k_m384/metric_results/{ds}_pba.json").get(sc, {}).get("auc01_init")
                rec["methods"][m] = {"auc30": v["auc30"], "auc03": v["auc03"], "auc01": a01,
                                     "f1": recon.get(sc, {}).get("fscore"), "time_s": v.get("opt_s")}
                if has_pred:
                    p = f"{d}/model_results/{ds}/{sc}/unposed/exports/mini_npz/results.npz"
                    if os.path.exists(p):
                        ext = np.load(p)["extrinsics"]
                        r, t, _ = pair_errors(ext, gte)
                        e = np.maximum(r, t)
                        worst = max(worst, abs(auc(e, 3) - v["auc03"]))
                        pairs[f"{ds}|{sc}|{m}"] = e.astype(np.float32)
            scenes[ds][sc] = rec
        print(ds, len(scenes[ds]), "scenes")
    print(f"max |auc03 recomputed - stored| = {worst:.2e}")
    json.dump(scenes, open(os.path.join(out, "scenes.json"), "w"), indent=1)
    np.savez_compressed(os.path.join(out, "pairs.npz"), **pairs)


if __name__ == "__main__":
    main()
