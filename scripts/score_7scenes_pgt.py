"""7-Scenes pose AUC against the SfM pseudo ground truth of Brachmann et al. (ICCV 2021, "On the Limits of Pseudo
Ground Truth in Visual Camera Re-localisation", https://github.com/tsattler/visloc_pseudo_gt_limitations), next to
the original KinectFusion (D-SLAM) poses from the same release, for every method with saved cameras.

    .venv/bin/python scripts/score_7scenes_pgt.py <pgt repo dir> [out json, default results/gmr/analysis/7scenes_pgt.json]

The benchmark's 100 frames per scene (gt_meta.npz image_files) are looked up in pgt/{sfm,dslam}/7scenes/<scene>_{train,
test}.txt (world-to-camera, COLMAP convention). Pair errors as compute_pose (max of rotation and translation-direction
angle over all frame pairs, gmr_analysis.pair_errors with orthonormalised rotations); a pair with a frame an SfM baseline
did not register counts as a failure, as colmap_score.py. Reads only small npz files. knowledge: evaluation.md.
"""
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gmr_analysis as ga  # noqa: E402

W = ga.W
SRC = f"{W}/evaluation/dvlt"  # gt_meta.npz: the 100 frames of each scene (the same for every method)
SCENES = ["chess", "fire", "heads", "office", "pumpkin", "redkitchen", "stairs"]
# name -> (dir, layout): "pred" = model_results/.../mini_npz/results.npz, "sfm" = scenes/7scenes/<scene>.npz
METHODS = {
    "DA3-SMALL alone": (f"{W}/evaluation/DA3-SMALL", "pred"),
    "DA3-BASE alone": (f"{W}/evaluation/DA3-BASE", "pred"),
    "DA3-LARGE-1.1 alone": (f"{W}/evaluation/DA3-LARGE-1.1", "pred"),
    "DA3-GIANT-1.1 alone": (f"{W}/evaluation/DA3-GIANT-1.1", "pred"),
    "DéjàView alone": (f"{W}/evaluation/dvlt", "pred"),
    **{f"GMR {v}": (f"{W}/tto/dvlt/gmrv_all/{r}", "pred") for v, r in ga.GMR.items()},
    "DA3-SMALL + GMR base (m384)": (f"{W}/tto/DA3-SMALL/gmrv_all/k_m384", "pred"),
    **{f"RoMa v2 + BA {s}": (f"{W}/tto/dvlt/roma/{s}_q8k", "pred") for s in ("turbo", "fast", "base", "precise")},
    "COLMAP incremental": (f"{W}/tto/colmap/incremental", "sfm"),
    "COLMAP global": (f"{W}/tto/colmap/global", "sfm"),
    "GLUEMAP (Pi3)": (f"{W}/tto/gluemap/pi3", "sfm"),
    "GLUEMAP (DéjàView)": (f"{W}/tto/gluemap/dvlt", "sfm"),
    "Glob3R": (f"{W}/tto/glob3r/default", "sfm"),
}


def quat_to_R(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def load_pgt(repo, kind, scene):
    out = {}
    for split in ("train", "test"):
        for line in open(os.path.join(repo, "pgt", kind, "7scenes", f"{scene}_{split}.txt")):
            p = line.split()
            if len(p) < 8:
                continue
            q, t = np.array(p[1:5], float), np.array(p[5:8], float)
            out[p[0]] = np.concatenate([quat_to_R(q), t[:, None]], 1)
    return out


def auc01(e):
    h, _ = np.histogram(e, bins=np.linspace(0, 1, 11))
    return float(np.mean(np.cumsum(h / len(e))))


def metrics(e):
    return {"auc30": 100 * ga.auc(e, 30), "auc03": 100 * ga.auc(e, 3), "auc01": 100 * auc01(e)}


def cams(name, d, layout, scene, n):
    if layout == "pred":
        p = f"{d}/model_results/7scenes/{scene}/unposed/exports/mini_npz/results.npz"
        if not os.path.exists(p):
            return None, None
        return np.load(p)["extrinsics"], np.ones(n, bool)
    p = f"{d}/scenes/7scenes/{scene}.npz"
    if not os.path.exists(p):
        return None, None
    z = np.load(p)
    return z["extrinsics"], z["registered"].astype(bool)


def main():
    repo = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ga.REPO, "results", "gmr", "analysis", "7scenes_pgt.json")
    refs = {}
    for scene in SCENES:
        files = np.load(f"{SRC}/model_results/7scenes/{scene}/unposed/exports/gt_meta.npz", allow_pickle=True)
        keys = ["/".join(f.split("/")[-2:]) for f in files["image_files"]]
        gte = files["extrinsics"]
        sfm, dsl = load_pgt(repo, "sfm", scene), load_pgt(repo, "dslam", scene)
        miss = [k for k in keys if k not in sfm or k not in dsl]
        assert not miss, f"{scene}: {len(miss)} frames without pGT, e.g. {miss[:2]}"
        refs[scene] = {"official": gte, "dslam": np.stack([dsl[k] for k in keys]), "sfm": np.stack([sfm[k] for k in keys])}
        # how far apart the two references are (the noise floor of any method under either)
        r, t, _ = ga.pair_errors(refs[scene]["dslam"], refs[scene]["sfm"])
        e = np.maximum(r, t)
        print(f"{scene:10s} D-SLAM vs SfM pGT: median pair error {np.median(e):.2f} deg, AUC@3 {100 * ga.auc(e, 3):5.1f}")
    res = {}
    for name, (d, layout) in METHODS.items():
        per = {}
        for scene in SCENES:
            ext, reg = cams(name, d, layout, scene, 100)
            if ext is None:
                continue
            i1, i2 = np.triu_indices(len(ext), 1)
            bad = ~(reg[i1] & reg[i2])
            per[scene] = {}
            for ref in ("official", "dslam", "sfm"):
                r, t, _ = ga.pair_errors(ext, refs[scene][ref])
                e = np.maximum(r, t)
                e[bad] = np.inf
                per[scene][ref] = metrics(e)
        if len(per) < len(SCENES):
            print(f"{name}: {len(per)} of {len(SCENES)} scenes, skipped")
            continue
        mean = {ref: {k: float(np.mean([per[s][ref][k] for s in SCENES])) for k in ("auc30", "auc03", "auc01")}
                for ref in ("official", "dslam", "sfm")}
        res[name] = {"scenes": per, "mean": mean}
        print(f"{name:30s} D-SLAM AUC@30/3/1 {mean['dslam']['auc30']:5.1f} {mean['dslam']['auc03']:5.1f} "
              f"{mean['dslam']['auc01']:5.1f} | SfM pGT {mean['sfm']['auc30']:5.1f} {mean['sfm']['auc03']:5.1f} "
              f"{mean['sfm']['auc01']:5.1f}")
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
