"""Pose metrics of COLMAP runs (scripts/colmap_sfm.py) in the format of the sparse-BA runs (metric_results/<ds>_pba.json,
read by sba_sum.py, index_runs.py and plot_roma.py): the evaluator's pair errors (compute_pose: max of the relative
rotation and translation angle over all frame pairs, after aligning both trajectories to frame 0) with every pair that has an unregistered frame counted as a
failure (error infinite: in no AUC bin); auc01 on 0.1-degree bins as in sba_fast.pose_metrics. opt_s = SIFT +
matching + mapping time of the scene; reg_rate = registered frames / frames.

    .venv/bin/python scripts/colmap_score.py workspace/tto/colmap/incremental [workspace/tto/colmap/global ...]
"""
import glob
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "third_party", "Depth-Anything-3", "src"))
from depth_anything_3.bench.utils import calculate_auc_np, closed_form_inverse_se3, se3_to_relative_pose_error  # noqa: E402

SETS = ["hiroom", "7scenes", "scannetpp", "dtu64", "eth3d"]


def hom(e):
    e = np.asarray(e, np.float64)
    out = np.tile(np.eye(4), (len(e), 1, 1))
    out[:, :3] = e[:, :3]
    return torch.from_numpy(out)


def pair_errors(ext, gte, reg):
    """compute_pose's pair errors. Both trajectories are aligned to a common camera first (inv(P_i) P_j of world-to-camera
    poses depends on the world frame): the evaluator's frame 0, or the first registered frame when COLMAP missed frame 0."""
    if reg.sum() < 2:
        return np.full(len(ext) * (len(ext) - 1) // 2, np.inf)
    k = int(np.argmax(reg))
    pred, gt = hom(ext), hom(gte)
    pred, gt = pred @ closed_form_inverse_se3(pred[k][None]), gt @ closed_form_inverse_se3(gt[k][None])
    r, t = se3_to_relative_pose_error(pred, gt, len(ext))
    e = np.maximum(r.cpu().numpy(), t.cpu().numpy()).astype(np.float64)
    i1, i2 = torch.combinations(torch.arange(len(ext)), 2).unbind(-1)
    ok = reg[i1.numpy()] & reg[i2.numpy()]
    e[~ok] = np.inf
    return e


def metrics(e):
    out = {f"auc{k:02d}": float(calculate_auc_np(e, e, max_threshold=k)[0]) for k in (3, 5, 15, 30)}
    out["auc01"] = float(np.mean([(e < x).mean() for x in np.arange(1, 11) / 10]))
    return out


def main():
    src = "workspace/evaluation/dvlt"  # only for gt_meta.npz (GT poses; the same files for every model)
    for run in sys.argv[1:]:
        for ds in SETS:
            files = sorted(glob.glob(os.path.join(run, "scenes", ds, "**", "*.npz"), recursive=True))
            if not files:
                continue
            res = {}
            for f in files:
                scene = os.path.relpath(f, os.path.join(run, "scenes", ds))[:-4]
                d = np.load(f)
                gt = np.load(os.path.join(src, "model_results", ds, scene, "unposed", "exports", "gt_meta.npz"), allow_pickle=True)
                info = json.loads(str(d["info"]))
                info.pop("camera", None)
                res[scene] = {**metrics(pair_errors(d["extrinsics"], gt["extrinsics"], d["registered"])), **info}
            mean = {k: float(np.nanmean([v[k] for v in res.values()])) for k in res[next(iter(res))]}
            os.makedirs(os.path.join(run, "metric_results"), exist_ok=True)
            json.dump({**res, "mean": mean}, open(os.path.join(run, "metric_results", f"{ds}_pba.json"), "w"), indent=2)
            print(f"{run} {ds:9s} {len(res):2d} scenes  AUC@3 {100 * mean['auc03']:5.1f}  AUC@30 {100 * mean['auc30']:5.1f}  "
                  f"AUC@1 {100 * mean['auc01']:5.1f}  registered {100 * mean['reg_rate']:5.1f} %  time {mean['opt_s']:6.1f} s")


if __name__ == "__main__":
    main()
