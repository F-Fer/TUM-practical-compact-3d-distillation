"""Fused point clouds of one DTU-49 scene before / after the depth TTO, coloured by the distances of the benchmark's own DTU metric (no OpenGL, matplotlib projection).

Usage: EVAL_DIR=<dir with tto/, combo/> .venv/bin/python scripts/plot_depth_clouds.py <scene> -> results/figures/depth_clouds_<scene>.png
Same steps as `DTU._evaluate_reconstruction` of DA3 (seed-42 shuffle, 0.2 mm downsampling, ObsMask, full GT, distances >= 20 mm dropped from the means, GT side restricted to the points above the ground plane).
Top row: distance of every predicted point to the GT (the metric's d2s, called "comp" in DA3's result JSON); bottom row: distance of every GT point to the prediction (s2d, "acc" in the JSON).
The column titles give both means recomputed here; they are checked against the metric JSON.
"""

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d
import sklearn.neighbors as skln
from scipy.io import loadmat

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import visualize as V

scene = sys.argv[1]
os.chdir(V.REPO_ROOT)
DATA = "workspace/benchmark_dataset/dtu"
sid = int(scene[4:])
COLS = [("tto", "DA3-Base + photometric TTO"), ("combo", "+ 16 cells + sparse scale")]
MAXD, VMAX, THRESH, PATCH = 20.0, 6.0, 0.2, 60
rng = np.random.default_rng(0)


def prepare(path):
    """Predicted points as the metric sees them: downsampled and inside the observed volume."""
    p = np.asarray(o3d.io.read_point_cloud(path).points).astype(np.float64)
    np.random.default_rng(42).shuffle(p, axis=0)
    nn = skln.NearestNeighbors(n_neighbors=1, radius=THRESH, algorithm="kd_tree", n_jobs=-1).fit(p)
    keep = np.ones(len(p), bool)
    for i, idx in enumerate(nn.radius_neighbors(p, radius=THRESH, return_distance=False)):
        if keep[i]:
            keep[idx] = 0
            keep[i] = 1
    p = p[keep]
    obs = loadmat(f"{DATA}/SampleSet/mvs_data/ObsMask/ObsMask{sid}_10.mat")
    mask, bb, res = obs["ObsMask"], obs["BB"].astype(np.float32), obs["Res"]
    p = p[((p >= bb[:1] - PATCH) & (p < bb[1:] + PATCH * 2)).all(1)]
    p_in = p
    g = np.around((p - bb[:1]) / res).astype(np.int32)
    ok = ((g >= 0) & (g < np.array(mask.shape))).all(1)
    ok[ok] = mask[g[ok, 0], g[ok, 1], g[ok, 2]].astype(bool)
    return p[ok], p_in  # the metric uses the ObsMask points for d2s and all points of the bounding box for s2d


def nn_dist(a, b):
    nn = skln.NearestNeighbors(n_neighbors=1, algorithm="kd_tree", n_jobs=-1).fit(b)
    return nn.kneighbors(a, n_neighbors=1, return_distance=True)[0][:, 0]


gt = np.asarray(o3d.io.read_point_cloud(f"{DATA}/Points/stl/stl{sid:03}_total.ply").points).astype(np.float64)
plane = loadmat(f"{DATA}/SampleSet/mvs_data/ObsMask/Plane{sid}.mat")["P"].reshape(1, 4)
gt_all = gt
gt = gt[(plane * np.concatenate([gt, np.ones_like(gt[:, :1])], 1)).sum(1) > 0]  # s2d only counts these
meta = np.load(os.path.join(V.scene_dir("tto", "dtu", scene, "unposed"), "gt_meta.npz"), allow_pickle=True)
up = V.up_vector(np.linalg.inv(meta["extrinsics"].astype(np.float64)))
c2w = np.linalg.inv(meta["extrinsics"].astype(np.float64))
view = c2w[:, :3, 2].mean(0)
view -= (view @ up) * up
view /= np.linalg.norm(view)
e = np.deg2rad(35)
fwd = np.cos(e) * view - np.sin(e) * up
right = np.cross(fwd, up)
right /= np.linalg.norm(right)
sup = np.cross(right, fwd)
center = gt.mean(0)


def draw(ax, pts, d):
    sel = rng.permutation(len(pts))[:300000]
    pts, d = pts[sel], d[sel]
    o = np.argsort(-((pts - center) @ fwd))
    xy = np.stack([(pts - center) @ right, (pts - center) @ sup], 1)[o]
    col = np.where((d >= MAXD)[o, None], [[0.55, 0.55, 0.6, 1.0]], V.ERR_CMAP(np.clip(d[o] / VMAX, 0, 1)))
    ax.scatter(*xy.T, c=col, s=1.0, lw=0, rasterized=True)
    ax.set_aspect("equal")
    ax.axis("off")


fig, axes = plt.subplots(2, 2, figsize=(9, 8.6))
for j, (m, title) in enumerate(COLS):
    pred, pred_in = prepare(os.path.join(V.scene_dir(m, "dtu", scene, "unposed"), "fuse", "pcd.ply"))
    d2s, s2d = nn_dist(pred, gt_all), nn_dist(gt, pred_in)
    a, c = d2s[d2s < MAXD].mean(), s2d[s2d < MAXD].mean()
    ref = json.load(open(os.path.join(os.environ["EVAL_DIR"], m, "metric_results", "dtu_recon_unposed.json")))[scene]
    print(f"{m}: recomputed {a:.3f} {c:.3f} | json comp {ref['comp']:.3f} acc {ref['acc']:.3f}")
    draw(axes[0, j], pred, d2s)
    draw(axes[1, j], gt, s2d)
    axes[0, j].set_title(f"{title}\npred → GT {a:.2f} mm\nGT → pred {c:.2f} mm, mean {(a + c) / 2:.2f} mm", fontsize=10)
fig.subplots_adjust(bottom=0.1, hspace=0.02, wspace=0.02)
cb = fig.colorbar(plt.cm.ScalarMappable(cmap=V.ERR_CMAP, norm=plt.Normalize(0, VMAX)), cax=fig.add_axes([0.35, 0.04, 0.3, 0.015]), orientation="horizontal", extend="max")
cb.set_label("distance (mm); grey: ≥ 20 mm, not counted by the metric")
os.makedirs(V.OUT_DIR, exist_ok=True)
fig.savefig(os.path.join(V.OUT_DIR, f"depth_clouds_{scene}.png"), dpi=140, bbox_inches="tight")
print("wrote", scene)
