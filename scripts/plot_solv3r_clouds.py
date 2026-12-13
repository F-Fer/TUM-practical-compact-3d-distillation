"""Point clouds of the experiments in the layout of visualize.py --color both: input views over the GT, then one column per method with its fused cloud in image colours (top) and coloured by the
distance to the GT (bottom), titled with the F1 of the scene. Same camera, colours and colour bar as visualize.py / plot_hiroom_compare.py.

Usage: .venv/bin/python scripts/plot_solv3r_clouds.py set=keyframe|ensemble [elev=35] [px=2] [dist=1.0] [cut=0]
Reads results/solv3r/figdata/<set>/{gt.ply, gt_meta.npz, inputs.png, f1.json, <tag>/pcd.ply} (made on tum2 by scripts/slurm_figure_data.sh / figure_data_stage.py; the cloud files are fused TSDF clouds of the
scored predictions after the photometric TTO) and, for the keyframe set, the forward seconds from results/solv3r/study/fig_key.jsonl. Writes results/figures/solv3r_<set>_cloud.png.
  keyframe: ScanNet++ held-out scene 286b55a2bf (100 frames): all views at C = 8 and C = 16, 48 keyframes + 8 cached calls.
  ensemble: HiRoom dev scene 20241230/828738/cam_sampled_08: Solv3R C = 16, DA3-Large, their camera average with fused depth, DA3-Giant.
  cut: drop this fraction of the points on top (along the up direction) of every cloud, to look into a room (0 = none).
"""

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d
from PIL import Image
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_style as S  # noqa: F401  (rcParams)
import visualize as V

opt = dict(a.split("=") for a in sys.argv[1:])
which = opt.get("set", "keyframe")
elev, px, dist, cut = float(opt.get("elev", 35)), int(opt.get("px", 2)), float(opt.get("dist", 1.0)), float(opt.get("cut", 0))
ROOT = V.REPO_ROOT
D = os.path.join(ROOT, "results", "solv3r", "figdata", {"keyframe": "key", "ensemble": "ens"}[which])
SETS = {
    "keyframe": [("full8", "All views, C = 8 + TTO", ("full", 8)), ("full16", "All views, C = 16 + TTO", ("full", 16)), ("key48", "48 keyframes + TTO", ("key", 48))],
    "ensemble": [("S16", "Solv3R + TTO", None), ("L", "DA3-Large + TTO", None), ("S16_LD", "Solv3R + DA3-Large + TTO", None), ("G", "DA3-Giant + TTO", None)],
}
VMAX, UNIT, FACTOR = 0.10, "cm", 100  # the colour scale of the HiRoom / ScanNet++ figures (the metric threshold is 5 cm)

meta = np.load(os.path.join(D, "gt_meta.npz"), allow_pickle=True)
gt_c2w = np.linalg.inv(meta["extrinsics"].astype(np.float64))
up = V.up_vector(gt_c2w)
gt = o3d.io.read_point_cloud(os.path.join(D, "gt.ply"))
bb = gt.get_axis_aligned_bounding_box()
center = bb.get_center()
view = gt_c2w[:, :3, 2].mean(0)
view -= (view @ up) * up
view /= np.linalg.norm(view)
e = np.deg2rad(elev)
eye = center - np.linalg.norm(bb.get_extent()) * dist * (np.cos(e) * view - np.sin(e) * up)
height_cut = np.quantile(np.asarray(gt.points) @ up, 1 - cut) if cut > 0 else None


def keep_below(pcd):
    if height_cut is None:
        return pcd
    return pcd.select_by_index(np.flatnonzero(np.asarray(pcd.points) @ up <= height_cut))


def snap(pcd, size=(800, 600), fov=50):
    """Perspective z-buffer splat of the cloud (Open3D's offscreen renderer needs EGL, which macOS does not have); the camera of visualize.py."""
    w, h = size
    f = (h / 2) / np.tan(np.deg2rad(fov) / 2)
    z = center - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    p = np.asarray(pcd.points) - eye
    c = np.asarray(pcd.colors)
    cam = np.stack([p @ x, p @ y, p @ z], 1)
    ok = cam[:, 2] > 1e-6
    cam, c = cam[ok], c[ok]
    o = np.argsort(-cam[:, 2])
    cam, c = cam[o], c[o]
    u = np.round(f * cam[:, 0] / cam[:, 2] + w / 2).astype(int)
    v = np.round(f * cam[:, 1] / cam[:, 2] + h / 2).astype(int)
    img = np.ones((h, w, 3))
    for dx in range(px):
        for dy in range(px):
            uu, vv = u + dx, v + dy
            k = (uu >= 0) & (uu < w) & (vv >= 0) & (vv < h)
            img[vv[k], uu[k]] = c[k]
    return (img * 255).astype(np.uint8)


gt = keep_below(gt)
tree = cKDTree(np.asarray(gt.points))
f1 = json.load(open(os.path.join(D, "f1.json")))
fwd = {}
if which == "keyframe":
    for line in open(os.path.join(ROOT, "results", "solv3r", "study", "fig_key.jsonl")):
        r = json.loads(line)
        fwd[("full" if r["mode"] == "full" else "key", r["C1"] if r["mode"] == "full" else r["K"])] = r["fwd_s"]
top, bottom = [("Input views", np.asarray(Image.open(os.path.join(D, "inputs.png"))), "")], [("GT", snap(gt), "")]
for tag, label, fkey in SETS[which]:
    pcd = keep_below(o3d.io.read_point_cloud(os.path.join(D, tag, "pcd.ply")))
    if not pcd.has_colors():
        pcd.paint_uniform_color(V.UNIFORM_COLOR)
    err = o3d.geometry.PointCloud(pcd)
    V.color_by_error(err, tree, VMAX)
    sub = f"F1 {100 * f1[tag]:.1f}%" + (f", {fwd[fkey]:.1f} s" if fkey in fwd else "")
    top.append((label, snap(pcd), sub))
    bottom.append(("", snap(err), ""))
cols = len(top)
fig, axes = plt.subplots(2, cols, figsize=(4.6 * cols, 8.2))
for c in range(cols):
    for r, row in enumerate((top, bottom)):
        name, img, sub = row[c]
        axes[r, c].imshow(img)
        axes[r, c].axis("off")
        if name:
            axes[r, c].set_title(name + (f"\n{sub}" if sub else ""), fontsize=13)
fig.tight_layout()
fig.subplots_adjust(bottom=0.09, hspace=0.14)
cb = fig.colorbar(plt.cm.ScalarMappable(cmap=V.ERR_CMAP, norm=plt.Normalize(0, VMAX * FACTOR)), cax=fig.add_axes([0.35, 0.035, 0.3, 0.015]), orientation="horizontal", extend="max")
cb.set_label(f"distance to GT ({UNIT})")
out = os.path.join(ROOT, "results", "figures", f"solv3r_{which}_cloud.png")
fig.savefig(out, dpi=150, bbox_inches="tight")
print(out)
