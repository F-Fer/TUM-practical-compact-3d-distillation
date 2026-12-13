"""Fused point clouds of one HiRoom scene for the Solv3R study: columns = solver calls C, rows = Solv3R, + photometric TTO, + feature-metric TTO.

Usage:
    .venv/bin/python scripts/visualize_solv3r.py [--color error|rgb] [--elev 35]

Same rendering as scripts/visualize.py (viewpoint behind the mean GT camera, raised by --elev; colour = image colours or distance to GT). Reads the
fused clouds that scripts/run_recon_tum1.sh scored, copied to workspace/solv3r_viz/<base|pho|fmh>_C<C>.ply (plus gt_meta.npz of the scene), and the
F1 of each cloud from results/solv3r/. Writes results/figures/solv3r_hiroom_<scene>_recon_<color>_elev<elev>.png.
"""

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d
import visualize as V
from scipy.spatial import cKDTree

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCENE = "20241230/828738/cam_sampled_08"
CS = [2, 3, 4, 8, 16]
ROWS = [("base", "Solv3R", "evaluation/solv3r_C{c}"), ("pho", "+ photometric TTO", "tto/solv3r_C{c}/pho_it25"), ("fmh", "+ feature-metric TTO", "tto/solv3r_C{c}/fmh_it25")]


def f1(c, root):
    path = os.path.join(REPO_ROOT, "results", "solv3r", root.format(c=c), "metric_results", "hiroom_recon_unposed.json")
    return 100 * json.load(open(path))[SCENE]["fscore"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--color", default="error", choices=["error", "rgb"])
    ap.add_argument("--elev", type=float, default=35)
    ap.add_argument("--dist", type=float, default=1.0)
    ap.add_argument("--point-size", type=float, default=2)
    args = ap.parse_args()
    os.chdir(REPO_ROOT)
    cfg = V.DATASETS["hiroom"]
    viz = os.path.join(REPO_ROOT, "workspace", "solv3r_viz")

    meta = np.load(os.path.join(viz, "gt_meta.npz"), allow_pickle=True)
    gt_c2w = np.linalg.inv(meta["extrinsics"].astype(np.float64))
    up = V.up_vector(gt_c2w)
    gt = o3d.io.read_point_cloud(cfg["gt"](SCENE))
    gt_bbox = gt.get_axis_aligned_bounding_box()
    crop = o3d.geometry.AxisAlignedBoundingBox(gt_bbox.get_center() - gt_bbox.get_extent() * 0.75, gt_bbox.get_center() + gt_bbox.get_extent() * 0.75)
    gt_cloud = V.load_cloud(cfg["gt"](SCENE), cfg["voxel"], crop)
    gt_tree = cKDTree(np.asarray(gt_cloud.points))

    center = gt_bbox.get_center()
    view = gt_c2w[:, :3, 2].mean(0)
    view -= (view @ up) * up
    view /= np.linalg.norm(view)
    radius = np.linalg.norm(gt_bbox.get_extent()) * args.dist
    e = np.deg2rad(args.elev)
    eye = center - radius * (np.cos(e) * view - np.sin(e) * up)
    snap = lambda pcd: V.render(pcd, eye, center, up, (800, 600), args.point_size)

    fig, axes = plt.subplots(len(ROWS), len(CS) + 1, figsize=(4 * (len(CS) + 1), 3.6 * len(ROWS) + 0.4), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    axes[0, 0].imshow(V.input_montage(list(meta["image_files"])))
    axes[0, 0].set_title("Input views", fontsize=12)
    axes[1, 0].imshow(snap(gt_cloud))
    axes[1, 0].set_title("GT", fontsize=12)
    for r, (name, label, root) in enumerate(ROWS):
        for j, c in enumerate(CS):
            pcd = V.load_cloud(os.path.join(viz, f"{name}_C{c}.ply"), cfg["voxel"], crop)
            if args.color == "error":
                V.color_by_error(pcd, gt_tree, cfg["err"][0])
            ax = axes[r, j + 1]
            ax.imshow(snap(pcd))
            ax.set_title((f"C = {c}\n" if r == 0 else "") + f"F1 {f1(c, root):.1f}%", fontsize=12)
    fig.tight_layout()
    fig.subplots_adjust(left=0.01, bottom=0.07 if args.color == "error" else 0.02, wspace=0.12)
    for r, (_, label, _) in enumerate(ROWS):  # row labels left of the first model column
        box = axes[r, 1].get_position()
        fig.text(box.x0 - 0.006, (box.y0 + box.y1) / 2, label, rotation=90, va="center", ha="right", fontsize=12)
    if args.color == "error":
        vmax, unit, factor = cfg["err"]
        cax = fig.add_axes([0.35, 0.025, 0.3, 0.012])
        cb = fig.colorbar(plt.cm.ScalarMappable(cmap=V.ERR_CMAP, norm=plt.Normalize(0, vmax * factor)), cax=cax, orientation="horizontal", extend="max")
        cb.set_label(f"distance to GT ({unit})")
    out = os.path.join(REPO_ROOT, "results", "figures", f"solv3r_hiroom_{SCENE.replace('/', '-')}_recon_{args.color}_elev{args.elev:g}.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(out)


if __name__ == "__main__":
    main()
