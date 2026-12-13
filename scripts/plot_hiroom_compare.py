"""DéjàView + TTO (K=12) against Solv3R + TTO (C=16) on one HiRoom scene: fused clouds coloured by the distance to the GT (same views and colours as visualize.py --color error).

Usage: .venv/bin/python scripts/plot_hiroom_compare.py [scene=20241230/828738/cam_sampled_08] [elev=35]
Needs workspace/evaluation/{dvlt_tto,solv3r_C16_tto}/model_results/hiroom/<scene>/unposed/exports/{fuse,gt_meta.npz} (the fuse and gt_meta of tum2's workspace/tto/dvlt/pho_it25 and workspace/time5090/solv3r_C16_tto)
and the F1 of the scene from results/solv3r/f1/<model>/pho_it25/hiroom_recon_unposed.json.
Writes results/figures/dvlt_vs_solv3r_hiroom_<scene>_recon_error_elev<elev>.png
"""

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import visualize as V

opt = dict(a.split("=") for a in sys.argv[1:])
scene = opt.get("scene", "20241230/828738/cam_sampled_08")
elev = float(opt.get("elev", 35))
MODELS = [("dvlt_tto", "dvlt", "DéjàView + TTO (K = 12)"), ("solv3r_C16_tto", "solv3r_C16", "Solv3R + TTO (C = 16)")]
if opt.get("set") == "latent":  # tum1 runs of Solv3R C=8: start, latent optimisation (feature-metric loss), photometric TTO
    MODELS = [("s3_C8", "S:solv3r_C8", "Solv3R, 8 calls"), ("s3_C8_latent", "T:lat_vgg", "+ latent optimisation"), ("s3_C8_tto", "T:pho_it25", "+ photometric TTO")]
os.chdir(V.REPO_ROOT)
cfg = V.DATASETS["hiroom"]
meta = np.load(os.path.join(V.scene_dir(MODELS[0][0], "hiroom", scene, "unposed"), "gt_meta.npz"), allow_pickle=True)
gt_c2w = np.linalg.inv(meta["extrinsics"].astype(np.float64))
up = V.up_vector(gt_c2w)
gt_path = cfg["gt"](scene)
bb = o3d.io.read_point_cloud(gt_path).get_axis_aligned_bounding_box()
crop = o3d.geometry.AxisAlignedBoundingBox(bb.get_center() - bb.get_extent() * 0.75, bb.get_center() + bb.get_extent() * 0.75)
gt = V.load_cloud(gt_path, cfg["voxel"], crop)
tree = cKDTree(np.asarray(gt.points))
view = gt_c2w[:, :3, 2].mean(0)
view -= (view @ up) * up
view /= np.linalg.norm(view)
e = np.deg2rad(elev)
center = bb.get_center()
eye = center - np.linalg.norm(bb.get_extent()) * (np.cos(e) * view - np.sin(e) * up)


def snap(pcd, size=(800, 600), fov=50, px=2):
    """Perspective z-buffer splat of the cloud (Open3D's offscreen renderer needs EGL, which macOS does not have); same camera as V.render."""
    w, h = size
    f = (h / 2) / np.tan(np.deg2rad(fov) / 2)
    z = center - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)  # image y points down
    p = np.asarray(pcd.points) - eye
    c = np.asarray(pcd.colors)
    cam = np.stack([p @ x, p @ y, p @ z], 1)
    ok = cam[:, 2] > 1e-6
    cam, c = cam[ok], c[ok]
    o = np.argsort(-cam[:, 2])  # far to near, near points overwrite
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


panels = [("Input views", V.input_montage(list(meta["image_files"])), ""), ("GT", snap(gt), "")]
for m, f1key, label in MODELS:
    pcd = V.load_cloud(os.path.join(V.scene_dir(m, "hiroom", scene, "unposed"), "fuse", "pcd.ply"), cfg["voxel"], crop)
    V.color_by_error(pcd, tree, cfg["err"][0])
    if f1key.startswith(("S:", "T:")):
        kind, name = f1key.split(":")
        path = f"results/solv3r/evaluation/{name}" if kind == "S" else f"results/solv3r/tto/solv3r_C8/{name}"
        f1 = json.load(open(f"{path}/metric_results/hiroom_recon_unposed.json"))[scene]["fscore"]
    else:
        f1 = json.load(open(f"results/solv3r/f1/{f1key}/pho_it25/hiroom_recon_unposed.json"))[scene]["fscore"]
    panels.append((label, snap(pcd), f"F1 {100 * f1:.1f}%"))
fig, axes = plt.subplots(1, len(panels), figsize=(4.6 * len(panels), 4.2))
for ax, (name, img, sub) in zip(axes, panels):
    ax.imshow(img)
    ax.axis("off")
    ax.set_title(name + (f"\n{sub}" if sub else ""), fontsize=13)
fig.tight_layout()
fig.subplots_adjust(bottom=0.1)
vmax, unit, factor = cfg["err"]
cb = fig.colorbar(plt.cm.ScalarMappable(cmap=V.ERR_CMAP, norm=plt.Normalize(0, vmax * factor)), cax=fig.add_axes([0.35, 0.04, 0.3, 0.025]), orientation="horizontal", extend="max")
cb.set_label(f"distance to GT ({unit})")
out = os.path.join(V.OUT_DIR, ("solv3r_latent_hiroom_" if opt.get("set") == "latent" else "dvlt_vs_solv3r_hiroom_")+f"{scene.replace('/', '-')}_recon_error_elev{elev:g}.png")
fig.savefig(out, dpi=150, bbox_inches="tight")
print(out)
