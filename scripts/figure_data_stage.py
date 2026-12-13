"""Stage the data of one scene for the point-cloud figures: small files to copy to the laptop, so that the heavy fusion outputs can be deleted on the cluster.

Usage: .venv/bin/python scripts/figure_data_stage.py <dataset> <scene> <out_dir> <voxel> <tag>=<exports dir> [<tag>=<exports dir> ...]
  <exports dir>: .../model_results/<dataset>/<scene>/unposed/exports of a scored run (its fuse/pcd.ply is the fused cloud, gt_meta.npz the ground truth cameras and the image files).
Writes <out_dir>/<tag>/pcd.ply (fused cloud cropped to 1.25 x the GT box and voxel-downsampled, binary), <out_dir>/gt.ply (the GT cloud, same crop / voxel; for ScanNet++ sampled from the mesh with its
colours, HiRoom's fused cloud), <out_dir>/gt_meta.npz (cameras), <out_dir>/inputs.png (six input views) and <out_dir>/f1.json (the F1 of the scene of every tag, from the run's metric_results).
"""

import json
import os
import shutil
import sys

import numpy as np
import open3d as o3d
from PIL import Image

dataset, scene, out_dir, voxel = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
runs = dict(a.split("=", 1) for a in sys.argv[5:])
os.makedirs(out_dir, exist_ok=True)
first = next(iter(runs.values()))
meta = np.load(os.path.join(first, "gt_meta.npz"), allow_pickle=True)
if dataset == "scannetpp":
    mesh = o3d.io.read_triangle_mesh(f"workspace/benchmark_dataset/scannetpp/{scene}/scans/mesh_aligned_0.05.ply")
    gt = mesh.sample_points_uniformly(1_000_000)
elif dataset == "hiroom":
    gt = o3d.io.read_point_cloud(f"workspace/benchmark_dataset/hiroom/fused_pcd/{'-'.join(scene.split('/')[-3:])}.ply")
else:
    sys.exit(f"dataset {dataset} not supported")
bb = gt.get_axis_aligned_bounding_box()
crop = o3d.geometry.AxisAlignedBoundingBox(bb.get_center() - bb.get_extent() * 0.625, bb.get_center() + bb.get_extent() * 0.625)
g = gt.crop(crop).voxel_down_sample(voxel)
o3d.io.write_point_cloud(os.path.join(out_dir, "gt.ply"), g)
print(f"gt: {len(gt.points)} -> {len(g.points)} points")
f1 = {}
for tag, ex in runs.items():
    p = o3d.io.read_point_cloud(os.path.join(ex, "fuse", "pcd.ply")).crop(crop).voxel_down_sample(voxel)
    os.makedirs(os.path.join(out_dir, tag), exist_ok=True)
    o3d.io.write_point_cloud(os.path.join(out_dir, tag, "pcd.ply"), p)
    mp = os.path.join(os.path.abspath(ex).split("/model_results/")[0], "metric_results", f"{dataset}_recon_unposed.json")
    f1[tag] = json.load(open(mp))[scene]["fscore"] if os.path.exists(mp) else None
    print(f"{tag}: {len(p.points)} points, F1 {f1[tag]}")
json.dump(f1, open(os.path.join(out_dir, "f1.json"), "w"))
shutil.copy(os.path.join(first, "gt_meta.npz"), os.path.join(out_dir, "gt_meta.npz"))
files = list(meta["image_files"])
idx = np.linspace(0, len(files) - 1, min(6, len(files))).astype(int)
ims = [Image.open(files[i]).convert("RGB") for i in idx]
w, h = 320, int(320 * ims[0].height / ims[0].width)
canvas = Image.new("RGB", (3 * w, int(np.ceil(len(ims) / 3)) * h), "white")
for k, im in enumerate(ims):
    canvas.paste(im.resize((w, h)), ((k % 3) * w, (k // 3) * h))
canvas.save(os.path.join(out_dir, "inputs.png"))
