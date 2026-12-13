"""Clean point-cloud renders for the talk: a cut-away view of the room, plain and coloured by the distance to the GT.

Usage: .venv/bin/python scripts/plot_talk_clouds.py <scene dir> <name> <up: gt_meta|z> <tag=cloud.ply> ...
  <scene dir> holds gt.ply (mesh or points) and gt_meta.npz; writes results/talk/cloud_<name>_<tag>{,_err}.png and
  cloud_<name>_gt.png. All renders of one call share the camera. Own z-buffer splatting (no OpenGL), so it runs on a Mac.
"""

import os
import sys

import numpy as np
import open3d as o3d
from PIL import Image
from scipy.ndimage import minimum_filter
from scipy.spatial import cKDTree

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "talk")
W, H, SS = 1200, 900, 2  # output size, supersampling
VMAX = 0.10  # m, as in the earlier error figures
BG = np.array([252, 252, 251], float)  # slide and figure background
STOPS = np.array([[200, 203, 206], [242, 183, 50], [210, 50, 45]], float)


def load(path):
    mesh = o3d.io.read_triangle_mesh(path)
    if len(mesh.triangles):
        mesh.compute_vertex_normals()
        o3d.utility.random.seed(0)
        pcd = mesh.sample_points_uniformly(2_000_000)
    else:
        pcd = o3d.io.read_point_cloud(path)
    return np.asarray(pcd.points), np.asarray(pcd.colors) * 255


def render(p, c, eye, target, up, fov=35):
    f = target - eye
    f /= np.linalg.norm(f)
    r = np.cross(f, up)
    r /= np.linalg.norm(r)
    d = np.cross(f, r)
    q = (p - eye) @ np.stack([r, d, f], 1)
    w, h = W * SS, H * SS
    focal = 0.5 * w / np.tan(np.radians(fov) / 2)
    ok = q[:, 2] > 0.05
    u = np.round(focal * q[ok, 0] / q[ok, 2] + w / 2).astype(int)
    v = np.round(focal * q[ok, 1] / q[ok, 2] + h / 2).astype(int)
    z, col = q[ok, 2], c[ok]
    depth = np.full(w * h, np.inf)
    img = np.full((w * h, 3), BG)
    order = np.argsort(-z)  # far first, near overwrites
    for dx in range(-2, 3):
        for dy in range(-2, 3):
            uu, vv = u[order] + dx, v[order] + dy
            m = (uu >= 0) & (uu < w) & (vv >= 0) & (vv < h)
            idx, zz = vv[m] * w + uu[m], z[order][m]
            near = zz < depth[idx]
            depth[idx[near]] = zz[near]
            img[idx[near]] = col[order][m][near]
    depth, img = depth.reshape(h, w), img.reshape(h, w, 3)
    # eye-dome lighting: darken pixels that lie behind their neighbours
    logd = np.log(np.where(np.isfinite(depth), depth, 1e3))
    shade = np.exp(-12 * np.clip(logd - minimum_filter(logd, 5), 0, 0.15))
    img = np.where(np.isfinite(depth)[..., None], img * shade[..., None], BG)
    return Image.fromarray(img.astype(np.uint8)).resize((W, H), Image.LANCZOS)


def main():
    scene, name, upmode, *pairs = sys.argv[1:]
    os.makedirs(OUT, exist_ok=True)
    gp, gc = load(os.path.join(scene, "gt.ply"))
    c2w = np.linalg.inv(np.load(os.path.join(scene, "gt_meta.npz"), allow_pickle=True)["extrinsics"].astype(float))
    up = np.array([0.0, 0, 1]) if upmode == "z" else -c2w[:, :3, 1].mean(0)
    up /= np.linalg.norm(up)
    lo, hi = np.quantile(gp @ up, [0.002, 0.998])
    cut = lo + 0.65 * (hi - lo)  # remove ceiling and upper walls to look into the room
    center = (np.quantile(gp, 0.01, 0) + np.quantile(gp, 0.99, 0)) / 2
    size = np.linalg.norm(np.quantile(gp, 0.99, 0) - np.quantile(gp, 0.01, 0))
    flat = gp - np.outer(gp @ up, up)
    flat -= flat.mean(0)
    long_axis = np.linalg.svd(flat[::100], full_matrices=False)[2][0]
    side = np.cross(up, long_axis)  # look across the long side of the room
    e = np.radians(52)
    eye = center + size * 1.6 * (np.cos(e) * side + np.sin(e) * up)
    tree = cKDTree(gp)

    def save(p, c, file):
        keep = p @ up < cut
        render(p[keep], c[keep], eye, center, up).save(os.path.join(OUT, file))

    save(gp, gc, f"cloud_{name}_gt.png")
    for pair in pairs:
        tag, path = pair.split("=")
        p, c = load(path)
        save(p, c, f"cloud_{name}_{tag}.png")
        dist = tree.query(p, workers=-1)[0]
        t = np.clip(dist / VMAX, 0, 1) * (len(STOPS) - 1)
        err = np.stack([np.interp(t, np.arange(len(STOPS)), STOPS[:, k]) for k in range(3)], 1)
        save(p, err, f"cloud_{name}_{tag}_err.png")
        print(tag, f"median distance to GT {100 * np.median(dist):.1f} cm")


if __name__ == "__main__":
    main()
