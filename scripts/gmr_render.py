"""Renderings of one benchmark scene: ground truth next to saved predictions (feed-forward alone, GMR versions, ...),
as coloured point clouds from the depth maps with camera frusta, from one common viewpoint. No GL needed (numpy
z-buffer splatting, matplotlib for the frusta), so it runs on the tum2 login node and on CPU jobs.

    .venv/bin/python scripts/gmr_render.py <dataset> <scene> <out.png> [label=run dir ...]
    e.g. scripts/gmr_render.py hiroom 20241230/828790/cam_sampled_04 results/gmr/analysis/r.png \
        "DéjàView alone=workspace/evaluation/dvlt" "GMR base=workspace/tto/dvlt/gmrv_all/k_m384"

Each prediction (<run>/model_results/<ds>/<scene>/unposed/exports/mini_npz/results.npz: depth, conf, extrinsics,
intrinsics) is aligned to the GT cameras by a Sim(3) fit of the camera centres (Umeyama, refit once without cameras
off by more than 3x the median), as the evaluator aligns before fusion. Top row: RGB points (low-confidence pixels and
the farthest 2 % dropped), GT frusta in black, the method's in its colour. Bottom row: each point coloured by its
distance to the nearest GT point (scale: 5 % of the scene radius), under the GT panel the input frames (GT depth:
HiRoom, 7-Scenes, ScanNet++, ETH3D; DTU has none here, so no bottom row and no GT panel). Panel titles: AUC@3 /
AUC@1 / F1 of that run and scene.
"""
import json
import os
import sys

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lpba_depth_oracle import try_gt  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COLORS = ["#2a78d6", "#7a5fb0", "#c2412d", "#1f8a5b", "#eda100"]
SIZE = (720, 540)  # render W x H per panel
STRIDE = 3


def orth(R):
    U, _, Vt = np.linalg.svd(R)
    return U @ Vt


def cams(ext):
    """world-to-camera [N, 3|4, 4] -> R [N, 3, 3] (orthonormal), centres [N, 3]."""
    R = orth(np.asarray(ext, np.float64)[:, :3, :3])
    t = np.asarray(ext, np.float64)[:, :3, 3]
    return R, -np.einsum("nji,nj->ni", R, t)


def umeyama(src, dst):
    """s, R, t with dst ~ s R src + t."""
    ms, md = src.mean(0), dst.mean(0)
    xs, xd = src - ms, dst - md
    U, S, Vt = np.linalg.svd(xd.T @ xs / len(src))
    D = np.eye(3)
    D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ D @ Vt
    s = np.trace(np.diag(S) @ D) / max(xs.var(0).sum(), 1e-12)
    return s, R, md - s * R @ ms


def align(Cp, Cg):
    s, R, t = umeyama(Cp, Cg)
    r = np.linalg.norm((s * Cp @ R.T + t) - Cg, axis=1)
    keep = r <= 3 * np.median(r) + 1e-9
    if keep.sum() >= 3 and not keep.all():
        s, R, t = umeyama(Cp[keep], Cg[keep])
    return s, R, t


def backproject(depth, K, Rc, C, imgs, mask):
    """World points + colours of the masked pixels (stride STRIDE)."""
    N, H, W = depth.shape
    v, u = np.mgrid[0:H:STRIDE, 0:W:STRIDE]
    pts, col = [], []
    for n in range(N):
        d = depth[n, v, u]
        m = mask[n, v, u] & (d > 0)
        x = (u[m] - K[n, 0, 2]) / K[n, 0, 0] * d[m]
        y = (v[m] - K[n, 1, 2]) / K[n, 1, 1] * d[m]
        Xc = np.stack([x, y, d[m]], 1)
        pts.append(Xc @ Rc[n] + C[n])  # R^T Xc + C, row form
        col.append(imgs[n, v[m], u[m]])
    return np.concatenate(pts).astype(np.float32), np.concatenate(col).astype(np.float32)


def montage(imgs, n=6, cols=3):
    idx = np.linspace(0, len(imgs) - 1, min(n, len(imgs))).astype(int)
    rows = int(np.ceil(len(idx) / cols))
    h, w = imgs.shape[1:3]
    out = np.ones((rows * h, cols * w, 3))
    for k, i in enumerate(idx):
        out[(k // cols) * h:(k // cols + 1) * h, (k % cols) * w:(k % cols + 1) * w] = imgs[i]
    return out


class View:
    def __init__(self, eye, target, up, fov=55.0):
        z = target - eye
        z /= np.linalg.norm(z)
        x = np.cross(z, up)
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        self.R, self.eye = np.stack([x, y, z]), eye
        self.f = SIZE[0] / 2 / np.tan(np.radians(fov) / 2)

    def project(self, X):
        Xc = (X - self.eye) @ self.R.T
        z = Xc[:, 2]
        return np.stack([self.f * Xc[:, 0] / np.maximum(z, 1e-6) + SIZE[0] / 2,
                         self.f * Xc[:, 1] / np.maximum(z, 1e-6) + SIZE[1] / 2], 1), z


def splat(view, X, col, r=1):
    """Z-buffered splats of (2r+1)^2 px; white background."""
    W, H = SIZE
    uv, z = view.project(X)
    ok = z > 1e-3
    uv, z, col = uv[ok], z[ok], col[ok]
    u0, v0 = np.round(uv[:, 0]).astype(np.int64), np.round(uv[:, 1]).astype(np.int64)
    img = np.ones((H * W, 3), np.float32)
    zbuf = np.full(H * W, np.inf, np.float32)
    order = np.argsort(-z)  # far first, near ones overwrite
    for du in range(-r, r + 1):
        for dv in range(-r, r + 1):
            u, v = u0[order] + du, v0[order] + dv
            m = (u >= 0) & (u < W) & (v >= 0) & (v < H)
            idx = v[m] * W + u[m]
            zz = z[order][m]
            img[idx] = col[order][m]  # fancy assignment keeps the last write = the nearest
            zbuf[idx] = np.minimum(zbuf[idx], zz)
    return img.reshape(H, W, 3)


def frusta(ax, view, Rc, C, K, hw, scale, color, lw):
    H, W = hw
    corners = np.array([[0, 0], [W, 0], [W, H], [0, H]], np.float64)
    for n in range(len(C)):
        rays = np.stack([(corners[:, 0] - K[n, 0, 2]) / K[n, 0, 0], (corners[:, 1] - K[n, 1, 2]) / K[n, 1, 1],
                         np.ones(4)], 1) * scale
        P = np.concatenate([C[n][None], rays @ Rc[n] + C[n]])
        uv, z = view.project(P)
        if (z <= 1e-3).any():
            continue
        for a, b in [(0, 1), (0, 2), (0, 3), (0, 4), (1, 2), (2, 3), (3, 4), (4, 1)]:
            ax.plot(uv[[a, b], 0], uv[[a, b], 1], color=color, lw=lw, solid_capstyle="round")


def metric(label, run, ds, scene):
    """AUC@3 / AUC@1 / F1 of the run on the scene: from results/gmr/analysis/scenes.json (scripts/gmr_analysis.py) when
    the label is one of its methods (it has AUC@1 of the feed-forward models too), else from the run's metric files."""
    p = os.path.join(REPO, "results", "gmr", "analysis", "scenes.json")
    if os.path.exists(p):
        v = json.load(open(p)).get(ds, {}).get(scene, {}).get("methods", {}).get(label)
        if v:
            return "  ".join(f"{n} {100 * v[k]:.1f}" for k, n in [("auc03", "AUC@3"), ("auc01", "AUC@1"), ("f1", "F1")]
                             if v.get(k) is not None)
    out = []
    for f, keys in [(f"{ds}_pba.json", ["auc03", "auc01"]), (f"{ds}_pose.json", ["auc03"]),
                    (f"{ds}_recon_unposed.json", ["fscore"])]:
        p = os.path.join(run, "metric_results", f)
        if os.path.exists(p):
            v = json.load(open(p)).get(scene, {})
            out += [f"{dict(auc03='AUC@3', auc01='AUC@1', fscore='F1')[k]} {100 * v[k]:.1f}" for k in keys if k in v]
    return "  ".join(dict.fromkeys(out))


def main():
    ds, scene, out = sys.argv[1:4]
    runs = [a.split("=", 1) for a in sys.argv[4:]]
    os.chdir(REPO)
    ex = f"workspace/evaluation/dvlt/model_results/{ds}/{scene}/unposed/exports"
    gt = np.load(f"{ex}/gt_meta.npz", allow_pickle=True)
    files = [str(f) for f in gt["image_files"]]
    preds = []
    for label, run in runs:
        z = np.load(f"{run}/model_results/{ds}/{scene}/unposed/exports/mini_npz/results.npz")
        preds.append((label, run, {k: z[k] for k in ("depth", "conf", "extrinsics", "intrinsics")}))
    N, H, W = preds[0][2]["depth"].shape
    imgs = np.stack([cv2.resize(cv2.imread(f)[..., ::-1], (W, H), interpolation=cv2.INTER_AREA) for f in files]) / 255.0
    Rg, Cg = cams(gt["extrinsics"])
    h0, w0 = cv2.imread(files[0]).shape[:2]
    Kg = gt["intrinsics"].astype(np.float64).copy()
    Kg[:, 0] *= W / w0
    Kg[:, 1] *= H / h0
    gd = try_gt(files, H, W)
    clouds = []
    if gd is not None:
        far = np.percentile(gd[gd > 0], 98)
        Xg, cg = backproject(gd, Kg, Rg, Cg, imgs, (gd > 0) & (gd < far))
        clouds.append(("ground truth", Xg, cg, Rg, Cg, Kg, None))
    for k, (label, run, p) in enumerate(preds):
        Rp, Cp = cams(p["extrinsics"])
        s, Ra, ta = align(Cp, Cg)
        Rw = Rp @ Ra.T  # world-to-camera rotation in the GT frame
        Cw = s * Cp @ Ra.T + ta
        d = p["depth"] * s
        thr = np.percentile(p["conf"], 10)
        far = np.percentile(d, 98)
        X, c = backproject(d, p["intrinsics"], Rw, Cw, imgs, (p["conf"] > thr) & (d < far))
        clouds.append((label, X, c, Rw, Cw, p["intrinsics"], (COLORS[k % len(COLORS)], run)))
    ref = clouds[0][1]
    target = np.median(ref, 0)
    radius = np.percentile(np.linalg.norm(ref - target, axis=1), 80)
    up = -Rg[:, 1, :].mean(0)
    up /= np.linalg.norm(up)
    look = Rg[:, 2, :].mean(0)
    look -= up * (look @ up)
    look = look / np.linalg.norm(look) if np.linalg.norm(look) > 1e-6 else np.cross(up, [1, 0, 0])
    side = np.cross(up, look)
    eye = target - look * 2.1 * radius + up * 1.3 * radius + side * 0.6 * radius
    view = View(eye, target, up)
    tree = cKDTree(clouds[0][1][:: max(1, len(clouds[0][1]) // 600000)]) if gd is not None else None
    rows = 2 if tree is not None else 1
    fig, axes = plt.subplots(rows, len(clouds), figsize=(4.2 * len(clouds), 3.4 * rows), squeeze=False)
    for col, (label, X, c, Rc, C, K, meta) in enumerate(clouds):
        for row in range(rows):
            ax = axes[row, col]
            if row == 0:
                img = splat(view, X, c)
            elif meta is None:  # the GT panel of the error row: the input images instead
                ax.imshow(montage(imgs))
                ax.set_axis_off()
                ax.set_title("input frames", fontsize=9)
                continue
            else:
                dist = tree.query(X, workers=4)[0] / radius
                img = splat(view, X, plt.cm.magma_r(np.clip(dist / 0.05, 0, 1))[:, :3].astype(np.float32))
            ax.imshow(img)
            fs = 0.12 * radius
            frusta(ax, view, Rg, Cg, Kg, (H, W), fs, "#111111", 0.6)
            if meta is not None:
                frusta(ax, view, Rc, C, K, (H, W), fs, meta[0], 0.9)
            ax.set_xlim(0, SIZE[0])
            ax.set_ylim(SIZE[1], 0)
            ax.set_xticks([])
            ax.set_yticks([])
            for s_ in ax.spines.values():
                s_.set_visible(False)
            if row == 0:
                sub = metric(label, meta[1], ds, scene) if meta else ""
                ax.set_title(f"{label}\n{sub}", fontsize=10, color=meta[0] if meta else "#111111")
    if rows == 2:
        axes[1, 1].set_ylabel("distance to GT surface\n(light 0 → dark ≥ 5 % of scene radius)", fontsize=8)
    fig.suptitle(f"{ds} {scene} ({N} frames)", fontsize=11)
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    fig.savefig(out, dpi=110)
    print(out)


if __name__ == "__main__":
    main()
