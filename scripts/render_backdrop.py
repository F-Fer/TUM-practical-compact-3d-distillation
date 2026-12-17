"""Slide backdrops: one saved prediction (e.g. DéjàView + GMR precise) as a coloured point cloud on white, full-frame
16:9, from a few viewpoints. numpy z-buffer splatting (no GL), 2x supersampled; low-confidence pixels, depth-edge
("flying") pixels, the farthest points and isolated points are dropped; far points fade slightly towards white.

    .venv/bin/python scripts/render_backdrop.py <run dir> <out dir> <dataset>/<scene> [...] [W=3840 H=2160 fade=0.35 maxpts=0 frontal=0 elev=20[,10] fov=50]

Writes <out dir>/<dataset>_<scene>_<view>.png per view (front, high, left, right) and <out dir>/contact.jpg.
Needs a few GB of RAM: run it in a CPU job on tum2, not on the login node.
"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gmr_render import cams  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OPT = {"W": 3840, "H": 2160, "fade": 0.35, "ss": 2, "fov": 50.0, "maxpts": 0, "frontal": 0, "elev": "20"}  # maxpts > 0: random subset (RAM)


def cloud(run, ds, scene, maxpts=0):
    ex = os.path.join(REPO, f"workspace/evaluation/dvlt/model_results/{ds}/{scene}/unposed/exports")
    files = [str(f) for f in np.load(f"{ex}/gt_meta.npz", allow_pickle=True)["image_files"]]
    z = np.load(os.path.join(run, f"model_results/{ds}/{scene}/unposed/exports/mini_npz/results.npz"))
    depth, conf, K = z["depth"].astype(np.float32), z["conf"], z["intrinsics"].astype(np.float64)
    Rc, C = cams(z["extrinsics"])
    N, H, W = depth.shape
    ld = np.log(np.maximum(depth, 1e-6))
    edge = np.zeros_like(depth, bool)  # depth discontinuities: a neighbour more than 3 % nearer or farther
    for a in (1, 2):
        g = np.abs(np.diff(ld, axis=a))
        sl = [slice(None)] * 3
        sl[a] = slice(1, None)
        e = g > 0.03
        edge[tuple(sl)] |= e
        sl[a] = slice(None, -1)
        edge[tuple(sl)] |= e
    mask = (conf > np.percentile(conf, 25)) & ~edge & (depth > 0)
    v, u = np.mgrid[0:H, 0:W]
    pts, col = [], []
    keep_frac = min(1.0, maxpts / max(1, mask.sum())) if maxpts else 1.0
    rng = np.random.default_rng(0)
    for n in range(N):
        img = cv2.resize(cv2.imread(files[n])[..., ::-1], (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        m = mask[n] & (rng.random((H, W)) < keep_frac) if keep_frac < 1 else mask[n]
        d = depth[n][m]
        Xc = np.stack([(u[m] - K[n, 0, 2]) / K[n, 0, 0] * d, (v[m] - K[n, 1, 2]) / K[n, 1, 1] * d, d], 1)
        pts.append((Xc @ Rc[n] + C[n]).astype(np.float32))
        col.append(img[m])
    X, c = np.concatenate(pts).astype(np.float32), np.concatenate(col)
    del pts, col
    ctr = np.median(X, 0)
    r = np.linalg.norm(X - ctr, axis=1)
    keep = r < np.percentile(r, 97)
    X, c = X[keep], c[keep]
    # isolated points: voxels (scene radius / 150) with fewer than 4 points
    vs = np.percentile(r, 80) / 150
    key = np.floor((X - X.min(0)) / vs).astype(np.int64)
    key = (key[:, 0] * 73856093) ^ (key[:, 1] * 19349663) ^ (key[:, 2] * 83492791)
    _, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    keep = cnt[inv] >= 4
    up = -Rc[:, 1, :].mean(0)
    look = Rc[:, 2, :].mean(0)
    return X[keep], c[keep], up / np.linalg.norm(up), look


def basis(eye, target, up):
    z = target - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    return np.stack([x, np.cross(z, x), z])


def fit_view(X, direction, up, aspect, fov, fill=0.92, centre=None):
    """Eye and target so that the cloud (0.2-99.8 % of its points) fits inside the frame, centred, seen along `direction`
    from outside (fill = fraction of the frame the larger extent takes). centre: a point kept at the horizontal centre
    of the frame (the cloud is then fitted symmetrically around it)."""
    target = np.median(X, 0) if centre is None else centre.astype(np.float64)
    rad = np.percentile(np.linalg.norm(X - target, axis=1), 80)
    D = 2.5 * rad
    tx, ty = np.tan(np.radians(fov) / 2), np.tan(np.radians(fov) / 2) / aspect
    sub = X[:: max(1, len(X) // 200000)]
    for _ in range(8):
        eye = target - direction * D
        R = basis(eye, target, up)
        Xc = (sub - eye) @ R.T
        ok = Xc[:, 2] > 0.05 * D
        x, y = Xc[ok, 0] / Xc[ok, 2], Xc[ok, 1] / Xc[ok, 2]
        (x0, x1), (y0, y1) = np.percentile(x, [0.2, 99.8]), np.percentile(y, [0.2, 99.8])
        # re-centre, then move so that the wider axis fills `fill` of the frame (contain)
        if centre is None:
            target = target + R[0] * (x0 + x1) / 2 * D + R[1] * (y0 + y1) / 2 * D
            ex = x1 - x0
        else:
            target = target + R[1] * (y0 + y1) / 2 * D
            ex = 2 * max(-x0, x1)
        s = max(ex / (2 * tx), (y1 - y0) / (2 * ty)) / fill
        D *= max(0.5, min(2.0, s))
    return target - direction * D, target


def facade_frame(X, up, look, seed=0):
    """The dominant near-vertical plane (RANSAC on a subset): the middle of its width (1-99 % of its inliers along the
    horizontal, e.g. a symmetric building's axis), its outward normal (towards the cameras) and the vertical in it: the
    cameras' mean up projected onto the plane (their pitch drops out, their roll averages out; the principal axes of
    the inliers were 11 deg off on ETH3D facade, whose wall is not a rectangle)."""
    rng = np.random.default_rng(seed)
    sub = X[rng.choice(len(X), min(len(X), 300000), replace=False)].astype(np.float64)
    tol = 0.01 * np.percentile(np.linalg.norm(sub - np.median(sub, 0), axis=1), 80)
    best, bn = None, 0
    for _ in range(400):
        a, b, c_ = sub[rng.choice(len(sub), 3, replace=False)]
        n = np.cross(b - a, c_ - a)
        if np.linalg.norm(n) < 1e-9:
            continue
        n /= np.linalg.norm(n)
        if abs(n @ up) > 0.3:  # walls only
            continue
        inl = np.abs((sub - a) @ n) < tol
        if inl.sum() > bn:
            best, bn = inl, inl.sum()
    P = sub[best]
    _, _, Vt = np.linalg.svd(P - P.mean(0), full_matrices=False)
    n = Vt[2] if (Vt[2] @ look) < 0 else -Vt[2]
    v = up - n * (up @ n)
    v /= np.linalg.norm(v)
    h = np.cross(v, n)
    ctr = np.median(P, 0)
    s = (P - ctr) @ h
    ctr = ctr + h * (np.percentile(s, 1) + np.percentile(s, 99)) / 2
    return ctr, n, v, bn / len(sub)


def render(X, c, eye, target, up, o):
    W, H, ss = o["W"] * o["ss"], o["H"] * o["ss"], o["ss"]
    R = basis(eye, target, up)
    f = W / 2 / np.tan(np.radians(o["fov"]) / 2)
    Xc = (X - eye) @ R.T
    z = Xc[:, 2]
    ok = z > 1e-3
    Xc, z, col = Xc[ok], z[ok], c[ok]
    u = np.round(f * Xc[:, 0] / z + W / 2).astype(np.int64)
    v = np.round(f * Xc[:, 1] / z + H / 2).astype(np.int64)
    zn, zf = np.percentile(z, [5, 95])
    t = np.clip((z - zn) / max(zf - zn, 1e-6), 0, 1)[:, None]
    col = col * (1 - o["fade"] * t) + o["fade"] * t  # far points fade towards white
    order = np.argsort(-z)
    u, v, col = u[order], v[order], col[order]
    img = np.ones((H * W, 3), np.float32)
    rr = 1 if ss >= 2 else 0
    for du in range(-rr, rr + 1):
        for dv in range(-rr, rr + 1):
            uu, vv = u + du, v + dv
            m = (uu >= 0) & (uu < W) & (vv >= 0) & (vv < H)
            img[vv[m] * W + uu[m]] = col[m]  # the last write (nearest) wins
    img = img.reshape(H, W, 3)
    return cv2.resize(img, (o["W"], o["H"]), interpolation=cv2.INTER_AREA)


def rot(vec, axis, deg):
    a = np.radians(deg)
    return vec * np.cos(a) + np.cross(axis, vec) * np.sin(a) + axis * (axis @ vec) * (1 - np.cos(a))


def main():
    run, out = sys.argv[1:3]
    scenes = [a for a in sys.argv[3:] if "=" not in a]
    o = dict(OPT, **{k: type(OPT[k])(v) for k, v in (a.split("=", 1) for a in sys.argv[3:] if "=" in a)})
    os.makedirs(out, exist_ok=True)
    thumbs = []
    for sc in scenes:
        ds, scene = sc.split("/", 1)
        X, c, up, look = cloud(run, ds, scene, o["maxpts"])
        look = look - up * (look @ up)
        look /= np.linalg.norm(look)
        if o["frontal"]:  # straight at the main wall, its rows level, the cloud centred
            ctr, n, vup, frac = facade_frame(X, up, look)
            print(f"facade plane: {100 * frac:.0f} % of the points, camera pitch {np.degrees(np.arcsin(np.clip(up @ n, -1, 1))):.1f} deg", flush=True)
            for el in [float(e) for e in str(o["elev"]).split(",")]:
                d = -n * np.cos(np.radians(el)) - vup * np.sin(np.radians(el))
                # centred on the cloud's extent in the image (the wall midpoint `ctr` left ETH3D facade 88 px off)
                eye, target = fit_view(X, d, vup, o["W"] / o["H"], o["fov"])
                img = render(X, c, eye, target, vup, o)
                p = os.path.join(out, f"{ds}_{scene.replace('/', '_')}_frontal_e{el:g}_fov{o['fov']:g}.png")
                cv2.imwrite(p, (np.clip(img, 0, 1)[..., ::-1] * 255).round().astype(np.uint8))
                print(p, flush=True)
            continue
        views = {"front": look - 0.5 * up, "high": look - 1.4 * up, "left": rot(look, up, 50) - 0.7 * up,
                 "right": rot(look, up, -50) - 0.7 * up}
        print(f"{sc}: {len(X) / 1e6:.1f} M points", flush=True)
        for name, d in views.items():
            d = d / np.linalg.norm(d)
            eye, target = fit_view(X, d, up, o["W"] / o["H"], o["fov"])
            img = render(X, c, eye, target, up, o)
            p = os.path.join(out, f"{ds}_{scene.replace('/', '_')}_{name}.png")
            cv2.imwrite(p, (np.clip(img, 0, 1)[..., ::-1] * 255).round().astype(np.uint8))
            th = cv2.resize(img, (480, 270), interpolation=cv2.INTER_AREA)
            cv2.putText(th, f"{scene[-14:]} {name}", (6, 262), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0.8, 0, 0), 1, cv2.LINE_AA)
            thumbs.append(th)
            print(p, flush=True)
    if not thumbs:
        return
    cols = 4
    rows = int(np.ceil(len(thumbs) / cols))
    sheet = np.ones((rows * 274, cols * 484, 3), np.float32) * 0.6
    for k, th in enumerate(thumbs):
        sheet[(k // cols) * 274:(k // cols) * 274 + 270, (k % cols) * 484:(k % cols) * 484 + 480] = th
    cv2.imwrite(os.path.join(out, "contact.jpg"), (sheet[..., ::-1] * 255).astype(np.uint8))


if __name__ == "__main__":
    main()
