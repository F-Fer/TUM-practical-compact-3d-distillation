"""Depth-only arms on top of a TTO result (cameras frozen): pixel filters and a per-pixel depth refinement. Writes benchmark-layout prediction sets, scored with eval_tto.py.

Usage: .venv/bin/python scripts/depth_arms.py <base TTO dir> <dst dir> arms=conf0.1,geo0.03_2,free [datasets=hiroom,7scenes,scannetpp,eth3d,dtu] [scenes=a,b] [max_scenes=N]
  base TTO dir: a run_tto_pba.py output (<dir>/model_results/<ds>/<scene>/unposed/exports/{mini_npz/results.npz,gt_meta.npz}); its cameras and depth are the start of every arm.
Arms (comma separated; the benchmark's TSDF fusion skips pixels of depth 0, so a filter sets them to 0):
  conf<q>          zero the pixels below the per-scene DA3 confidence quantile q
  geo<tau>_<m>     zero the pixels whose depth agrees (relative difference < tau after reprojection) with fewer than m of the 6 nearest cameras (cameras with no view of the pixel don't vote)
  free[<key>=<v>,...]   per-pixel log-depth refinement, cameras frozen: Adam on a 3-scale residual of log depth, loss = photometric (locally normalised grey) + multi-view depth consistency
                   + confidence-weighted prior towards the start + edge-aware smoothness; keys: visits (Adam steps per frame, 8 frames a step), w_geo, w_prior, w_tv, lr (written free-w_prior=0.2-w_tv=0.5)
  <arm>+geo<tau>_<m> / <arm>+conf<q>   an arm followed by a filter
"""

import os
import shutil
import sys

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import run_tto_pba as pba


def centres(ext):
    R, t = ext[:, :3, :3], ext[:, :3, 3]
    return -np.einsum("nba,nb->na", R, t)


def neighbours(ext, k):
    c = torch.from_numpy(centres(ext))
    d = torch.cdist(c, c) + torch.eye(len(c)) * 1e9
    return d.topk(min(k, len(c) - 1), largest=False).indices.numpy()


def project(depth_i, K_i, ext_i, K_j, ext_j):
    """Pixels of view i (depth_i [h, w]) into view j: (u, v) in pixels of j [h, w, 2], depth in j [h, w]. Intrinsics already at this resolution."""
    h, w = depth_i.shape
    v, u = torch.meshgrid(torch.arange(h, device=depth_i.device).float() + 0.5, torch.arange(w, device=depth_i.device).float() + 0.5, indexing="ij")
    x = torch.stack([(u - K_i[0, 2]) / K_i[0, 0], (v - K_i[1, 2]) / K_i[1, 1], torch.ones_like(u)], -1) * depth_i[..., None]
    Xw = (x - ext_i[:3, 3]) @ ext_i[:3, :3]  # R^T (x - t)
    y = Xw @ ext_j[:3, :3].T + ext_j[:3, 3]
    z = y[..., 2]
    uv = torch.stack([K_j[0, 0] * y[..., 0] / z.clamp_min(1e-6) + K_j[0, 2], K_j[1, 1] * y[..., 1] / z.clamp_min(1e-6) + K_j[1, 2]], -1)
    return uv, z


def sample(img, uv):
    """img [C, h, w] at pixel coordinates uv [h, w, 2] (bilinear), also returns the in-image mask."""
    h, w = img.shape[-2:]
    g = torch.stack([uv[..., 0] / w * 2 - 1, uv[..., 1] / h * 2 - 1], -1)[None]
    out = F.grid_sample(img[None], g, mode="bilinear", padding_mode="zeros", align_corners=False)[0]
    return out, (g[0, ..., 0].abs() < 1) & (g[0, ..., 1].abs() < 1)


def geo_filter(depth, K, ext, tau, m, nbrs, device):
    keep = np.ones(depth.shape, bool)
    D = torch.from_numpy(depth).float().to(device)
    Kt, Et = torch.from_numpy(K).float().to(device), torch.from_numpy(ext).float().to(device)
    for i in range(len(depth)):
        votes, seen = torch.zeros_like(D[i]), torch.zeros_like(D[i])
        for j in nbrs[i]:
            uv, z = project(D[i], Kt[i], Et[i], Kt[j], Et[j])
            dj, inside = sample(D[j][None], uv)
            inside = inside & (z > 0) & (dj[0] > 0)
            ok = inside & ((z - dj[0]).abs() / dj[0].clamp_min(1e-6) < tau)
            occl = inside & (z > dj[0] * (1 + tau))  # behind the neighbour's surface: not a vote either way
            seen += (inside & ~occl).float()
            votes += ok.float()
        need = torch.clamp(seen, max=m)  # views that see the pixel at all: at most m are required
        keep[i] = ((votes >= need) & (seen > 0)).cpu().numpy() | (seen == 0).cpu().numpy()
    return keep


def local_norm(g, k=5):
    mu = F.avg_pool2d(g, k, 1, k // 2)
    var = F.avg_pool2d(g * g, k, 1, k // 2) - mu * mu
    return (g - mu) / (var.clamp_min(1e-4).sqrt() + 0.05)


def free_depth(images, depth, conf, K, ext, nbrs, device, visits=60, w_geo=1.0, w_prior=0.05, w_tv=0.1, lr=1e-2, scale=2, batch=8, seed=0):
    """Per-pixel log-depth refinement with frozen cameras. images [N, 3, H, W] in [0, 1]; depth/conf [N, H, W]; returns the refined depth at the input resolution."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    N, H, W = depth.shape
    h, w = H // scale, W // scale
    D0 = F.interpolate(torch.from_numpy(depth).float()[:, None].to(device), (h, w), mode="bilinear", align_corners=False)[:, 0]
    gray = F.interpolate(images.mean(1, keepdim=True), (h, w), mode="area")
    Ln = local_norm(gray)
    Kt = torch.from_numpy(K).float().to(device).clone()
    Kt[:, 0] *= w / W
    Kt[:, 1] *= h / H
    Et = torch.from_numpy(ext).float().to(device)
    c = torch.from_numpy(conf).float().to(device)
    q = (c.flatten().argsort().argsort().float() / c.numel()).reshape(c.shape)  # per-scene confidence rank in [0, 1]
    q = F.interpolate(q[:, None], (h, w), mode="bilinear", align_corners=False)[:, 0]
    gx = (Ln[:, :, :, 1:] - Ln[:, :, :, :-1]).abs()[:, 0]
    gy = (Ln[:, :, 1:, :] - Ln[:, :, :-1, :]).abs()[:, 0]
    sizes = [(max(h // 16, 2), max(w // 16, 2)), (max(h // 8, 2), max(w // 8, 2)), (max(h // 4, 2), max(w // 4, 2))]
    params = [torch.zeros(N, 1, a, b, device=device, requires_grad=True) for a, b in sizes]
    opt = torch.optim.Adam(params, lr=lr)

    def residual(idx):
        return sum(F.interpolate(p[idx], (h, w), mode="bilinear", align_corners=False) for p in params)[:, 0]

    for it in range(int(np.ceil(visits * N / batch))):
        src = torch.randperm(N, generator=g)[:batch].tolist()
        r = residual(src)
        loss = 0.0
        for a, i in enumerate(src):
            Di = D0[i] * torch.exp(r[a])
            j = int(nbrs[i][int(torch.randint(len(nbrs[i]), (1,), generator=g))])
            with torch.no_grad():
                Dj = D0[j] * torch.exp(residual([j])[0])
            uv, z = project(Di, Kt[i], Et[i], Kt[j], Et[j])
            Ij, inside = sample(Ln[j], uv)
            dj, _ = sample(Dj[None], uv)
            valid = inside & (z > 0) & ~((z > dj[0] * 1.05) & (dj[0] > 0))  # not occluded in j
            vf = valid.float()
            photo = F.huber_loss(Ij[0], Ln[i, 0], reduction="none", delta=0.5)
            geo = F.huber_loss(torch.log(z.clamp_min(1e-6)), torch.log(dj[0].clamp_min(1e-6)), reduction="none", delta=0.05)
            denom = vf.sum().clamp_min(1.0)
            loss = loss + ((photo + w_geo * geo) * vf).sum() / denom
            wp = w_prior * (0.1 + 0.9 * q[i])  # trust the start where DA3 is confident
            loss = loss + (wp * r[a] ** 2).mean() * 100
            rx, ry = (r[a][:, 1:] - r[a][:, :-1]).abs(), (r[a][1:] - r[a][:-1]).abs()
            loss = loss + w_tv * ((rx * torch.exp(-gx[i])).mean() + (ry * torch.exp(-gy[i])).mean()) * 100
        opt.zero_grad()
        (loss / len(src)).backward()
        opt.step()
    with torch.no_grad():
        out = []
        for i in range(N):
            r = residual([i])[0][None, None]
            out.append(F.interpolate(r, (H, W), mode="bilinear", align_corners=False)[0, 0].cpu().numpy())
    return depth * np.exp(np.stack(out))


def parse_arm(name):
    """'free-w_prior=0.2-w_tv=0.5+geo0.03_2' -> list of steps [(kind, params)]."""
    steps = []
    for part in name.split("+"):
        if part.startswith("conf"):
            steps.append(("conf", {"q": float(part[4:])}))
        elif part.startswith("geo"):
            tau, m = part[3:].split("_")
            steps.append(("geo", {"tau": float(tau), "m": int(m)}))
        elif part.startswith("free"):
            kv = [p for p in part.split("-")[1:] if p]
            steps.append(("free", {k: (int(v) if k == "visits" else float(v)) for k, v in (p.split("=") for p in kv)}))
        else:
            raise ValueError(part)
    return steps


def run_arm(name, base, images, device):
    depth = base["depth"].astype(np.float32).copy()
    K, ext, conf = base["intrinsics"], base["extrinsics"], base["conf"]
    nbrs = neighbours(ext, 6)
    for kind, p in parse_arm(name):
        if kind == "conf":
            for i in range(len(depth)):
                depth[i][conf[i] < np.quantile(conf, p["q"])] = 0.0
        elif kind == "geo":
            depth[~geo_filter(depth, K, ext, p["tau"], p["m"], nbrs, device)] = 0.0
        else:
            depth = free_depth(images, depth, conf, K, ext, nbrs, device, **p).astype(np.float32)
    return {**base, "depth": depth}


def main():
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    base_dir, dst = sys.argv[1], sys.argv[2]
    opt = {"arms": "", "datasets": "hiroom,7scenes,scannetpp,eth3d,dtu", "scenes": "", "max_scenes": "0"}
    for a in sys.argv[3:]:
        k, _, v = a.partition("=")
        opt[k] = v
    sys.stdout.reconfigure(line_buffering=True)
    os.chdir(REPO_ROOT)
    device = torch.device("cuda")
    for dataset in opt["datasets"].split(","):
        root = os.path.join(base_dir, "model_results", dataset)
        scenes = sorted(os.path.dirname(p) for p, _, _ in os.walk(root) if os.path.basename(p) == "unposed")
        if int(opt["max_scenes"]):
            scenes = scenes[: int(opt["max_scenes"])]
        for scene_dir in scenes:
            scene = os.path.relpath(scene_dir, root)
            if opt["scenes"] and scene not in opt["scenes"].split(","):
                continue
            exports = os.path.join(scene_dir, "unposed", "exports")
            base = dict(np.load(os.path.join(exports, "mini_npz", "results.npz")))
            gt = dict(np.load(os.path.join(exports, "gt_meta.npz"), allow_pickle=True))
            N, H, W = base["depth"].shape
            images = pba.load_images(gt["image_files"], H, W).to(device)
            for arm in opt["arms"].split(","):
                out_exports = os.path.join(dst, arm, "model_results", dataset, scene, "unposed", "exports")
                if os.path.exists(os.path.join(out_exports, "mini_npz", "results.npz")):
                    continue
                try:
                    out = run_arm(arm, base, images, device)
                except torch.cuda.OutOfMemoryError as e:
                    print(f"[arms] {dataset} {scene} {arm} FAILED: {e!r}"[:200])
                    torch.cuda.empty_cache()
                    continue
                os.makedirs(os.path.join(out_exports, "mini_npz"), exist_ok=True)
                np.savez(os.path.join(out_exports, "mini_npz", "results.npz"), **out)
                shutil.copy(os.path.join(exports, "gt_meta.npz"), os.path.join(out_exports, "gt_meta.npz"))
                z = (out["depth"] == 0).mean()
                print(f"[arms] {dataset} {scene} {arm}: zeroed {100 * z:.1f} %, median |dlog depth| {np.median(np.abs(np.log(np.maximum(out['depth'], 1e-6) / np.maximum(base['depth'], 1e-6)))[out['depth'] > 0]):.4f}")
            del images
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
