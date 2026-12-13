"""Why does optimising the Solv3R state stall at AUC@3 ~53 while the output-space TTO reaches ~74 (same feature-metric loss value)?

Usage: .venv/bin/python scripts/solv3r_latent_why.py <src work dir> <out.jsonl> [key=value ...]   (src: e.g. workspace/evaluation/solv3r_C8)

Per scene, from the state after `calls` calls, the same loss (feature-metric, 12 frames, finest blur) is minimised with
  latent: Adam on a residual of the state (the diag setting),
  explicit ladder: the cameras / depth as explicit parameters, with a growing set of free quantities:
      pose        6-DoF per view; depth and per-view intrinsics of the heads frozen
      pose_k      + one shared focal factor, intrinsics replaced by their median
      pose_k_s    + a log depth scale per view
      pose_k_s_g  + a coarse log depth grid per view (what the TTO has)
and every stage is scored with pose errors (AUC, relative rotation / translation-direction errors), focal consistency, and
the loss; the loss is also evaluated at the ground-truth cameras (Sim3-aligned to the start) with the start depth.
"""

import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "third_party", "solv3r"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import run_tto_pba as pba
from depth_anything_3.utils.geometry import as_homogeneous
from run_tto_latent import SIGMAS, camera_poses, depth_maps, photo_loss, photo_loss_occ
from solv3r import Solv3R, load_images
from solv3r.model import autocast
from solv3r_latent_study import decode_np, loss_explicit, loss_on, neighbours, score, with_delta

DEFAULTS = {"datasets": "hiroom", "calls": 8, "iters": 40, "lat_iters": 25, "lat_lr": 3e-4, "sources": 6, "nbrs": 3, "stride": 4, "huber": 0.1, "seed": 0,
            "variants": "pose,pose_k,pose_k_s,pose_k_s_g", "latent": True, "combos": "", "latent_modes": "", "occ": 0.0, "feat": "vgg", "sigmas": "4,2,1", "opt": "adam", "lbfgs_hist": 20, "tto": True, "grid": 6, "scenes": ""}


def c2w_of(pred):
    return np.linalg.inv(as_homogeneous(pred["extrinsics"]))[:, :3]


def umeyama(src, dst):
    """Sim3 (s, R, t) with dst ~ s R src + t."""
    ms, md = src.mean(0), dst.mean(0)
    cov = (dst - md).T @ (src - ms) / len(src)
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    S[2, 2] = np.sign(np.linalg.det(U) * np.linalg.det(Vt))
    R = U @ S @ Vt
    s = np.trace(np.diag(D) @ S) / src.var(0).sum()
    return s, R, md - s * R @ ms


def pose_errors(ext, gt_ext):
    """Median relative rotation error and translation-direction error (deg) over all pairs, and the share of pairs below 3 deg."""
    E, G = as_homogeneous(ext), np.asarray(gt_ext)
    S = len(E)
    rot, tr = [], []
    for i in range(S):
        for j in range(i + 1, S):
            Tp, Tg = E[j] @ np.linalg.inv(E[i]), G[j] @ np.linalg.inv(G[i])
            c = (np.trace(Tp[:3, :3].T @ Tg[:3, :3]) - 1) / 2
            rot.append(np.degrees(np.arccos(np.clip(c, -1, 1))))
            a, b = Tp[:3, 3], Tg[:3, 3]
            c = a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)
            tr.append(np.degrees(np.arccos(np.clip(abs(c), -1, 1))))
    rot, tr = np.array(rot), np.array(tr)
    return {"rot_med": float(np.median(rot)), "trans_med": float(np.median(tr)), "share3": float(np.mean(np.maximum(rot, tr) < 3))}


def stats(pred, gt, gt_ext, maps, eval_src, nbr_of, cfg, device, extra=None):
    out = {**score(pred, torch.from_numpy(as_homogeneous(gt_ext))), **pose_errors(pred["extrinsics"], gt_ext)}
    ratio = np.log(pred["intrinsics"][:, 0, 0] / gt["intrinsics"][:, 0, 0])
    out.update(focal_mean=float(ratio.mean()), focal_std=float(ratio.std()),
               loss=loss_explicit(maps, pred["depth"], c2w_of(pred), pred["intrinsics"], eval_src, nbr_of, cfg["stride"], cfg["huber"], device))
    return out


def rotvec(w):
    """Rotation matrices exp([w]x) of w [n, 3]."""
    z = torch.zeros_like(w[:, 0])
    K = torch.stack([z, -w[:, 2], w[:, 1], w[:, 2], z, -w[:, 0], -w[:, 1], w[:, 0], z], -1).reshape(-1, 3, 3)
    return torch.matrix_exp(K)


def neighbours_spread(pred, k):
    """k neighbours spread evenly over the ranking by camera distance (wider baselines than the nearest ones; run_tto_pba's nbr_mode=spread)."""
    c = c2w_of(pred)[:, :, 3]
    d = np.linalg.norm(c[:, None] - c[None], axis=-1) + np.eye(len(c)) * 1e9
    order = np.argsort(d, 1)[:, :-1]
    return np.stack([order[i][np.linspace(0, len(order[i]) - 1, k).astype(int)] for i in range(len(c))])


def latent_loss_occ(model, z, ctx, maps, src, nbr_of, cfg, depth0):
    used = sorted(set(int(s) for s in src) | set(int(j) for s in src for j in nbr_of[s]))
    pos = {v: p for p, v in enumerate(used)}
    ut = torch.tensor(used, device=z.device)
    st = torch.tensor([int(s) for s in src], device=z.device)
    ext, K = camera_poses(model, z, ctx, ut)
    depth = depth_maps(model, z, ctx, st)
    nbr_pos = [[(pos[int(j)], maps[int(j)]) for j in nbr_of[s]] for s in src]
    return photo_loss_occ(maps[ut], depth, ext, K, [pos[int(s)] for s in src], nbr_pos, cfg["stride"], cfg["huber"], depth0[ut], cfg["occ"])


def explicit_opt(base, levels, nbr_of, variant, cfg, rng, device, full=False):
    """Minimise the feature-metric loss over explicit cameras / depth parameters; returns the pred dict and the loss trace."""
    S, H, W = base["depth"].shape
    c2w0 = torch.from_numpy(c2w_of(base)).float().to(device)
    K0 = torch.from_numpy(base["intrinsics"]).float().to(device).clone()
    depth0 = torch.from_numpy(base["depth"]).float().to(device)
    unit = float(np.median(base["depth"]))
    shared = variant != "pose"
    tscale = unit if cfg["opt"] == "lbfgs" else 1.0  # L-BFGS: translation in units of the median depth
    if shared:  # one focal for all views (median of the heads), centred principal point
        f = float(K0[:, 0, 0].median())
        K0 = torch.tensor([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]], device=device).repeat(S, 1, 1)
    dw = torch.zeros(S, 3, device=device, requires_grad=True)
    dt = torch.zeros(S, 3, device=device, requires_grad=True)
    lf = torch.zeros(1, device=device, requires_grad=True)
    ls = torch.zeros(S, device=device, requires_grad=True)
    gr = torch.zeros(S, 1, cfg["grid"], cfg["grid"], device=device, requires_grad=True)
    groups = [{"params": [dw], "lr": 1e-3}, {"params": [dt], "lr": 1e-3 * unit}]
    if shared:
        groups.append({"params": [lf], "lr": 3e-3})
    if variant in ("pose_k_s", "pose_k_s_g"):
        groups.append({"params": [ls], "lr": 3e-3})
    if variant == "pose_k_s_g":
        groups.append({"params": [gr], "lr": 3e-3})
    opt = torch.optim.Adam(groups)

    def build():
        c2w = torch.cat([rotvec(dw) @ c2w0[:, :, :3], c2w0[:, :, 3:] + (dt * tscale)[:, :, None]], 2)
        K = K0.clone()
        K[:, 0, 0] = K0[:, 0, 0] * lf.exp()
        K[:, 1, 1] = K0[:, 1, 1] * lf.exp()
        logd = ls[:, None, None] + F.interpolate(gr, size=(H, W), mode="bilinear", align_corners=False)[:, 0]
        return c2w, K, depth0 * logd.exp()

    if cfg["opt"] == "lbfgs":  # full batch per level, L-BFGS (cfg["iters"] iterations of at most 1.25 function evaluations)
        lb = torch.optim.LBFGS([g["params"][0] for g in groups], lr=1.0, max_iter=cfg["iters"], history_size=cfg["lbfgs_hist"], line_search_fn="strong_wolfe")
        for maps in levels:
            src = np.arange(S)
            used = list(range(S))
            nbr_pos = [[(int(j), maps[int(j)]) for j in nbr_of[s]] for s in src]

            def closure():
                lb.zero_grad()
                c2w, K, depth = build()
                args = (maps, depth, c2w, K, list(range(S)), nbr_pos, cfg["stride"], cfg["huber"])
                loss = photo_loss_occ(*args, depth0, cfg["occ"]) if cfg["occ"] > 0 else photo_loss(*args)
                loss.backward()
                return loss
            lb.step(closure)
        with torch.no_grad():
            c2w, K, depth = build()
        w2c = np.linalg.inv(as_homogeneous(c2w.cpu().numpy()))[:, :3]
        return {"depth": depth.cpu().numpy(), "extrinsics": w2c.astype(np.float32), "intrinsics": K.cpu().numpy(), "conf": base["conf"]}
    for maps in levels:
        for _ in range(cfg["iters"]):
            src = np.arange(S) if full else np.sort(rng.choice(S, min(cfg["sources"], S), replace=False))
            used = sorted(set(int(s) for s in src) | set(int(j) for s in src for j in nbr_of[s]))
            pos = {v: p for p, v in enumerate(used)}
            ut = torch.tensor(used, device=device)
            c2w, K, depth = build()
            nbr_pos = [[(pos[int(j)], maps[int(j)]) for j in nbr_of[s]] for s in src]
            args = (maps[ut], depth[torch.tensor(src, device=device)], c2w[ut], K[ut], [pos[int(s)] for s in src], nbr_pos, cfg["stride"], cfg["huber"])
            loss = photo_loss_occ(*args, depth0[ut], cfg["occ"]) if cfg["occ"] > 0 else photo_loss(*args)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    with torch.no_grad():
        c2w, K, depth = build()
    c2w = c2w.cpu().numpy()
    w2c = np.linalg.inv(as_homogeneous(c2w))[:, :3]
    return {"depth": depth.cpu().numpy(), "extrinsics": w2c.astype(np.float32), "intrinsics": K.cpu().numpy(), "conf": base["conf"]}


def latent_opt(model, z0, ctx, base, levels, nbr_of, cfg, rng, device):
    S = z0.shape[0]
    scale = z0.pow(2).mean().sqrt()
    depth0 = torch.from_numpy(base["depth"]).to(device)
    delta = torch.zeros_like(z0, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=cfg["lat_lr"])
    for maps in levels:
        for _ in range(cfg["lat_iters"]):
            src = np.sort(rng.choice(S, min(cfg["sources"], S), replace=False))
            zz = with_delta(z0, delta, scale, None)
            loss = latent_loss_occ(model, zz, ctx, maps, src, nbr_of, cfg, depth0) if cfg["occ"] > 0 else loss_on(model, zz, ctx, maps, src, nbr_of, cfg["stride"], cfg["huber"], depth0)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return decode_np(model, with_delta(z0, delta, scale, None).detach(), ctx)


def run_scene(files, gt, cfg, model, device):
    images = load_images([str(f) for f in files])
    S = images.shape[0]
    ctx = model.encode(images)
    z0 = model.solve(ctx, calls=cfg["calls"]).float()
    base = decode_np(model, z0, ctx)
    gt_ext = gt["extrinsics"]
    nbr_of = neighbours(base, cfg["nbrs"])
    eval_src = np.arange(S) if S <= 12 else np.linspace(0, S - 1, 12).astype(int)
    maps0 = images.to(device).mean(1, keepdim=True) if cfg["feat"] == "grey" else pba.vgg_features(images.to(device), 8)
    sig = [float(x) for x in cfg["sigmas"].split(",")]
    levels = [pba.gaussian_blur(maps0, s) for s in sig]
    ev = lambda pred: stats(pred, gt, gt_ext, levels[-1], eval_src, nbr_of, cfg, device)
    rng = np.random.default_rng(cfg["seed"])
    stages = {"base": ev(base)}
    z16 = model.solve(ctx, calls=16).float()
    stages["calls16"] = ev(decode_np(model, z16, ctx))
    # precision of the camera head: the same state decoded without bf16 autocast
    with torch.autocast("cuda", enabled=False):
        with torch.no_grad():
            from solv3r.network.cameras import pose_enc_to_extri_intri
            out = model.net.decode(z0, ctx.H, ctx.W, ctx.pos)
            c2w, K = pose_enc_to_extri_intri(out["pose_enc"][None].float(), (ctx.H, ctx.W))
    fp32 = {"depth": base["depth"], "extrinsics": np.linalg.inv(as_homogeneous(c2w[0].cpu().numpy()))[:, :3].astype(np.float32), "intrinsics": K[0].cpu().numpy()}
    stages["base_fp32"] = ev(fp32)
    # loss at the ground truth cameras (Sim3-aligned to the start), with the start depth and the GT intrinsics
    c_pred = c2w_of(base)[:, :, 3]
    c_gt = np.linalg.inv(gt_ext)[:, :3, 3]
    s, R, t = umeyama(c_gt, c_pred)
    c2w_gt = np.linalg.inv(gt_ext)[:, :3]
    c2w_al = np.concatenate([np.einsum("ij,njk->nik", R, c2w_gt[:, :, :3]), s * np.einsum("ij,nj->ni", R, c2w_gt[:, :, 3])[:, :, None] + t[None, :, None]], 2)
    gt_pred = {"depth": base["depth"], "extrinsics": np.linalg.inv(as_homogeneous(c2w_al))[:, :3].astype(np.float32), "intrinsics": gt["intrinsics"].astype(np.float32), "conf": base["conf"]}
    stages["gt_cams_start_depth"] = ev(gt_pred)
    gt_pred_k = {**gt_pred, "intrinsics": base["intrinsics"]}
    stages["gt_cams_head_K"] = ev(gt_pred_k)
    times = {}
    if cfg["tto"]:
        tto_out, _, _ = pba.refine_scene(files, base, pba.parse_overrides(["iters=25"]), device)
        torch.cuda.empty_cache()
        stages["tto"] = ev(tto_out)
    for v in [v for v in cfg["variants"].split(",") if v]:
        t0 = time.perf_counter()
        stages["exp_" + v] = ev(explicit_opt(base, levels, nbr_of, v, cfg, np.random.default_rng(cfg["seed"]), device))
        times["exp_" + v] = time.perf_counter() - t0
    for combo in [c for c in cfg["combos"].split(",") if c]:  # nbr_mode:full of the best explicit variant
        mode, full = combo.split(":")
        nb = neighbours_spread(base, cfg["nbrs"]) if mode == "spread" else nbr_of
        t0 = time.perf_counter()
        stages[f"exp_pose_k_s_g_{mode}_{full}"] = ev(explicit_opt(base, levels, nb, "pose_k_s_g", cfg, np.random.default_rng(cfg["seed"]), device, full == "1"))
        times[f"exp_{combo}"] = time.perf_counter() - t0
    for mode in [m for m in cfg["latent_modes"].split(",") if m]:
        torch.cuda.empty_cache()
        nb = neighbours_spread(base, cfg["nbrs"]) if mode == "spread" else nbr_of
        t0 = time.perf_counter()
        stages[f"latent_{mode}"] = ev(latent_opt(model, z0, ctx, base, levels, nb, cfg, np.random.default_rng(cfg["seed"]), device))
        times[f"latent_{mode}"] = time.perf_counter() - t0
    if cfg["latent"]:
        torch.cuda.empty_cache()
        t0 = time.perf_counter()
        stages["latent"] = ev(latent_opt(model, z0, ctx, base, levels, nbr_of, cfg, np.random.default_rng(cfg["seed"]), device))
        times["latent"] = time.perf_counter() - t0
    return stages, times


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    src, out_path = sys.argv[1], sys.argv[2]
    cfg = dict(DEFAULTS)
    for a in sys.argv[3:]:
        k, _, v = a.partition("=")
        d = DEFAULTS[k]
        cfg[k] = v.lower() == "true" if isinstance(d, bool) else type(d)(v)
    sys.stdout.reconfigure(line_buffering=True)
    os.chdir(REPO_ROOT)
    torch.manual_seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Solv3R.from_pretrained(device=device)
    done = set()
    if os.path.exists(out_path):
        done = {(json.loads(l)["dataset"], json.loads(l)["scene"]) for l in open(out_path)}
    for dataset in cfg["datasets"].split(","):
        data_dir = os.path.join(src, "model_results", dataset)
        scenes = sorted(os.path.dirname(p) for p, _, _ in os.walk(data_dir) if os.path.basename(p) == "unposed")[: pba.DEV[dataset]]
        for scene_dir in scenes:
            scene = os.path.relpath(scene_dir, data_dir)
            if (cfg["scenes"] and scene not in cfg["scenes"].split(",")) or (dataset, scene) in done:
                continue
            gt = dict(np.load(os.path.join(scene_dir, "unposed", "exports", "gt_meta.npz"), allow_pickle=True))
            try:
                stages, times = run_scene(gt["image_files"], gt, cfg, model, device)
            except torch.cuda.OutOfMemoryError as e:
                print(f"[why] {dataset} {scene} FAILED: {e!r}"[:300])
                torch.cuda.empty_cache()
                continue
            with open(out_path, "a") as f:
                f.write(json.dumps({"dataset": dataset, "scene": scene, "cfg": cfg, "stages": stages, "times": times}) + "\n")
            print(f"[why] {dataset} {scene}: " + " ".join(f"{k} {100 * v['auc03']:.1f}/{v['loss']:.4f}" for k, v in stages.items()))


if __name__ == "__main__":
    main()
