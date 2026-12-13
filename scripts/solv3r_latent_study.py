"""Experiments on the state of Solv3R (jgkwak/solv3r): can optimisation and solver calls be interleaved?

Usage (from anywhere; paths are resolved relative to the repo root):
    .venv/bin/python scripts/solv3r_latent_study.py diag       <src work dir> <out.jsonl> [key=value ...]
    .venv/bin/python scripts/solv3r_latent_study.py interleave <src work dir> <out.jsonl> [key=value ...]
    .venv/bin/python scripts/solv3r_latent_study.py alt        <src work dir> <out.jsonl> [key=value ...]
    <src work dir>: any Solv3R run of run_bench.py (it only provides the scene list and gt_meta.npz), e.g. workspace/evaluation/solv3r_C8

diag: run_tto_latent.py optimised a residual of the state against a photometric loss and the poses got worse, but its loss was
logged on random batches, so it never showed whether the optimisation worked. Here the loss is measured on a fixed batch (and the
pose AUC against GT) every `eval_every` steps, for the grey and the feature-metric (VGG) loss and several learning rates
(`losses=grey,vgg`, `lrs=1e-4,3e-4,1e-3`). `fixed=true` also optimises on that fixed batch (is the optimiser at fault, or the batches).

alt: interleave solver calls with latent feature-metric optimisation steps (the optimiser of diag): `c1` calls, then `rounds` times
(`lat_steps` Adam steps on the state, `c2` calls). Reference: the same total calls, then all `rounds x lat_steps` steps at the end
(blur levels 4, 2, 1 px over the steps in both). Stages: s0, lat_r<k> (after the steps), cont_r<k> (after the calls), final, ref, ref_lat.

interleave: Solv3R was trained to continue from a perturbed or reset state, so a TTO result needs no latent gradient path: write it
back into the state and keep solving. One round = `c1` calls, output-space TTO (run_tto_pba.py photometric, or feature-metric with
tto=fmh), fit the state so the decoded depth and cameras match the TTO output (supervised, per frame), then `c2` more calls.
After `rounds` rounds a final TTO. The reference is the same number of calls without interleaving, then the same TTO. Stages scored
(pose AUC@3/AUC@30 from the camera head, against GT): ref, ref_tto, s0 (after c1), tto_r<k> (the TTO output), fit_r<k> (decode after
the fit), cont_r<k> (after the next calls), final_tto.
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
from depth_anything_3.bench.utils import compute_pose
from depth_anything_3.utils.geometry import as_homogeneous
from run_tto_latent import SIGMAS, camera_poses, depth_maps, photo_loss
from solv3r import Solv3R, load_images
from solv3r.model import autocast
from solv3r.network.cameras import pose_enc_to_extri_intri

DEFAULTS = {
    "subset": "dev", "datasets": "hiroom", "max_scenes": 0, "first_scene": 0, "scenes": "", "seed": 0,
    # diag
    "calls": 8, "losses": "grey,vgg", "lrs": "1e-4,3e-4,1e-3", "iters": 25, "sources": 6, "nbrs": 3, "stride": 4, "huber": 0.1,
    "eval_every": 15, "fixed": False, "target": "both", "reg_depth": 0.0, "tokens": "all", "probe_tto": False, "geo": 0.0,
    # interleave
    "c1": 4, "c2": 4, "rounds": 1, "tto": "pho", "tto_iters": 25, "fit_steps": 40, "fit_lr": 1e-3, "fit_frames": 4, "fit_stride": 8,
    "lat_steps": 10, "lat_lr": 3e-4, "refresh": True, "w_depth": 1.0, "w_rot": 10.0, "w_trans": 1.0, "w_focal": 1.0, "final_tto": True,
}


def parse(args):
    cfg = dict(DEFAULTS)
    for a in args:
        key, _, value = a.partition("=")
        if key not in DEFAULTS:
            sys.exit(f"unknown override {key!r}, expected one of {list(DEFAULTS)}")
        d = DEFAULTS[key]
        cfg[key] = value.lower() == "true" if isinstance(d, bool) else type(d)(value)
    return cfg


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def decode_np(model, z, ctx):
    """Depth, confidence and the cameras of the camera head (world-to-camera 3x4, K) of a state, as numpy."""
    H, W = ctx.H, ctx.W
    with torch.no_grad(), autocast():
        out = model.net.decode(z, H, W, ctx.pos)
        c2w, K = pose_enc_to_extri_intri(out["pose_enc"][None].float(), (H, W))
    c2w = as_homogeneous(c2w[0].cpu().numpy())
    return {"depth": out["depth"][..., 0].float().cpu().numpy().astype(np.float32), "conf": out["depth_conf"].float().cpu().numpy(),
            "extrinsics": np.linalg.inv(c2w)[:, :3].astype(np.float32), "intrinsics": K[0].cpu().numpy().astype(np.float32)}


def score(pred_or_ext, gt_ext):
    ext = pred_or_ext["extrinsics"] if isinstance(pred_or_ext, dict) else pred_or_ext
    m = compute_pose(torch.from_numpy(as_homogeneous(ext)), gt_ext)
    return {"auc03": float(m["auc03"]), "auc30": float(m["auc30"])}


def neighbours(pred, k):
    c2w = np.linalg.inv(as_homogeneous(pred["extrinsics"]))
    centres = torch.from_numpy(c2w[:, :3, 3])
    dist = torch.cdist(centres, centres) + torch.eye(len(centres)) * 1e9
    return dist.topk(min(k, len(centres) - 1), largest=False).indices.numpy()


def geo_loss(depth0, ext, K, used, src, nbr_of, stride, c=0.05):
    """Multi-view depth consistency of the frozen depth under the cameras ext / K (rows = the views in `used`): a source pixel, reprojected into a
    neighbour, must have the depth that neighbour's own depth map has there (Huber on the log ratio; points behind the neighbour's surface are skipped,
    as in run_tto_pba.py's geometric term)."""
    pos_of = {v: p for p, v in enumerate(used)}
    H, W = depth0.shape[-2:]
    ys, xs = torch.meshgrid(torch.arange(stride // 2, H, stride, device=depth0.device), torch.arange(stride // 2, W, stride, device=depth0.device), indexing="ij")
    pix = torch.stack([xs + 0.5, ys + 0.5, torch.ones_like(xs, dtype=torch.float)], 0).float().flatten(1)
    total, count = 0.0, 0.0
    for s in src:
        i = pos_of[int(s)]
        cam = torch.linalg.solve(K[i], pix) * depth0[int(s)][ys, xs].flatten()
        world = ext[i, :, :3] @ cam + ext[i, :, 3:]
        for j in nbr_of[s]:
            jj = pos_of[int(j)]
            uvw = K[jj] @ (ext[jj, :, :3].T @ (world - ext[jj, :, 3:]))
            z = uvw[2]
            uv = uvw[:2] / z.clamp_min(1e-3)
            grid = torch.stack([uv[0] / W * 2 - 1, uv[1] / H * 2 - 1], -1)[None, None]
            dj = F.grid_sample(depth0[int(j)][None, None], grid, mode="bilinear", padding_mode="zeros", align_corners=False)[0, 0, 0]
            res = torch.log(z.clamp_min(1e-6)) - torch.log(dj.clamp_min(1e-6))
            ok = ((z > 1e-3) & (grid[0, 0, :, 0].abs() < 1) & (grid[0, 0, :, 1].abs() < 1) & (dj > 1e-6) & (res < 0.05)).float()
            total = total + (pba.huber(res, c) * ok).sum()
            count = count + ok.sum()
    return total / count.clamp_min(1.0)


def loss_on(model, z, ctx, maps, src, nbr_of, stride, c, depth0=None, frozen=False, reg=0.0, geo=0.0):
    """Photometric / feature-metric loss of the sources. depth0 [S,H,W]: the initial depth; frozen: use it instead of the depth head
    (optimise the cameras only); reg > 0: add reg x mean |log depth - log depth0| (keeps the depth near the start)."""
    used = sorted(set(int(s) for s in src) | set(int(j) for s in src for j in nbr_of[s]))
    pos_of = {v: p for p, v in enumerate(used)}
    used_t = torch.tensor(used, device=z.device)
    src_t = torch.tensor([int(s) for s in src], device=z.device)
    ext, K = camera_poses(model, z, ctx, used_t)
    depth = depth0[src_t] if frozen else depth_maps(model, z, ctx, src_t)
    nbr_pos = [[(pos_of[int(j)], maps[int(j)]) for j in nbr_of[s]] for s in src]
    loss = photo_loss(maps[used_t], depth, ext, K, [pos_of[int(s)] for s in src], nbr_pos, stride, c)
    if geo > 0 and frozen:  # depth consistency under the cameras (the frozen depth maps are fixed, so it constrains the cameras only)
        loss = loss + geo * geo_loss(depth0, ext, K, used, src, nbr_of, stride)
    if reg > 0 and not frozen:
        d, d0 = depth[:, ::8, ::8], depth0[src_t][:, ::8, ::8]
        loss = loss + reg * (torch.log(d.clamp_min(1e-6)) - torch.log(d0.clamp_min(1e-6))).abs().mean()
    return loss


def loss_explicit(maps, depth, c2w, K, src, nbr_of, stride, c, device):
    """The loss of loss_on for explicit cameras (c2w [S,3,4], K [S,3,3]) and depth [S,H,W] (numpy), e.g. the output of a TTO."""
    ext, Kt = torch.from_numpy(c2w).float().to(device), torch.from_numpy(K).float().to(device)
    d = torch.from_numpy(depth).float().to(device)[torch.as_tensor(np.asarray(src, dtype=np.int64), device=device)]
    nbr_pos = [[(int(j), maps[int(j)]) for j in nbr_of[s]] for s in src]
    with torch.no_grad():
        return float(photo_loss(maps, d, ext, Kt, [int(s) for s in src], nbr_pos, stride, c))


def with_delta(z, delta, scale, ps):
    """The state plus scale x delta: on every token (ps is None) or only on the first `ps` tokens of each view (camera and register tokens)."""
    if ps is None:
        return z + scale * delta
    return torch.cat([z[:, :ps] + scale * delta, z[:, ps:]], 1)


# ---------------------------------------------------------------- diag


def run_diag(files, gt_ext, cfg, model, device):
    images = load_images([str(f) for f in files])
    S, _, H, W = images.shape
    ctx = model.encode(images)
    z0 = model.solve(ctx, calls=cfg["calls"]).float()
    scale = z0.pow(2).mean().sqrt()
    base = decode_np(model, z0, ctx)
    nbr_of = neighbours(base, cfg["nbrs"])
    rng = np.random.default_rng(cfg["seed"])
    eval_src = np.arange(S) if S <= 12 else np.linspace(0, S - 1, 12).astype(int)
    depth0 = torch.from_numpy(base["depth"]).to(device)
    frozen, reg = cfg["target"] == "cams", cfg["reg_depth"]
    ps = model.net.patch_start_idx if cfg["tokens"] == "special" else None
    tto_out = None
    if cfg["probe_tto"]:  # the output-space TTO of the start state, to evaluate its solution with the loss of the latent optimiser
        tto_out, _, _ = pba.refine_scene(files, base, pba.parse_overrides(["iters=25"]), device)
        torch.cuda.empty_cache()
    fix_src = np.linspace(0, S - 1, min(6, S)).astype(int)  # 6 frames: 12 with gradients do not fit in 10 GB
    rows = []
    for loss_name in cfg["losses"].split(","):
        grey = images.to(device).mean(1, keepdim=True)
        maps0 = grey if loss_name == "grey" else pba.vgg_features(images.to(device), 8)
        levels = [pba.gaussian_blur(maps0, s) for s in SIGMAS]
        probe = {}
        if tto_out is not None:
            c2w = lambda p: np.linalg.inv(as_homogeneous(p["extrinsics"]))[:, :3]
            probe = {"init_loss_explicit": loss_explicit(levels[-1], base["depth"], c2w(base), base["intrinsics"], eval_src, nbr_of, cfg["stride"], cfg["huber"], device),
                     "tto_loss_explicit": loss_explicit(levels[-1], tto_out["depth"], c2w(tto_out), tto_out["intrinsics"], eval_src, nbr_of, cfg["stride"], cfg["huber"], device),
                     "tto_auc03": score(tto_out, gt_ext)["auc03"]}
        for lr in [float(x) for x in cfg["lrs"].split(",")]:
            delta = torch.zeros_like(z0 if ps is None else z0[:, :ps], requires_grad=True)
            opt = torch.optim.Adam([delta], lr=lr)
            trace = []

            def record(step):
                with torch.no_grad():
                    zz = with_delta(z0, delta, scale, ps)
                    l = float(loss_on(model, zz, ctx, levels[-1], eval_src, nbr_of, cfg["stride"], cfg["huber"], depth0, frozen))  # no regulariser: comparable
                    dec = decode_np(model, zz, ctx)
                    dev = float(np.abs(np.log(np.clip(dec["depth"], 1e-6, None)) - np.log(np.clip(base["depth"], 1e-6, None))).mean())
                    trace.append({"step": step, "loss_eval": l, "depth_dev": dev, **score(dec, gt_ext)})

            record(0)
            step = 0
            t0 = time.perf_counter()
            for level, maps in enumerate(levels):
                for _ in range(cfg["iters"]):
                    src = fix_src if cfg["fixed"] else np.sort(rng.choice(S, min(cfg["sources"], S), replace=False))
                    loss = loss_on(model, with_delta(z0, delta, scale, ps), ctx, maps, src, nbr_of, cfg["stride"], cfg["huber"], depth0, frozen, reg, cfg["geo"])
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                    step += 1
                    if step % cfg["eval_every"] == 0:
                        record(step)
            sync(device)
            rows.append({**probe, "loss": loss_name, "lr": lr, "fixed": cfg["fixed"], "target": cfg["target"], "tokens": cfg["tokens"], "geo": cfg["geo"], "reg_depth": reg, "calls": cfg["calls"], "opt_s": time.perf_counter() - t0, "trace": trace})
    return rows


# ---------------------------------------------------------------- interleave


def fit_state(model, z, ctx, target, cfg, device):
    """Adam on a residual of the state so that the decoded depth and cameras of a random subset of frames per step match `target`
    (depth [S,H,W], extrinsics world-to-camera [S,3,4], intrinsics [S,3,3]). The heads work per frame, so the fit decomposes per frame."""
    S, H, W = target["depth"].shape
    zf = z.float()
    scale = zf.pow(2).mean().sqrt()
    delta = torch.zeros_like(zf, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=cfg["fit_lr"])
    depth_t = torch.from_numpy(target["depth"]).to(device).clamp_min(1e-6)
    w2c = torch.from_numpy(as_homogeneous(target["extrinsics"])).float().to(device)
    c2w_t = torch.linalg.inv(w2c)[:, :3]  # [S, 3, 4]: R, camera centre
    K_t = torch.from_numpy(target["intrinsics"]).float().to(device)
    med = depth_t.median()
    st = cfg["fit_stride"]
    ys, xs = torch.meshgrid(torch.arange(st // 2, H, st, device=device), torch.arange(st // 2, W, st, device=device), indexing="ij")
    rng = np.random.default_rng(cfg["seed"])
    first = last = None
    for step in range(cfg["fit_steps"]):
        idx = torch.tensor(np.sort(rng.choice(S, min(cfg["fit_frames"], S), replace=False)), device=device)
        zz = zf + scale * delta
        c2w_p, K_p = camera_poses(model, zz, ctx, idx)
        d_p = depth_maps(model, zz, ctx, idx)
        l_d = (torch.log(d_p[:, ys, xs].clamp_min(1e-6)) - torch.log(depth_t[idx][:, ys, xs])).abs().mean()
        l_r = (c2w_p[:, :, :3] - c2w_t[idx][:, :, :3]).pow(2).sum((1, 2)).mean()
        l_t = ((c2w_p[:, :, 3] - c2w_t[idx][:, :, 3]).norm(dim=-1) / med).mean()
        l_f = (torch.log(K_p[:, 0, 0] / K_t[idx][:, 0, 0]).abs() + torch.log(K_p[:, 1, 1] / K_t[idx][:, 1, 1]).abs()).mean()
        loss = cfg["w_depth"] * l_d + cfg["w_rot"] * l_r + cfg["w_trans"] * l_t + cfg["w_focal"] * l_f
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        comps = {"depth": float(l_d), "rot": float(l_r), "trans": float(l_t), "focal": float(l_f), "loss": float(loss)}
        first = first or comps
        last = comps
    return zf + scale * delta.detach(), {"fit_first": first, "fit_last": last}  # fp32: a bf16 state would round the small fit away


def run_interleave(files, gt_ext, cfg, model, device):
    images = load_images([str(f) for f in files])
    ctx = model.encode(images)
    pba_cfg = pba.parse_overrides([f"iters={cfg['tto_iters']}"] + (["features=vgg"] if cfg["tto"] == "fmh" else []))
    res, times = {}, {}

    def tto(pred):
        t = time.perf_counter()
        out, info, _ = pba.refine_scene(files, pred, pba_cfg, device)
        sync(device)
        torch.cuda.empty_cache()  # the TTO's pyramids stay in the allocator otherwise
        times["tto_s"] = times.get("tto_s", 0.0) + time.perf_counter() - t
        return out

    total = cfg["c1"] + cfg["rounds"] * cfg["c2"]
    ref = decode_np(model, model.solve(ctx, calls=total), ctx)  # the reference: the same calls without interleaving
    res["ref"] = score(ref, gt_ext)
    res["ref_tto"] = score(tto(ref), gt_ext)
    times["ref_tto_s"], times["tto_s"] = times["tto_s"], 0.0

    z = model.solve(ctx, calls=cfg["c1"]).float()
    pred = decode_np(model, z, ctx)
    res["s0"] = score(pred, gt_ext)
    fit_info = {}
    for r in range(cfg["rounds"]):
        out = tto(pred)
        res[f"tto_r{r}"] = score(out, gt_ext)
        t = time.perf_counter()
        z, fit_info[f"r{r}"] = fit_state(model, z, ctx, out, cfg, device)
        sync(device)
        torch.cuda.empty_cache()
        times["fit_s"] = times.get("fit_s", 0.0) + time.perf_counter() - t
        fitted = decode_np(model, z, ctx)
        res[f"fit_r{r}"] = score(fitted, gt_ext)
        fit_info[f"r{r}"]["fit_depth_err"] = float(np.abs(np.log(np.clip(fitted["depth"], 1e-6, None)) - np.log(np.clip(out["depth"], 1e-6, None))).mean())
        z = model.solve(ctx, calls=cfg["c2"], z=z)
        pred = decode_np(model, z, ctx)
        res[f"cont_r{r}"] = score(pred, gt_ext)
    if cfg["final_tto"]:
        res["final_tto"] = score(tto(pred), gt_ext)
    return [{"stages": res, "times": times, "fit": fit_info}]


# ---------------------------------------------------------------- alt: calls interleaved with latent steps


def latent_opt(model, z, ctx, maps, nbr_of, depth0, steps, lr, cfg, rng, device):
    """`steps` Adam steps on a residual of the state z against the loss on `maps` (random source batches); returns the new fp32 state."""
    zf = z.float()
    scale = zf.pow(2).mean().sqrt()
    ps = model.net.patch_start_idx if cfg["tokens"] == "special" else None
    delta = torch.zeros_like(zf if ps is None else zf[:, :ps], requires_grad=True)
    opt = torch.optim.Adam([delta], lr=lr)
    S = zf.shape[0]
    for _ in range(steps):
        src = np.sort(rng.choice(S, min(cfg["sources"], S), replace=False))
        loss = loss_on(model, with_delta(zf, delta, scale, ps), ctx, maps, src, nbr_of, cfg["stride"], cfg["huber"], depth0, cfg["target"] == "cams", cfg["reg_depth"], cfg["geo"])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return with_delta(zf, delta.detach(), scale, ps)


def run_alt(files, gt_ext, cfg, model, device):
    images = load_images([str(f) for f in files])
    ctx = model.encode(images)
    maps0 = pba.vgg_features(images.to(device), 8)
    levels = [pba.gaussian_blur(maps0, s) for s in SIGMAS]
    R, c1, c2, n = cfg["rounds"], cfg["c1"], cfg["c2"], cfg["lat_steps"]
    rng = np.random.default_rng(cfg["seed"])
    z = model.solve(ctx, calls=c1).float()
    pred = decode_np(model, z, ctx)
    nbr_of = neighbours(pred, cfg["nbrs"])
    depth0 = torch.from_numpy(pred["depth"]).to(device)
    res, times = {"s0": score(pred, gt_ext)}, {}
    t0 = time.perf_counter()
    for r in range(R):
        if cfg["refresh"] and r > 0:  # neighbours and the frozen depth from the current state, not from the first (poor) decode
            pred = decode_np(model, z, ctx)
            nbr_of, depth0 = neighbours(pred, cfg["nbrs"]), torch.from_numpy(pred["depth"]).to(device)
        z = latent_opt(model, z, ctx, levels[min(2, 3 * r // R)], nbr_of, depth0, n, cfg["lat_lr"], cfg, rng, device)
        res[f"lat_r{r}"] = score(decode_np(model, z, ctx), gt_ext)
        if c2 > 0:
            z = model.solve(ctx, calls=c2, z=z).float()
            res[f"cont_r{r}"] = score(decode_np(model, z, ctx), gt_ext)
    sync(device)
    times["alt_s"] = time.perf_counter() - t0
    res["final"] = res[f"cont_r{R - 1}"] if c2 > 0 else res[f"lat_r{R - 1}"]
    # reference: the same calls first, then the same steps in one go
    zr = model.solve(ctx, calls=c1 + R * c2).float()
    res["ref"] = score(decode_np(model, zr, ctx), gt_ext)
    t0 = time.perf_counter()
    rng = np.random.default_rng(cfg["seed"])
    for k in range(3):
        if cfg["refresh"]:
            pr = decode_np(model, zr, ctx)
            nbr_of, depth0 = neighbours(pr, cfg["nbrs"]), torch.from_numpy(pr["depth"]).to(device)
        zr = latent_opt(model, zr, ctx, levels[k], nbr_of, depth0, R * n // 3, cfg["lat_lr"], cfg, rng, device)
    sync(device)
    times["ref_lat_s"] = time.perf_counter() - t0
    res["ref_lat"] = score(decode_np(model, zr, ctx), gt_ext)
    return [{"stages": res, "times": times, "fit": {}}]


def main():
    if len(sys.argv) < 4 or sys.argv[1] not in ("diag", "interleave", "alt"):
        sys.exit(__doc__)
    mode, src, out_path, cfg = sys.argv[1], sys.argv[2], sys.argv[3], parse(sys.argv[4:])
    sys.stdout.reconfigure(line_buffering=True)
    os.chdir(REPO_ROOT)
    torch.manual_seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Solv3R.from_pretrained(device=device)
    results_dir = os.path.join(src, "model_results")
    datasets = [d for d in cfg["datasets"].split(",") if d]
    done = set()
    if os.path.exists(out_path):
        done = {(json.loads(l)["dataset"], json.loads(l)["scene"]) for l in open(out_path)}
    for dataset in datasets:
        first, count = cfg["first_scene"], cfg["max_scenes"]
        if cfg["subset"]:
            first, count = (0, pba.DEV[dataset]) if cfg["subset"] == "dev" else (pba.DEV[dataset], 0)
        data_dir = os.path.join(results_dir, dataset)
        scenes = sorted(os.path.dirname(p) for p, _, _ in os.walk(data_dir) if os.path.basename(p) == "unposed")
        for i, scene_dir in enumerate(scenes[first : first + count if count else None], first):
            scene = os.path.relpath(scene_dir, data_dir)
            if (cfg["scenes"] and scene not in cfg["scenes"].split(",")) or (dataset, scene) in done:
                continue
            gt = dict(np.load(os.path.join(scene_dir, "unposed", "exports", "gt_meta.npz"), allow_pickle=True))
            gt_ext = torch.from_numpy(as_homogeneous(gt["extrinsics"]))
            t0 = time.perf_counter()
            try:
                rows = {"diag": run_diag, "interleave": run_interleave, "alt": run_alt}[mode](gt["image_files"], gt_ext, cfg, model, device)
            except torch.cuda.OutOfMemoryError as e:
                print(f"[{mode}] {dataset} {scene} FAILED: {e!r}"[:300])
                torch.cuda.empty_cache()
                continue
            with open(out_path, "a") as f:
                for row in rows:
                    f.write(json.dumps({"dataset": dataset, "scene": scene, "mode": mode, "cfg": cfg, **row}) + "\n")
            if mode in ("interleave", "alt"):
                st = rows[0]["stages"]
                print(f"[{mode}] {dataset} {scene} ({time.perf_counter() - t0:.0f}s): " + " ".join(f"{k} {100 * v['auc03']:.1f}" for k, v in st.items()))
            else:
                for r in rows:
                    print(f"[diag] {dataset} {scene} {r['loss']} lr {r['lr']:g}: " + " ".join(f"{t['step']}:{t['loss_eval']:.4f}/{100 * t['auc03']:.1f}/{t['depth_dev']:.3f}" for t in r["trace"]))


if __name__ == "__main__":
    main()
