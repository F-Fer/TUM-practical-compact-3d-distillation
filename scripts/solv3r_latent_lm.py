"""Hessian-free Gauss-Newton / Levenberg-Marquardt in the Solv3R latent state (does the optimiser, not the loss, explain the latent plateau?).

Usage: .venv/bin/python scripts/solv3r_latent_lm.py <src work dir> <out.jsonl> [key=value ...]   (src: e.g. workspace/evaluation/solv3r_C8)

Per scene, from the state after `calls` calls, the feature-metric residuals (IRLS-weighted Huber, fixed batch of sources and neighbours) are
minimised over z + delta with LM: (J^T J + lam I) p = -J^T r by CG. J v is a forward difference of the residuals through the heads (fp32,
`fp32=true`; bf16 would drown the difference), J^T u an autograd vjp on one retained graph. Every outer iteration is scored (pose AUC, loss),
together with the ratio of the actual to the predicted decrease (how well the linearisation holds). Compare with `solv3r_latent_why.py` (Adam).
"""

import contextlib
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
from run_tto_latent import SIGMAS
from solv3r import Solv3R, load_images
from solv3r.model import autocast
from solv3r.network.cameras import pose_enc_to_extri_intri
from solv3r_latent_study import decode_np, neighbours
from solv3r_latent_why import stats

DEFAULTS = {"datasets": "hiroom", "calls": 8, "outer": 4, "cg": 12, "sources": 6, "nbrs": 3, "stride": 4, "huber": 0.1, "feat": "vgg", "sigmas": "4,2,1",
            "lam": 0.1, "eps": 1e-3, "fp32": True, "camonly": False, "tto": False, "scenes": "", "seed": 0}


def heads(model, z, ctx, used, src, fp32, camonly, depth0):
    """c2w [R|t], K of the views `used` and depth of the views `src` from the heads (differentiable)."""
    net = model.net
    with (contextlib.nullcontext() if fp32 else autocast()):
        pose_enc = net.camera_head(net.ray_head.tokens(z[used], ctx.pos[used])[:, 0])
        ext, K = pose_enc_to_extri_intri(pose_enc[None].float(), (ctx.H, ctx.W))
        if camonly:
            return ext[0], K[0], depth0[src]
        out, _ = net.depth_head(z[src], H=ctx.H, W=ctx.W, patch_start_idx=net.patch_start_idx, pos=ctx.pos[src])
    return ext[0], K[0], torch.exp(out.movedim(1, -1)[..., 0].float().clamp(max=15.0))


def residuals(maps, depth, ext, K, src_pos, nbr_pos, stride, ok_in=None):
    """Warp residuals (ref - value) of the sources' pixels in their neighbours, flat, and the validity mask (given or computed)."""
    H, W = depth.shape[-2:]
    ys, xs = torch.meshgrid(torch.arange(stride // 2, H, stride, device=depth.device), torch.arange(stride // 2, W, stride, device=depth.device), indexing="ij")
    pix = torch.stack([xs + 0.5, ys + 0.5, torch.ones_like(xs, dtype=torch.float)], 0).float().flatten(1)
    es, oks = [], []
    for a, (i, js) in enumerate(zip(src_pos, nbr_pos)):
        world = ext[i, :, :3] @ (torch.linalg.solve(K[i], pix) * depth[a][ys, xs].flatten()) + ext[i, :, 3:]
        ref = maps[i][:, ys, xs].flatten(1)
        for j, g_j in js:
            uvw = K[j] @ (ext[j, :, :3].T @ (world - ext[j, :, 3:]))
            z = uvw[2]
            uv = uvw[:2] / z.clamp_min(1e-3)
            grid = torch.stack([uv[0] / W * 2 - 1, uv[1] / H * 2 - 1], -1)[None, None]
            val = F.grid_sample(g_j[None], grid, mode="bilinear", padding_mode="zeros", align_corners=False)[0, :, 0, :]
            ok = ((z > 1e-3) & (grid[0, 0, :, 0].abs() < 1) & (grid[0, 0, :, 1].abs() < 1)).float()
            es.append((ref - val).flatten())
            oks.append(ok[None].expand(ref.shape[0], -1).flatten())
    ok_all = torch.cat(oks).detach()
    return torch.cat(es), (ok_all if ok_in is None else ok_in)


def lm_state(model, z0, ctx, base, levels, nbr_of, cfg, device, ev, trace):
    S = z0.shape[0]
    src = np.linspace(0, S - 1, min(cfg["sources"], S)).astype(int)
    used = sorted(set(int(s) for s in src) | set(int(j) for s in src for j in nbr_of[s]))
    pos = {v: p for p, v in enumerate(used)}
    used_t, src_t = torch.tensor(used, device=device), torch.tensor([int(s) for s in src], device=device)
    src_pos = [pos[int(s)] for s in src]
    depth0 = torch.from_numpy(base["depth"]).to(device)
    z = z0.clone()
    lam_rel = cfg["lam"]
    for li, maps in enumerate(levels):
        nbr_pos = [[(pos[int(j)], maps[int(j)]) for j in nbr_of[s]] for s in src]

        def res(zz, ok_in=None, w=None):
            ext, K, depth = heads(model, zz, ctx, used_t, src_t, cfg["fp32"], cfg["camonly"], depth0)
            e, ok = residuals(maps[used_t], depth, ext, K, src_pos, nbr_pos, cfg["stride"], ok_in)
            if w is None:
                w = pba.huber_weight(e.detach(), cfg["huber"])
            return e * w.sqrt() * ok, ok, w

        for it in range(cfg["outer"]):
            t0 = time.perf_counter()
            zg = z.clone().requires_grad_(True)
            r, ok, w = res(zg)
            cost0 = 0.5 * float(r.detach().pow(2).sum())
            g = torch.autograd.grad(r, zg, r.detach(), retain_graph=True)[0]
            r0 = r.detach()

            def jtj(v):
                eps = cfg["eps"] * float(z.norm()) / max(float(v.norm()), 1e-12)
                with torch.no_grad():
                    rp = res(z + eps * v, ok, w)[0]
                jv = (rp - r0) / eps
                return torch.autograd.grad(r, zg, jv, retain_graph=True)[0]

            gg = jtj(g)
            lam = lam_rel * float((g * gg).sum() / g.pow(2).sum().clamp_min(1e-30))  # Rayleigh quotient of J^T J along g
            # CG on (J^T J + lam I) p = -g
            p = torch.zeros_like(g)
            rr = -g.clone()
            d = rr.clone()
            rs = float((rr * rr).sum())
            rs0 = rs
            n_cg = 0
            for n_cg in range(1, cfg["cg"] + 1):
                Ad = jtj(d) + lam * d
                alpha = rs / float((d * Ad).sum())
                p = p + alpha * d
                rr = rr - alpha * Ad
                rs_new = float((rr * rr).sum())
                if rs_new < 1e-4 * rs0:
                    break
                d = rr + (rs_new / rs) * d
                rs = rs_new
            Jp = jtj(p)
            pred = -float((g * p).sum()) - 0.5 * float((p * Jp).sum())
            with torch.no_grad():
                cost1 = 0.5 * float(res(z + p, ok, w)[0].pow(2).sum())
            rho = (cost0 - cost1) / max(pred, 1e-30)
            accepted = cost1 < cost0
            if accepted:
                z = z + p
                lam_rel = lam_rel * (0.3 if rho > 0.75 else 1.0 if rho > 0.25 else 3.0)
            else:
                lam_rel *= 10
            del r, zg, g
            torch.cuda.empty_cache()
            row = {"level": li, "iter": it, "cost0": cost0, "cost1": cost1, "pred": pred, "rho": rho, "accepted": accepted, "lam_rel": lam_rel, "cg": n_cg,
                   "step_rel": float(p.norm() / z.norm()), "time": time.perf_counter() - t0}
            row.update({k: v for k, v in ev(decode_np(model, z, ctx)).items() if k in ("auc03", "auc30", "loss", "focal_std")})
            trace.append(row)
            print(f"   L{li}.{it} cost {cost0:.4g} -> {cost1:.4g} (pred {pred:.3g}, rho {rho:.2f}, {'ok' if accepted else 'rej'}) cg {n_cg} lam {lam_rel:.3g} "
                  f"step {row['step_rel']:.2e} AUC@3 {100 * row['auc03']:.1f} loss {row['loss']:.4f} {row['time']:.1f}s")
    return z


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
    levels = [pba.gaussian_blur(maps0, float(s)) for s in cfg["sigmas"].split(",")]
    ev = lambda pred: stats(pred, gt, gt_ext, levels[-1], eval_src, nbr_of, cfg, device)
    out = {"base": ev(base)}
    if cfg["tto"]:
        tto_out, _, _ = pba.refine_scene(files, base, pba.parse_overrides(["iters=25"]), device)
        out["tto"] = ev(tto_out)
        torch.cuda.empty_cache()
    trace = []
    t0 = time.perf_counter()
    z = lm_state(model, z0, ctx, base, levels, nbr_of, cfg, device, ev, trace)
    out["lm"] = ev(decode_np(model, z, ctx))
    return out, trace, time.perf_counter() - t0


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
            print(f"[lm] {dataset} {scene}")
            try:
                stages, trace, secs = run_scene(gt["image_files"], gt, cfg, model, device)
            except torch.cuda.OutOfMemoryError as e:
                print(f"[lm] {dataset} {scene} FAILED: {e!r}"[:300])
                torch.cuda.empty_cache()
                continue
            with open(out_path, "a") as f:
                f.write(json.dumps({"dataset": dataset, "scene": scene, "cfg": cfg, "stages": stages, "trace": trace, "time": secs}) + "\n")
            print(f"[lm] {dataset} {scene}: " + " ".join(f"{k} {100 * v['auc03']:.1f}/{v['loss']:.4f}" for k, v in stages.items()) + f" ({secs:.0f}s)")


if __name__ == "__main__":
    main()
