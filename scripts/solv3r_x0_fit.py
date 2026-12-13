"""Can the TTO's solution be written into the Solv3R state so that further calls keep it?

Usage: .venv/bin/python scripts/solv3r_x0_fit.py <src work dir> <out.jsonl> [key=value ...]   (src: e.g. workspace/evaluation/solv3r_C8)

A call is z' = block(z, x0): the encoding x0 is injected at every call, so a correction of z decays towards the fixed point that x0 sets,
while a correction of x0 persists. Per scene: C calls, the output-space photometric TTO (target T: cameras + depth), then a delta is fitted
(Adam) so that the cameras / depth decoded after the `hor` call counts match T:
  mode=z   delta on the state z_C, mode=x0 delta on the injected encoding x0 (all tokens, or the first `ps` camera / register tokens)
  hor      call counts (from z_C) at which the decode must match T, e.g. 2,4,6
  fromstart=true: start from the encodings instead of z_C (hor = total call counts, e.g. 8,12,16)
Every result is scored (pose AUC, loss at the finest feature-metric level) after the fit and after `cont` more calls with the fitted x0,
against the same calls with the original x0.
"""

import contextlib
import json
import os
import shutil
import sys
import time

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "third_party", "solv3r"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import run_tto_pba as pba
from depth_anything_3.utils.geometry import as_homogeneous
from run_tto_latent import camera_poses, depth_maps
from solv3r import Solv3R, load_images
from solv3r.model import autocast
from solv3r_latent_study import decode_np, neighbours
from solv3r_latent_why import stats

DEFAULTS = {"datasets": "hiroom", "calls": 8, "mode": "x0", "hor": "2,4,6", "ps": 0, "fromstart": False, "steps": 100, "lr": 3e-3, "dw": 1.0, "ndepth": 3,
            "ckpt": True, "cont": "0,2,4,8", "stride": 4, "huber": 0.1, "feat": "vgg", "scenes": "", "seed": 0, "tto_cache": "workspace/study/tto_cache"}


def save_pred(dst, dataset, scene_dir, scene, pred):
    """Write a prediction in the layout eval_tto.py scores: <dst>/model_results/<dataset>/<scene>/unposed/exports/{mini_npz/results.npz, gt_meta.npz}."""
    out = os.path.join(dst, "model_results", dataset, scene, "unposed", "exports")
    os.makedirs(os.path.join(out, "mini_npz"), exist_ok=True)
    np.savez(os.path.join(out, "mini_npz", "results.npz"), **{k: np.asarray(pred[k]) for k in ("depth", "extrinsics", "intrinsics", "conf") if k in pred})
    shutil.copy(os.path.join(scene_dir, "unposed", "exports", "gt_meta.npz"), os.path.join(out, "gt_meta.npz"))


def run_calls(model, z, x0, ctx, n, ckpt=False):
    with autocast():
        for _ in range(n):
            z = checkpoint(model.net.block, z, x0, ctx.pos, use_reentrant=False) if ckpt else model.net.block(z, x0, ctx.pos)
    return z.float()


def target_of(T, device):
    c2w = torch.from_numpy(np.linalg.inv(as_homogeneous(T["extrinsics"]))[:, :3]).float().to(device)
    return c2w, torch.from_numpy(T["intrinsics"]).float().to(device), torch.from_numpy(T["depth"]).float().to(device)


def fit(model, ctx, z_init, x0, target, cfg, device, rng):
    """Adam on delta (z or x0); returns the fitted (z_init', x0') and the loss trace."""
    c2w_T, K_T, d_T = target
    S = z_init.shape[0]
    allv = torch.arange(S, device=device)
    unit = float(d_T.median())
    ps = cfg["ps"] or None
    ref = x0 if cfg["mode"] == "x0" else z_init
    scale = ref.pow(2).mean().sqrt()
    shape = ref.shape if ps is None else (S, ps, ref.shape[-1])
    delta = torch.zeros(shape, device=device, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=cfg["lr"])
    hor = [int(h) for h in cfg["hor"].split(",")]

    def apply(d):
        full = d if ps is None else torch.cat([d, torch.zeros_like(ref[:, ps:])], 1)
        return ref + scale * full

    trace = []
    for step in range(cfg["steps"]):
        new = apply(delta)
        x0n, zn = (new, z_init) if cfg["mode"] == "x0" else (x0, new)
        z, loss, done = zn, 0.0, 0
        for h in hor:  # the cameras / depth must match at every horizon: a fit for one call count alone does not persist
            z = run_calls(model, z, x0n, ctx, h - done, cfg["ckpt"])
            done = h
            ext, K = camera_poses(model, z, ctx, allv)
            lr_ = ((ext[:, :, :3] - c2w_T[:, :, :3]) ** 2).sum((1, 2)).mean()
            lt = (((ext[:, :, 3] - c2w_T[:, :, 3]) / unit) ** 2).sum(1).mean()
            lf = ((K[:, 0, 0] / K_T[:, 0, 0]).log() ** 2).mean()
            loss = loss + (lr_ + lt + lf) / len(hor)
        src = torch.tensor(np.sort(rng.choice(S, min(cfg["ndepth"], S), replace=False)), device=device)  # depth only at the last horizon (memory)
        d = checkpoint(lambda zz: depth_maps(model, zz, ctx, src), z, use_reentrant=False)
        ld = (d[:, ::4, ::4].clamp_min(1e-6).log() - d_T[src][:, ::4, ::4].clamp_min(1e-6).log()).abs().mean()
        loss = loss + cfg["dw"] * ld
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 10 == 0 or step == cfg["steps"] - 1:
            trace.append({"step": step, "loss": float(loss), "rot": float(lr_), "trans": float(lt), "focal": float(lf), "depth": float(ld)})
    with torch.no_grad():
        new = apply(delta)
    return (z_init, new.detach()) if cfg["mode"] == "x0" else (new.detach(), x0), trace


def run_scene(files, gt, cfg, model, device, cache_key):
    images = load_images([str(f) for f in files])
    S = images.shape[0]
    ctx = model.encode(images)
    z0 = model.solve(ctx, calls=cfg["calls"]).float()
    base = decode_np(model, z0, ctx)
    gt_ext = gt["extrinsics"]
    nbr_of = neighbours(base, 3)
    eval_src = np.arange(S) if S <= 12 else np.linspace(0, S - 1, 12).astype(int)
    maps0 = images.to(device).mean(1, keepdim=True) if cfg["feat"] == "grey" else pba.vgg_features(images.to(device), 8)
    level = pba.gaussian_blur(maps0, 1.0)
    ev = lambda pred: stats(pred, gt, gt_ext, level, eval_src, nbr_of, cfg, device)
    out = {"base": ev(base)}
    cache = os.path.join(cfg["tto_cache"], cache_key + ".npz")
    if os.path.exists(cache):
        T = dict(np.load(cache))
    else:
        T, _, _ = pba.refine_scene(files, base, pba.parse_overrides(["iters=25"]), device)
        os.makedirs(cfg["tto_cache"], exist_ok=True)
        np.savez(cache, **{k: np.asarray(v) for k, v in T.items() if k in ("depth", "extrinsics", "intrinsics")})
        torch.cuda.empty_cache()
    out["tto"] = ev(T)
    target = target_of(T, device)
    x0 = ctx.x0
    for k in [int(c) for c in cfg["cont"].split(",") if c]:  # plain continuation, for reference
        out[f"plain+{k}"] = ev(decode_np(model, run_calls(model, z0, x0, ctx, k), ctx))
    torch.cuda.empty_cache()
    t0 = time.perf_counter()
    z_init = ctx.x0.clone() if cfg["fromstart"] else z0
    (zf, x0f), trace = fit(model, ctx, z_init, x0, target, cfg, device, np.random.default_rng(cfg["seed"]))
    secs = time.perf_counter() - t0
    hor = [int(h) for h in cfg["hor"].split(",")]
    with torch.no_grad():
        zc, done = zf, 0
        for h in hor:
            zc = run_calls(model, zc, x0f, ctx, h - done)
            done = h
            out[f"fit@{h}"] = ev(decode_np(model, zc, ctx))
        for k in [int(c) for c in cfg["cont"].split(",") if c and int(c) > 0]:
            out[f"fit@{done}+{k}"] = ev(decode_np(model, run_calls(model, zc, x0f, ctx, k), ctx))
    return out, trace, secs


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
    device = torch.device("cuda")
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
                stages, trace, secs = run_scene(gt["image_files"], gt, cfg, model, device, f"{dataset}_{scene.replace('/', '_')}_C{cfg['calls']}")
            except torch.cuda.OutOfMemoryError as e:
                print(f"[x0] {dataset} {scene} FAILED: {e!r}"[:300])
                torch.cuda.empty_cache()
                continue
            with open(out_path, "a") as f:
                f.write(json.dumps({"dataset": dataset, "scene": scene, "cfg": cfg, "stages": stages, "trace": trace, "time": secs}) + "\n")
            print(f"[x0] {dataset} {scene}: " + " ".join(f"{k} {100 * v['auc03']:.1f}" for k, v in stages.items()) + f" ({secs:.0f}s, final fit loss {trace[-1]['loss']:.4f})")


if __name__ == "__main__":
    main()
