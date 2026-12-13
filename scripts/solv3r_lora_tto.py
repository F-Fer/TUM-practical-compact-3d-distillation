"""Weight-space TTO of the Solv3R solver block (the 'weights' arm next to latent optimisation and output-space TTO).

Usage: .venv/bin/python scripts/solv3r_lora_tto.py <src work dir> <out.jsonl> [key=value ...]   (src: e.g. workspace/evaluation/solv3r_C8)

Per scene: the same C calls as run_bench.py, but with a per-scene adapter on the block (variant: lora_qkv | lora_all | gates), optimised with the
feature-metric loss of solv3r_latent_why.py (same fixed loss, 3 blur levels) through the last `m` calls (the earlier calls run without gradients, as in
Solv3R's training), heads frozen (TCO / Self-Geometry: adapting the decoder, not the heads). The operator, not the state, is changed, so the correction
cannot be healed by further calls. Scored: pose AUC / loss after the C calls and after `cont` more calls with the adapted block, against the plain state.
"""

import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "third_party", "solv3r"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import run_tto_pba as pba
from solv3r import Solv3R, load_images
from solv3r.model import autocast
from solv3r_latent_study import decode_np, loss_on, neighbours
from solv3r_latent_why import stats
from solv3r_x0_fit import save_pred

DEFAULTS = {"datasets": "hiroom", "calls": 8, "variant": "lora_qkv", "rank": 4, "lr": 1e-3, "m": 2, "iters": 25, "sources": 6, "nbrs": 3, "stride": 4, "huber": 0.1,
            "feat": "vgg", "sigmas": "4,2,1", "cont": "4", "scenes": "", "seed": 0, "ckpt": True, "save": ""}  # save: dir for eval_tto.py layouts of base, adapted


class LoRA(nn.Module):
    def __init__(self, base, r):
        super().__init__()
        self.base = base
        self.A = nn.Parameter(torch.empty(r, base.in_features, device=base.weight.device))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device))

    def forward(self, x):
        return self.base(x) + (x @ self.A.T) @ self.B.T


def attach(block, variant, r):
    """Wrap the block's Linear layers in LoRA (lora_qkv: attention qkv of both attentions; lora_all: + proj and the MLPs); returns (params, undo)."""
    if variant == "gates":
        saved = [block.g_frame.data.clone(), block.g_global.data.clone()]
        params = [block.g_frame, block.g_global]
        for p in params:
            p.requires_grad_(True)

        def undo():
            block.g_frame.data.copy_(saved[0])
            block.g_global.data.copy_(saved[1])
            for p in params:
                p.requires_grad_(False)
        return params, undo
    names = ("qkv",) if variant == "lora_qkv" else ("qkv", "proj", "fc1", "fc2")
    wrapped = []
    for mod_name, mod in list(block.named_modules()):
        for child_name, child in list(mod.named_children()):
            if isinstance(child, nn.Linear) and child_name in names and mod_name != "inj":
                w = LoRA(child, r)
                setattr(mod, child_name, w)
                wrapped.append((mod, child_name, child, w))

    def undo():
        for mod, child_name, child, _ in wrapped:
            setattr(mod, child_name, child)
    return [p for *_, w in wrapped for p in (w.A, w.B)], undo


def unroll(model, ctx, C, m, ckpt, grad):
    z = model.start(ctx).float()
    with torch.no_grad(), autocast():
        for _ in range(C - m if grad else C):
            z = model.net.block(z, ctx.x0, ctx.pos).float()
    if grad:
        with autocast():
            for _ in range(m):
                z = (checkpoint(model.net.block, z, ctx.x0, ctx.pos, use_reentrant=False) if ckpt else model.net.block(z, ctx.x0, ctx.pos)).float()
    return z


def run_scene(files, gt, cfg, model, device, scene_dir, dataset, scene):
    images = load_images([str(f) for f in files])
    S = images.shape[0]
    ctx = model.encode(images)
    gt_ext = gt["extrinsics"]
    z0 = model.solve(ctx, calls=cfg["calls"]).float()
    base = decode_np(model, z0, ctx)
    nbr_of = neighbours(base, cfg["nbrs"])
    eval_src = np.arange(S) if S <= 12 else np.linspace(0, S - 1, 12).astype(int)
    maps0 = images.to(device).mean(1, keepdim=True) if cfg["feat"] == "grey" else pba.vgg_features(images.to(device), 8)
    levels = [pba.gaussian_blur(maps0, float(s)) for s in cfg["sigmas"].split(",")]
    ev = lambda pred: stats(pred, gt, gt_ext, levels[-1], eval_src, nbr_of, cfg, device)
    out = {"base": ev(base)}
    cont = [int(c) for c in cfg["cont"].split(",") if c]
    for k in cont:
        out[f"plain+{k}"] = ev(decode_np(model, model.solve(ctx, calls=k, z=z0), ctx))
    depth0 = torch.from_numpy(base["depth"]).to(device)
    rng = np.random.default_rng(cfg["seed"])
    params, undo = attach(model.net.block, cfg["variant"], cfg["rank"])
    try:
        opt = torch.optim.Adam(params, lr=cfg["lr"])
        t0 = time.perf_counter()
        trace = []
        for maps in levels:
            for _ in range(cfg["iters"]):
                src = np.sort(rng.choice(S, min(cfg["sources"], S), replace=False))
                z = unroll(model, ctx, cfg["calls"], cfg["m"], cfg["ckpt"], True)
                loss = loss_on(model, z, ctx, maps, src, nbr_of, cfg["stride"], cfg["huber"], depth0)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                trace.append(float(loss))
        torch.cuda.synchronize()
        secs = time.perf_counter() - t0
        z = unroll(model, ctx, cfg["calls"], 0, False, False)
        adapted = decode_np(model, z, ctx)
        out["adapted"] = ev(adapted)
        if cfg["save"]:
            save_pred(os.path.join(cfg["save"], "base"), dataset, scene_dir, scene, base)
            save_pred(os.path.join(cfg["save"], "adapted"), dataset, scene_dir, scene, adapted)
        for k in cont:
            with torch.no_grad(), autocast():
                zc = z
                for _ in range(k):
                    zc = model.net.block(zc, ctx.x0, ctx.pos).float()
            out[f"adapted+{k}"] = ev(decode_np(model, zc, ctx))
    finally:
        undo()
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
                stages, trace, secs = run_scene(gt["image_files"], gt, cfg, model, device, scene_dir, dataset, scene)
            except torch.cuda.OutOfMemoryError as e:
                print(f"[lora] {dataset} {scene} FAILED: {e!r}"[:300])
                torch.cuda.empty_cache()
                continue
            with open(out_path, "a") as f:
                f.write(json.dumps({"dataset": dataset, "scene": scene, "cfg": cfg, "stages": stages, "trace": trace, "time": secs}) + "\n")
            print(f"[lora] {dataset} {scene}: " + " ".join(f"{k} {100 * v['auc03']:.1f}/{v['loss']:.4f}" for k, v in stages.items()) + f" ({secs:.0f}s, loss {trace[0]:.4f} -> {trace[-1]:.4f})", flush=True)


if __name__ == "__main__":
    main()
