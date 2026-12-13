"""Shortcut distillation of the Solv3R calls: fine-tune a copy of the solver block so that `calls` calls (default 4) from the encodings reach the state that the
original block reaches after `target` calls (default 16). Self-supervised: the teacher is Solv3R itself, no ground truth and no TTO output is used (the earlier
amortised write-back encoders targeted TTO outputs and learned nothing).

Usage: .venv/bin/python scripts/solv3r_shortcut.py <src work dir> <out prefix> [key=value ...]
  src: any run_bench.py work dir (scene list + gt_meta.npz), e.g. workspace/evaluation/dvlt. Training scenes = the NON-dev scenes of `train_sets`
  (images only, GT is never read for training); evaluation = the dev scenes of `eval_sets` (camera-head AUC@3 / AUC@30 against GT).
  Writes <out prefix>.pt (the block's state dict) and <out prefix>.jsonl (one row per dev scene: plain calls vs the shortcut block).

Loss per step on a random subset of `views` frames of a training scene: state error (relative L2) of the student after j calls against the teacher after
j * target / calls calls (all j, weight rising to 1 at the end), plus the error of the decoded camera encoding and log-depth at the end (frozen heads),
which is what the TTO consumes.
"""

import copy
import json
import os
import sys
import time

import numpy as np
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "third_party", "solv3r"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import run_tto_pba as pba
from depth_anything_3.utils.geometry import as_homogeneous
from solv3r import Solv3R, load_images
from solv3r.model import autocast
from solv3r_latent_study import decode_np, score

DEFAULTS = {"calls": 4, "target": 16, "steps": 600, "lr": 1e-5, "views": 12, "train_sets": "hiroom,7scenes,scannetpp,dtu64,eth3d", "eval_sets": "hiroom",
            "w_state": 1.0, "w_cam": 1.0, "w_depth": 1.0, "seed": 0, "eval_only": False, "load": "", "ckpt_every": 200, "dev_in_train": False}


def parse(args):
    cfg = dict(DEFAULTS)
    for a in args:
        k, _, v = a.partition("=")
        if k not in DEFAULTS:
            sys.exit(f"unknown override {k!r}, expected one of {list(DEFAULTS)}")
        d = DEFAULTS[k]
        cfg[k] = v.lower() == "true" if isinstance(d, bool) else type(d)(v)
    return cfg


def scene_lists(src, sets, dev):
    out = []
    for dataset in sets.split(","):
        data_dir = os.path.join(src, "model_results", dataset)
        scenes = sorted(os.path.dirname(p) for p, _, _ in os.walk(data_dir) if os.path.basename(p) == "unposed")
        n = pba.DEV[dataset]
        for s in (scenes[:n] if dev else scenes[n:]):
            out.append((dataset, os.path.relpath(s, data_dir), os.path.join(s, "unposed", "exports", "gt_meta.npz")))
    return out


def student_solve(block, ctx, calls, z=None):
    """`calls` calls of `block` with gradients (model.step is no_grad)."""
    z = ctx.x0.clone() if z is None else z
    traj = []
    with autocast():
        for _ in range(calls):
            z = block(z, ctx.x0, ctx.pos)
            traj.append(z)
    return traj


def decode_targets(model, z, ctx):
    with torch.no_grad(), autocast():
        out = model.net.decode(z, ctx.H, ctx.W, ctx.pos)
    return out["pose_enc"].float(), torch.log(out["depth"][..., 0].float().clamp_min(1e-6))


def train(model, block, cfg, train_scenes, device):
    params = [p for p in block.parameters()]
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=0.0)
    rng = np.random.default_rng(cfg["seed"])
    stride = cfg["target"] // cfg["calls"]
    t0 = time.perf_counter()
    run = []
    for step in range(1, cfg["steps"] + 1):
        dataset, scene, meta = train_scenes[rng.integers(len(train_scenes))]
        files = [str(f) for f in dict(np.load(meta, allow_pickle=True))["image_files"]]
        idx = np.sort(rng.choice(len(files), min(cfg["views"], len(files)), replace=False))
        images = load_images([files[i] for i in idx])
        ctx = model.encode(images)
        with torch.no_grad(), autocast():  # teacher trajectory with the original block
            zt, teach = ctx.x0.clone(), []
            for c in range(1, cfg["target"] + 1):
                zt = model.step(zt, ctx)
                if c % stride == 0:
                    teach.append(zt.float())
        pose_t, logd_t = decode_targets(model, teach[-1], ctx)
        traj = student_solve(block, ctx, cfg["calls"])
        l_state = sum((j + 1) / cfg["calls"] * ((z.float() - t).norm() / t.norm()) for j, (z, t) in enumerate(zip(traj, teach))) / sum((j + 1) / cfg["calls"] for j in range(cfg["calls"]))
        with autocast():
            out = model.net.decode(traj[-1].float(), ctx.H, ctx.W, ctx.pos)
        l_cam = (out["pose_enc"].float() - pose_t).pow(2).mean()
        l_dep = (torch.log(out["depth"][..., 0].float().clamp_min(1e-6)) - logd_t).abs().mean()
        loss = cfg["w_state"] * l_state + cfg["w_cam"] * l_cam + cfg["w_depth"] * l_dep
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        base = float((teach[0] - teach[-1]).norm() / teach[-1].norm())  # reference: the original block's state after `calls` calls
        run.append([float(l_state), float(l_cam), float(l_dep), base])
        if step % 20 == 0:
            m = np.mean(run[-20:], 0)
            print(f"[shortcut] step {step} {dataset}/{scene} state {m[0]:.4f} (plain {cfg['calls']} calls: {m[3]:.4f}) cam {m[1]:.5f} depth {m[2]:.4f} ({time.perf_counter() - t0:.0f}s)")
        if step % cfg["ckpt_every"] == 0:
            torch.save(block.state_dict(), cfg["_out"] + ".pt")
    torch.save(block.state_dict(), cfg["_out"] + ".pt")


@torch.no_grad()
def evaluate(model, block, cfg, eval_scenes, out_path):
    done = set()
    if os.path.exists(out_path):
        done = {(json.loads(l)["dataset"], json.loads(l)["scene"]) for l in open(out_path)}
    for dataset, scene, meta in eval_scenes:
        if (dataset, scene) in done:
            continue
        gt = dict(np.load(meta, allow_pickle=True))
        gt_ext = torch.from_numpy(as_homogeneous(gt["extrinsics"]))
        images = load_images([str(f) for f in gt["image_files"]])
        ctx = model.encode(images)
        row = {"dataset": dataset, "scene": scene, "S": int(images.shape[0]), "plain": {}, "short": {}, "time": {}}
        for c in (2, 4, 8, 16):
            row["plain"][c] = score(decode_np(model, model.solve(ctx, calls=c), ctx), gt_ext)
        for c in (cfg["calls"], 2 * cfg["calls"]):  # the shortcut block after its trained number of calls and after twice that
            z = ctx.x0.clone()
            torch.cuda.synchronize()
            t = time.perf_counter()
            with autocast():
                for _ in range(c):
                    z = block(z, ctx.x0, ctx.pos)
            torch.cuda.synchronize()
            row["time"][c] = time.perf_counter() - t
            row["short"][c] = score(decode_np(model, z.float(), ctx), gt_ext)
        with open(out_path, "a") as f:
            f.write(json.dumps(row) + "\n")
        p, s = row["plain"], row["short"]
        print(f"[shortcut-eval] {dataset} {scene} S={row['S']}: plain 4/8/16 {100 * p[4]['auc03']:.1f}/{100 * p[8]['auc03']:.1f}/{100 * p[16]['auc03']:.1f} "
              f"shortcut {cfg['calls']}/{2 * cfg['calls']} " + "/".join(f"{100 * s[c]['auc03']:.1f}" for c in s))


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    src, out, cfg = sys.argv[1], sys.argv[2], parse(sys.argv[3:])
    cfg["_out"] = out
    sys.stdout.reconfigure(line_buffering=True)
    os.chdir(REPO_ROOT)
    torch.manual_seed(cfg["seed"])
    device = torch.device("cuda")
    model = Solv3R.from_pretrained(device=device)
    block = copy.deepcopy(model.net.block)
    if cfg["load"]:
        block.load_state_dict(torch.load(cfg["load"], map_location=device))
    train_scenes = scene_lists(src, cfg["train_sets"], dev=False)
    if cfg["dev_in_train"]:  # transductive variant: images of the dev scenes (no GT) are in the training pool
        train_scenes += scene_lists(src, cfg["train_sets"], dev=True)
    print(f"[shortcut] {len(train_scenes)} training scenes, params {sum(p.numel() for p in block.parameters()) / 1e6:.1f}M")
    if not cfg["eval_only"]:
        train(model, block, cfg, train_scenes, device)
    block.eval()
    evaluate(model, block, cfg, scene_lists(src, cfg["eval_sets"], dev=True), out + ".jsonl")


if __name__ == "__main__":
    main()
