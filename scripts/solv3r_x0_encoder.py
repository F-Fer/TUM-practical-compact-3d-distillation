"""Amortised write-back of a TTO solution into the injected encoding x0 of Solv3R (see solv3r_x0_fit.py for the per-scene fit).

Usage:
  .venv/bin/python scripts/solv3r_x0_encoder.py train workspace/study/enc.pt [key=value ...]
  .venv/bin/python scripts/solv3r_x0_encoder.py eval  workspace/study/enc.pt out.jsonl [key=value ...]

The encoder maps, per view, the cameras of the current state, the cameras of the TTO solution and the current camera token to a delta of the
first `ps` (camera + register) tokens of x0. Training: random HiRoom scenes outside the dev set (the first `ntrain` of the held-out ones, the rest stays
untouched), C in {4, 8} calls, T = the photometric TTO of that state (cached); the delta goes through the same multi-horizon camera + depth loss as the
fit, backpropagated through the calls into the encoder. Eval: dev scenes, the stages of solv3r_x0_fit.py with the encoder in place of the fit.
"""

import json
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
from run_tto_latent import camera_poses, depth_maps
from solv3r import Solv3R, load_images
from solv3r_latent_study import decode_np, neighbours
from solv3r_latent_why import stats
from solv3r_x0_fit import run_calls, target_of

DEFAULTS = {"ps": 5, "loc": "x0", "hor": "2,4,6", "steps": 3000, "lr": 3e-4, "dw": 1.0, "ndepth": 3, "ntrain": 12, "maxviews": 12, "hid": 512, "gain": 1.0,
            "cont": "0,2,4,8", "stride": 4, "huber": 0.1, "feat": "vgg", "calls": 8, "seed": 0, "scenes": "", "tto_cache": "workspace/study/tto_cache"}
DATA = "workspace/benchmark_dataset/hiroom/data"


def cam_features(c2w, K, unit):
    """[S, 13]: rotation (9), translation / unit (3), log focal."""
    return torch.cat([c2w[:, :, :3].flatten(1), c2w[:, :, 3] / unit, K[:, :1, 0].log()], 1)


class Encoder(nn.Module):
    def __init__(self, ps, dim=768, hid=512):
        super().__init__()
        self.ps, self.dim = ps, dim
        self.zproj = nn.Linear(dim, 128)
        self.mlp = nn.Sequential(nn.Linear(13 * 4 + 1 + 128, hid), nn.GELU(), nn.Linear(hid, hid), nn.GELU())
        self.out = nn.Linear(hid, ps * dim)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, cur, tgt, zcam):
        diff = tgt - cur
        ref = torch.zeros(cur.shape[0], 1, device=cur.device)
        ref[0] = 1
        x = torch.cat([cur, tgt, diff, diff.mean(0, keepdim=True).expand_as(diff), ref, self.zproj(zcam)], 1)
        return self.out(self.mlp(x)).reshape(cur.shape[0], self.ps, self.dim)


def write_back(model, enc, ctx, z, T, cfg, device):
    """(z, x0) with the encoder's delta on the first ps tokens of x0 (loc=x0) or of z (loc=z), from the state z and the TTO solution T."""
    c2w_T, K_T, d_T = T
    S = z.shape[0]
    unit = float(d_T.median())
    with torch.no_grad():
        ext, K = camera_poses(model, z, ctx, torch.arange(S, device=device))
        cur, tgt = cam_features(ext, K, unit), cam_features(c2w_T, K_T, unit)
        zcam = z[:, 0] / z.pow(2).mean().sqrt()
    delta = enc(cur, tgt, zcam) * cfg["gain"]
    ref = ctx.x0 if cfg["loc"] == "x0" else z
    new = torch.cat([ref[:, :cfg["ps"]] + ref.pow(2).mean().sqrt() * delta, ref[:, cfg["ps"]:]], 1)
    return (z, new) if cfg["loc"] == "x0" else (new, ctx.x0)


def match_loss(model, ctx, z, x0n, T, cfg, device, rng):  # z, x0n: start state and injected encoding after the write-back
    c2w_T, K_T, d_T = T
    S = z.shape[0]
    allv = torch.arange(S, device=device)
    unit = float(d_T.median())
    hor = [int(h) for h in cfg["hor"].split(",")]
    loss, done = 0.0, 0
    for h in hor:
        z = run_calls(model, z, x0n, ctx, h - done, True)
        done = h
        ext, K = camera_poses(model, z, ctx, allv)
        loss = loss + (((ext[:, :, :3] - c2w_T[:, :, :3]) ** 2).sum((1, 2)).mean() + (((ext[:, :, 3] - c2w_T[:, :, 3]) / unit) ** 2).sum(1).mean()
                       + ((K[:, 0, 0] / K_T[:, 0, 0]).log() ** 2).mean()) / len(hor)
    src = torch.tensor(np.sort(rng.choice(S, min(cfg["ndepth"], S), replace=False)), device=device)
    d = checkpoint(lambda zz: depth_maps(model, zz, ctx, src), z, use_reentrant=False)
    ld = (d[:, ::4, ::4].clamp_min(1e-6).log() - d_T[src][:, ::4, ::4].clamp_min(1e-6).log()).abs().mean()
    return loss + cfg["dw"] * ld


def tto_target(files, base, cache, device):
    if os.path.exists(cache):
        T = dict(np.load(cache))
    else:
        T, _, _ = pba.refine_scene(files, base, pba.parse_overrides(["iters=25"]), device)
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        np.savez(cache, **{k: np.asarray(v) for k, v in T.items() if k in ("depth", "extrinsics", "intrinsics")})
        torch.cuda.empty_cache()
    return T


def train_scenes(cfg):
    out = []
    for d in sorted(os.listdir(DATA)):
        for s in sorted(os.listdir(os.path.join(DATA, d))):
            for c in sorted(os.listdir(os.path.join(DATA, d, s))):
                rel = f"{d}/{s}/{c}"
                if os.path.isdir(os.path.join(DATA, rel, "image")):
                    out.append(rel)
    dev_rel = set()
    for root, dirs, _ in os.walk("workspace/evaluation/solv3r_C8/model_results/hiroom"):
        if "unposed" in dirs:
            dev_rel.add(os.path.relpath(root, "workspace/evaluation/solv3r_C8/model_results/hiroom"))
    rest = [r for r in out if r not in dev_rel]
    return rest[: cfg["ntrain"]]


def scene_files(rel, cfg):
    d = os.path.join(DATA, rel, "image")
    files = sorted(os.path.join(d, f) for f in os.listdir(d) if f.lower().endswith((".jpg", ".png")))
    if len(files) > cfg["maxviews"]:
        files = [files[i] for i in np.linspace(0, len(files) - 1, cfg["maxviews"]).astype(int)]
    return files


def train(path, cfg):
    device = torch.device("cuda")
    model = Solv3R.from_pretrained(device=device)
    enc = Encoder(cfg["ps"], hid=cfg["hid"]).to(device)
    opt = torch.optim.Adam(enc.parameters(), lr=cfg["lr"])
    scenes = train_scenes(cfg)
    print("[enc] train scenes:", scenes, flush=True)
    rng = np.random.default_rng(cfg["seed"])
    avg, t0 = None, time.perf_counter()
    for step in range(cfg["steps"]):
        rel = scenes[rng.integers(len(scenes))]
        C = int(rng.choice([4, 8]))
        files = scene_files(rel, cfg)
        images = load_images(files)
        ctx = model.encode(images)
        z = model.solve(ctx, calls=C).float()
        base = decode_np(model, z, ctx)
        T = target_of(tto_target(files, base, os.path.join(cfg["tto_cache"], f"train_{rel.replace('/', '_')}_C{C}.npz"), device), device)
        zn, x0n = write_back(model, enc, ctx, z, T, cfg, device)
        loss = match_loss(model, ctx, zn, x0n, T, cfg, device, rng)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        avg = float(loss) if avg is None else 0.98 * avg + 0.02 * float(loss)
        if step % 25 == 0:
            print(f"[enc] step {step} loss {float(loss):.4f} avg {avg:.4f} ({time.perf_counter() - t0:.0f}s)", flush=True)
        if step % 200 == 199 or step == cfg["steps"] - 1:
            torch.save({"enc": enc.state_dict(), "cfg": cfg}, path)


def evaluate(path, out_path, cfg):
    device = torch.device("cuda")
    ck = torch.load(path, map_location=device)
    cfg = {**cfg, **{k: ck["cfg"][k] for k in ("ps", "hid", "loc")}}
    model = Solv3R.from_pretrained(device=device)
    enc = Encoder(cfg["ps"], hid=cfg["hid"]).to(device)
    enc.load_state_dict(ck["enc"])
    enc.eval()
    src = "workspace/evaluation/solv3r_C8"
    done = set()
    if os.path.exists(out_path):
        done = {json.loads(l)["scene"] for l in open(out_path)}
    root = os.path.join(src, "model_results", "hiroom")
    scenes = sorted(os.path.dirname(p) for p, _, _ in os.walk(root) if os.path.basename(p) == "unposed")[: pba.DEV["hiroom"]]
    hor = [int(h) for h in cfg["hor"].split(",")]
    for scene_dir in scenes:
        scene = os.path.relpath(scene_dir, root)
        if scene in done or (cfg["scenes"] and scene not in cfg["scenes"].split(",")):
            continue
        gt = dict(np.load(os.path.join(scene_dir, "unposed", "exports", "gt_meta.npz"), allow_pickle=True))
        files, gt_ext = gt["image_files"], gt["extrinsics"]
        images = load_images([str(f) for f in files])
        S = images.shape[0]
        ctx = model.encode(images)
        z0 = model.solve(ctx, calls=cfg["calls"]).float()
        base = decode_np(model, z0, ctx)
        nbr_of = neighbours(base, 3)
        eval_src = np.arange(S) if S <= 12 else np.linspace(0, S - 1, 12).astype(int)
        level = pba.gaussian_blur(images.to(device).mean(1, keepdim=True) if cfg["feat"] == "grey" else pba.vgg_features(images.to(device), 8), 1.0)
        ev = lambda pred: stats(pred, gt, gt_ext, level, eval_src, nbr_of, cfg, device)
        T = tto_target(files, base, os.path.join(cfg["tto_cache"], f"hiroom_{scene.replace('/', '_')}_C{cfg['calls']}.npz"), device)
        out = {"base": ev(base), "tto": ev(T)}
        Tt = target_of(T, device)
        for k in [int(c) for c in cfg["cont"].split(",") if c and int(c) > 0]:
            out[f"plain+{k}"] = ev(decode_np(model, run_calls(model, z0, ctx.x0, ctx, k), ctx))
        t0 = time.perf_counter()
        with torch.no_grad():
            zn, x0n = write_back(model, enc, ctx, z0, Tt, cfg, device)
        secs = time.perf_counter() - t0
        with torch.no_grad():
            zc, d = zn, 0
            for h in hor:
                zc = run_calls(model, zc, x0n, ctx, h - d)
                d = h
                out[f"enc@{h}"] = ev(decode_np(model, zc, ctx))
            for k in [int(c) for c in cfg["cont"].split(",") if c and int(c) > 0]:
                out[f"enc@{d}+{k}"] = ev(decode_np(model, run_calls(model, zc, x0n, ctx, k), ctx))
        with open(out_path, "a") as f:
            f.write(json.dumps({"dataset": "hiroom", "scene": scene, "cfg": cfg, "stages": out, "trace": [], "time": secs}) + "\n")
        print(f"[enc] {scene}: " + " ".join(f"{k} {100 * v['auc03']:.1f}" for k, v in out.items()), flush=True)
        torch.cuda.empty_cache()


def main():
    if len(sys.argv) < 3 or sys.argv[1] not in ("train", "eval"):
        sys.exit(__doc__)
    mode, path = sys.argv[1], sys.argv[2]
    rest = sys.argv[3:]
    out_path = rest.pop(0) if mode == "eval" else None
    cfg = dict(DEFAULTS)
    for a in rest:
        k, _, v = a.partition("=")
        d = DEFAULTS[k]
        cfg[k] = v.lower() == "true" if isinstance(d, bool) else type(d)(v)
    os.chdir(REPO_ROOT)
    torch.manual_seed(cfg["seed"])
    train(path, cfg) if mode == "train" else evaluate(path, out_path, cfg)


if __name__ == "__main__":
    main()
