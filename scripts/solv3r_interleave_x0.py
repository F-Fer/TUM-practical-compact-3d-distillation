"""TTO in the loop with a persistent write-back: calls -> TTO -> write the TTO solution into z / x0 -> calls -> ... -> final TTO.

Usage: .venv/bin/python scripts/solv3r_interleave_x0.py <src work dir> <out.jsonl> [key=value ...]   (src: e.g. workspace/evaluation/solv3r_C8)

Per scene, `c1` calls, then `rounds` x (photometric TTO of the current decode, write-back by the per-scene fit of solv3r_x0_fit.py (mode z | x0, horizons
`hor`), the calls of the last horizon continue from the fitted state with the fitted x0), then a final TTO. Reference: the same number of calls without
write-back followed by one TTO (`plain`). Every stage is scored (pose AUC, loss) and timed; `calls` of the plain run = c1 + rounds x max(hor).
"""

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
from solv3r import Solv3R, load_images
from solv3r_latent_study import decode_np, neighbours
from solv3r_latent_why import stats
from solv3r_x0_fit import DEFAULTS as FIT_DEFAULTS, fit, run_calls, save_pred, target_of

DEFAULTS = {**FIT_DEFAULTS, "c1": 4, "rounds": 1, "final_tto": True, "calls": 8, "save": ""}  # save: dir for eval_tto.py layouts of plain, plain_tto, r<k>_after, final_tto


def sync():
    torch.cuda.synchronize()


def tto(files, pred, device):
    sync()
    t0 = time.perf_counter()
    out, _, _ = pba.refine_scene(files, pred, pba.parse_overrides(["iters=25"]), device)
    sync()
    torch.cuda.empty_cache()
    return out, time.perf_counter() - t0


def run_scene(files, gt, cfg, model, device, scene_dir, dataset, scene):
    images = load_images([str(f) for f in files])
    S = images.shape[0]
    ctx = model.encode(images)
    hor = [int(h) for h in cfg["hor"].split(",")]
    total = cfg["c1"] + cfg["rounds"] * max(hor)
    gt_ext = gt["extrinsics"]
    z = model.solve(ctx, calls=cfg["c1"]).float()
    base = decode_np(model, z, ctx)
    nbr_of = neighbours(base, 3)
    eval_src = np.arange(S) if S <= 12 else np.linspace(0, S - 1, 12).astype(int)
    level = pba.gaussian_blur(images.to(device).mean(1, keepdim=True) if cfg["feat"] == "grey" else pba.vgg_features(images.to(device), 8), 1.0)
    ev = lambda pred: stats(pred, gt, gt_ext, level, eval_src, nbr_of, cfg, device)
    out, times = {}, {}

    def keep(name, pred):  # pred without conf (a TTO output) takes the confidence of the start decode
        if cfg["save"]:
            save_pred(os.path.join(cfg["save"], name), dataset, scene_dir, scene, {"conf": base["conf"], **pred})
    # plain reference: `total` calls, then one TTO
    zp = model.solve(ctx, calls=total).float()
    plain = decode_np(model, zp, ctx)
    out["plain"] = ev(plain)
    keep("plain", plain)
    ptto, times["plain_tto"] = tto(files, plain, device)
    out["plain_tto"] = ev(ptto)
    keep("plain_tto", ptto)
    # interleaved
    x0 = ctx.x0
    out["c1"] = ev(base)
    rng = np.random.default_rng(cfg["seed"])
    for r in range(cfg["rounds"]):
        cur = decode_np(model, z, ctx)
        T, tt = tto(files, cur, device)
        out[f"r{r}_tto"], times[f"r{r}_tto"] = ev(T), tt
        sync()
        t0 = time.perf_counter()
        (zf, x0f), trace = fit(model, ctx, z, x0, target_of(T, device), cfg, device, rng)
        sync()
        times[f"r{r}_fit"] = time.perf_counter() - t0
        with torch.no_grad():
            z, x0 = run_calls(model, zf, x0f, ctx, max(hor)), x0f
        ctx.x0 = x0
        after = decode_np(model, z, ctx)
        out[f"r{r}_after"] = ev(after)
        keep(f"r{r}_after", after)
    if cfg["final_tto"]:
        final, times["final_tto"] = tto(files, decode_np(model, z, ctx), device)
        out["final_tto"] = ev(final)
        keep("final_tto", final)
    return out, times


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
                stages, times = run_scene(gt["image_files"], gt, cfg, model, device, scene_dir, dataset, scene)
            except torch.cuda.OutOfMemoryError as e:
                print(f"[il] {dataset} {scene} FAILED: {e!r}"[:300])
                torch.cuda.empty_cache()
                continue
            with open(out_path, "a") as f:
                f.write(json.dumps({"dataset": dataset, "scene": scene, "cfg": cfg, "stages": stages, "trace": [], "time": sum(times.values()), "times": times}) + "\n")
            print(f"[il] {dataset} {scene}: " + " ".join(f"{k} {100 * v['auc03']:.1f}" for k, v in stages.items()))


if __name__ == "__main__":
    main()
