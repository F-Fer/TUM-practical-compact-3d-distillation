"""Feed-forward states of the GMR training windows (scripts/gmr_data.py layout): the starting geometry whose errors the
refiner learns to correct.

    .venv/bin/python scripts/gmr_states.py <out root> <name>=<window root> ... [--states S_raw,S_bp,...] [--shard i/n]

Per window, every frame goes through each model at once, as in the benchmark (DA3: 504 px, ref_view_strategy=first;
DéjàView through scripts/baselines.py), optionally followed by B′ (scripts/run_tto_pba.py iters=25). Stored per state
(<out>/<name>/<window>.npz, keys <state>_<field>):
  depth, conf  [N, 96, 128] float16, point-sampled (bilinear) at the pixel centres of 1/4 of the refiner resolution
               (384 x 512; every window is 4:3): all that the geometric warp of the coarsest stages needs
  qa           the window's GT consistency (scripts/gmr_data.check), for gmr_train2.py qa_max
  K            [N, 3, 3] at that 96 x 128 grid;  E [N, 3, 4] world-to-camera;  nb [N, 10] int16 covisible neighbours
               (run_tto_pba.select_neighbors, spread, from the state's own full-resolution geometry, as at test time)
States: S/B/L = DA3-SMALL / BASE / LARGE-1.1, D = DéjàView (released, the adapter's default K); _raw = the prediction,
_bp = + B′. Resumes: windows whose file exists are skipped.
"""

import argparse
import glob
import os
import sys
import time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_tto_pba as rp  # noqa: E402
from gmr_data import check, read_meta, scale_K  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = {"S": "depth-anything/DA3-SMALL", "B": "depth-anything/DA3-BASE", "L": "depth-anything/DA3-LARGE-1.1", "D": "nvidia/dvlt"}
GRID = (96, 128)


def windows(root):
    """Complete window dirs of a root: new layout (<w>/DONE) or ARKit windows whose poses are already interpolated
    (scripts/gmr_arkit_interp.py keeps the old ones as traj_nearest), so states can start while a download runs."""
    out = []
    for d in sorted(glob.glob(os.path.join(root, "*"))):
        if not (os.path.isdir(d) and os.path.exists(os.path.join(d, "meta.npz"))):
            continue
        if os.path.exists(os.path.join(d, "DONE")):
            out.append(d)
            continue
        try:
            if "traj_nearest" in np.load(os.path.join(d, "meta.npz")).files:
                out.append(d)
        except Exception:  # noqa: BLE001  (being rewritten by the interpolation)
            pass
    return out


def load_model(key, dev):
    if key == "D":
        import baselines

        return baselines.load(MODELS[key]).to(dev)
    from depth_anything_3.api import DepthAnything3

    return DepthAnything3.from_pretrained(MODELS[key]).to(dev).eval()


def predict(model, key, files):
    if key == "D":
        p = model.inference(files)
        return {k: np.asarray(p[k], np.float32) for k in ("depth", "conf", "extrinsics", "intrinsics")}
    with torch.no_grad():
        p = model.inference(files, ref_view_strategy="first")
    return dict(depth=np.asarray(p.depth, np.float32), conf=np.asarray(p.conf, np.float32),
                extrinsics=np.asarray(p.extrinsics, np.float32)[:, :3], intrinsics=np.asarray(p.intrinsics, np.float32))


def pack(pred, dev):
    """The stored fields of one state."""
    dep = torch.from_numpy(pred["depth"]).float().to(dev)
    N, H, W = dep.shape
    E = torch.from_numpy(pred["extrinsics"][:, :3]).float().to(dev)
    K = torch.from_numpy(pred["intrinsics"]).float().to(dev)
    nb = rp.select_neighbors(dep, E[:, :, :3], E[:, :, 3], K, 10, 0.05, mode="spread")
    small = lambda x: F.interpolate(torch.from_numpy(x).float()[:, None], size=GRID, mode="bilinear", align_corners=False)[:, 0]  # noqa: E731
    return dict(depth=small(pred["depth"]).half().numpy(), conf=small(pred["conf"]).half().numpy(),
                K=scale_K(pred["intrinsics"], (H, W), GRID).astype(np.float32), E=pred["extrinsics"][:, :3].astype(np.float32),
                nb=nb.cpu().numpy().astype(np.int16))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("roots", nargs="+", help="name=window root")
    ap.add_argument("--states", default="S_raw,S_bp,B_raw,B_bp,L_raw,D_raw")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--max_windows", type=int, default=0, help="per root (0 = all)")
    ap.add_argument("--hours", type=float, default=5.5, help="stop starting windows after this long")
    ap.add_argument("--reverse", action="store_true", help="last window first (a second job on the same windows meets the first one in the middle)")
    ap.add_argument("--follow", default="", help="marker file: after a pass, list the windows again (a download is still "
                    "running) until this file exists and a pass found nothing new")
    a = ap.parse_args()
    os.chdir(REPO)
    sys.stdout.reconfigure(line_buffering=True)
    dev = "cuda"
    si, sn = (int(x) for x in a.shard.split("/"))
    states = a.states.split(",")
    keys = sorted({s.split("_")[0] for s in states})
    models = {k: load_model(k, dev) for k in keys}
    pba_cfg = rp.parse_overrides(["iters=25"])
    t0 = time.time()
    while True:
        new = run_pass(a, models, keys, states, pba_cfg, si, sn, dev, t0)
        if new < 0 or not a.follow:
            return
        if new == 0:
            if os.path.exists(a.follow):
                print("[states] download finished, all windows done")
                return
            time.sleep(300)


def run_pass(a, models, keys, states, pba_cfg, si, sn, dev, t0):
    """One pass over the windows that exist now; returns how many were processed (-1: time limit)."""
    n_new = 0
    for spec in a.roots:
        name, root = spec.split("=", 1)
        ws = windows(root)
        if a.max_windows:
            ws = ws[: a.max_windows]
        ws = ws[si::sn][:: -1 if a.reverse else 1]
        os.makedirs(os.path.join(a.out, name), exist_ok=True)
        print(f"[states] {name}: {len(ws)} windows (shard {a.shard})")
        for wi, d in enumerate(ws):
            op = os.path.join(a.out, name, os.path.basename(d) + ".npz")
            if os.path.exists(op):
                continue
            if time.time() - t0 > a.hours * 3600:
                print("[states] time limit reached")
                return -1
            rec, t1 = {}, time.time()
            try:
                # GT check of the window (scripts/gmr_data.check: median relative depth error between nearby frames);
                # gmr_train2.py qa_max drops windows above it (fast ARKit motion leaves ~1 deg pose errors)
                rec["qa"] = np.float32(check(d, pairs=16, verbose=False))
                m = read_meta(d)
                files = [os.path.join(d, f"{f}.jpg") for f in m["frames"]]
                for k in keys:
                    pred = predict(models[k], k, files)
                    if f"{k}_raw" in states:
                        rec.update({f"{k}_raw_{f}": v for f, v in pack(pred, dev).items()})
                    if f"{k}_bp" in states:
                        o, _, _ = rp.refine_scene(files, pred, pba_cfg, torch.device(dev))
                        rec.update({f"{k}_bp_{f}": v for f, v in pack({**pred, **o}, dev).items()})
            except Exception as e:  # noqa: BLE001  (OOM, a window being rewritten: skipped, retried by the next run)
                print(f"[states] {name}/{os.path.basename(d)} FAILED {e!r}")
                torch.cuda.empty_cache()
                continue
            np.savez(op + ".tmp.npz", **rec)
            os.replace(op + ".tmp.npz", op)
            n_new += 1
            if wi % 25 == 0:
                print(f"[states] {name} {wi + 1}/{len(ws)} {os.path.basename(d)}: {len(files)} frames, {time.time() - t1:.1f} s ({(time.time() - t0) / 60:.0f} min)")
    return n_new


if __name__ == "__main__":
    main()
