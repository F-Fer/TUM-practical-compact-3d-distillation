"""TartanAir (v1, Hugging Face `theairlabcmu/tartanair`, BSD-3) trajectories as GMR training windows: synthetic, 18
outdoor and indoor environments, exact depth and poses, one camera (640 x 480, fx = fy = 320). HTTP range reads of the
per-environment zips (image_left.zip, depth_left.zip; only the windows' frames are read).

    .venv/bin/python scripts/gmr_prep_tartanair.py --out /cluster/vc17/pr26rb00/gmr_data/tartanair [--windows 2]

Per trajectory (<env>/<Easy|Hard>/P0xx), `windows` windows of `frames` frames every `stride`-th, at seeded random
starts. Images are re-encoded as JPEG q95; depth (planar, metres) is written in the f16 format of scripts/gmr_data.py,
with the sky (> max_depth) as unknown. Poses: pose_left.txt is camera-to-world (tx ty tz qx qy qz qw) with NED camera
axes (x forward, y right, z down); converted to world-to-camera with OpenCV axes (the world frame stays NED).
"""

import argparse
import concurrent.futures as cf
import io
import os
import random
import sys
import zipfile
import zlib

import numpy as np
import requests
from PIL import Image
from scipy.spatial.transform import Rotation

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "distill_steps"))
from gmr_data import check, write_depth  # noqa: E402
from prep_dl3dv import SignedFile  # noqa: E402

REPO = "theairlabcmu/tartanair"
URL = f"https://huggingface.co/datasets/{REPO}/resolve/main"
K0 = np.array([[320.0, 0, 319.5], [0, 320.0, 239.5], [0, 0, 1]])  # 90 deg field of view, centred
A = np.array([[0.0, 0, 1], [1, 0, 0], [0, 1, 0]])  # OpenCV camera axes -> NED camera axes (x_ned = z_cv, ...)


def fetch_env(env, diff, out, windows, frames, stride, max_depth, seed):
    s = requests.Session()
    try:
        zi = zipfile.ZipFile(io.BufferedReader(SignedFile(f"{URL}/{env}/{diff}/image_left.zip", s), buffer_size=1 << 20))
        zd = zipfile.ZipFile(io.BufferedReader(SignedFile(f"{URL}/{env}/{diff}/depth_left.zip", s), buffer_size=1 << 20))
    except Exception as e:  # noqa: BLE001
        return f"{env}/{diff}", f"skip ({e!r})"
    inames, dnames = set(zi.namelist()), set(zd.namelist())
    trajs = sorted({n.split("/")[2] for n in inames if n.endswith("pose_left.txt")})
    msgs = []
    for tr in trajs:
        base = f"{env}/{diff}/{tr}"
        T = np.loadtxt(io.StringIO(zi.read(f"{base}/pose_left.txt").decode()))
        n = len(T)
        span = (frames - 1) * stride + 1
        if n < span + 10:
            msgs.append(f"{tr} skip ({n})")
            continue
        rng = random.Random(seed + zlib.crc32(base.encode()))
        # windows from disjoint stretches of the trajectory
        starts = sorted(rng.sample(range(0, n - span, span), min(windows, (n - span) // span)) if n - span >= span else [0])
        for w, st in enumerate(starts):
            d = os.path.join(out, f"{env}_{diff}_{tr}_{w}")
            if os.path.exists(os.path.join(d, "DONE")):
                continue
            try:
                os.makedirs(d, exist_ok=True)
                fr, Es = [], []
                for k in range(st, st + span, stride):
                    im, dp = f"{base}/image_left/{k:06d}_left.png", f"{base}/depth_left/{k:06d}_left_depth.npy"
                    if im not in inames or dp not in dnames:
                        continue
                    name = f"{k:06d}"
                    Image.open(io.BytesIO(zi.read(im))).convert("RGB").save(os.path.join(d, f"{name}.jpg"), quality=95)
                    dep = np.load(io.BytesIO(zd.read(dp))).astype(np.float32)
                    write_depth(os.path.join(d, f"{name}_depth.png"), np.where(dep < max_depth, dep, 0), "f16")
                    Rwc = Rotation.from_quat(T[k, 3:7]).as_matrix() @ A  # OpenCV camera -> world
                    Es.append(np.concatenate([Rwc.T, (-Rwc.T @ T[k, :3])[:, None]], 1))
                    fr.append(name)
                np.savez(os.path.join(d, "meta.npz"), frames=np.array(fr), K=np.tile(K0, (len(fr), 1, 1)), E=np.stack(Es),
                         image_hw=np.array([480, 640]), source="tartanair", split=diff, depth_format="f16")
                open(os.path.join(d, "DONE"), "w").write(f"{len(fr)}\n")
            except Exception as e:  # noqa: BLE001
                msgs.append(f"{tr}_{w} failed ({e!r})")
        msgs.append(f"{tr} {len(starts)}x{frames} of {n}")
    return f"{env}/{diff}", ", ".join(msgs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--windows", type=int, default=2, help="per trajectory")
    ap.add_argument("--frames", type=int, default=48)
    ap.add_argument("--stride", type=int, default=6)
    ap.add_argument("--max_depth", type=float, default=1000.0, help="m; farther (sky) is unknown")
    ap.add_argument("--envs", default="", help="comma-separated (default: all)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--check", action="store_true", help="first environment only, then the depth consistency check")
    a = ap.parse_args()
    from huggingface_hub import HfApi

    files = HfApi().list_repo_files(REPO, repo_type="dataset")
    envs = sorted({tuple(f.split("/")[:2]) for f in files if f.endswith("/image_left.zip")})
    if a.envs:
        envs = [e for e in envs if e[0] in a.envs.split(",")]
    if a.check:
        envs = envs[:1]
    print(f"[tartanair] {len(envs)} environment/difficulty pairs", flush=True)
    os.makedirs(a.out, exist_ok=True)
    with cf.ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(fetch_env, e, df, a.out, a.windows, a.frames, a.stride, a.max_depth, a.seed) for e, df in envs]
        for k, f in enumerate(cf.as_completed(futs)):
            name, msg = f.result()
            print(f"[{k + 1}/{len(envs)}] {name}: {msg}", flush=True)
    if a.check:
        ws = sorted(d for d in os.listdir(a.out) if os.path.exists(os.path.join(a.out, d, "DONE")))
        for d in ws[:3]:
            check(os.path.join(a.out, d))


if __name__ == "__main__":
    main()
