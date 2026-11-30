"""Hypersim camera trajectories as GMR training windows (synthetic indoor, exact depth and cameras), fetched by HTTP
range reads of the per-scene zips (only the tonemapped previews, the depth and the camera files; ~2.2 GB zips, ~0.1 GB read
per trajectory).

    .venv/bin/python scripts/gmr_prep_hypersim.py --out /cluster/vc17/pr26rb00/gmr_data/hypersim [--n 0] [--check]

One window per (scene, camera): every frame of the public release (metadata_images_split_scene_v1.csv). Hypersim's
cameras are general projective (`M_cam_from_uv`, contrib/mikeroberts3000/metadata_camera_parameters.csv): it is
decomposed (RQ) into an upper-triangular K and a rotation of the image plane against the keyframe orientation; scenes
whose K has skew, non-square pixels or a principal point more than 5 % off-centre (tilt-shift renders) are skipped
(309 of 482 scenes remain). Depth: `depth_meters` is the distance to the optical centre; it is converted to planar depth
of the effective camera and written at half resolution (mean of each 2 x 2 block, 0 where the block straddles an edge
(> 1 % spread) or has no geometry) as uint16 mm PNG.

Window layout (shared by all scripts/gmr_prep_*.py): <out>/<window>/<frame>.jpg, <frame>_depth.png (uint16 mm, 0 =
unknown, any resolution), meta.npz (scripts/gmr_data.py). <window>/DONE marks it complete. --check: depth
consistency between frames of the first window (median relative depth error of points
projected into another frame where both see them), which validates poses + intrinsics + depth conversion.
"""

import argparse
import concurrent.futures as cf
import csv
import io
import os
import random
import sys
import zipfile

import h5py
import numpy as np
import requests
import scipy.linalg as sl
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "distill_steps"))
from prep_arkit import HTTPFile  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gmr_data import check  # noqa: E402

URL = "https://docs-assets.developer.apple.com/ml-research/datasets/hypersim/v1/scenes"
META = "https://raw.githubusercontent.com/apple/ml-hypersim/main"
W0, H0 = 1024, 768


def cameras(meta_dir):
    """Per scene: (K, R_img, meters_per_unit) for the scenes with a normal pinhole."""
    p = os.path.join(meta_dir, "metadata_camera_parameters.csv")
    if not os.path.exists(p):
        os.makedirs(meta_dir, exist_ok=True)
        open(p, "wb").write(requests.get(f"{META}/contrib/mikeroberts3000/metadata_camera_parameters.csv", timeout=60).content)
    S = np.array([[W0 / 2, 0, W0 / 2 - 0.5], [0, -H0 / 2, H0 / 2 - 0.5], [0, 0, 1]])  # NDC uv -> pixel (centres at integers)
    F = np.diag([1.0, -1, -1])  # OpenGL camera (y up, z backward) -> OpenCV
    out = {}
    for r in csv.DictReader(open(p)):
        if (float(r["settings_output_img_width"]), float(r["settings_output_img_height"])) != (W0, H0):
            continue
        M = np.array([float(r[f"M_cam_from_uv_{i}{j}"]) for i in range(3) for j in range(3)]).reshape(3, 3)
        K, R = sl.rq(S @ np.linalg.inv(M) @ F)  # pixel ~ K R X_cv
        D = np.diag(np.sign(np.diag(K)))
        K, R = K @ D, D @ R
        if np.linalg.det(R) < 0:
            K, R = -K, -R
        K = K / K[2, 2]
        if abs(K[0, 1]) / K[0, 0] > 1e-3 or abs(K[1, 1] / K[0, 0] - 1) > 0.01 or \
                max(abs(K[0, 2] - (W0 / 2 - 0.5)) / W0, abs(K[1, 2] - (H0 / 2 - 0.5)) / H0) > 0.05:
            continue
        K[0, 1] = 0.0
        out[r["scene_name"]] = (K, R, float(r["settings_units_info_meters_scale"]))
    return out


def frame_lists(meta_dir):
    p = os.path.join(meta_dir, "metadata_images_split_scene_v1.csv")
    if not os.path.exists(p):
        open(p, "wb").write(requests.get(f"{META}/evermotion_dataset/analysis/metadata_images_split_scene_v1.csv", timeout=60).content)
    fl = {}
    for r in csv.DictReader(open(p)):
        if r["included_in_public_release"] == "True":
            fl.setdefault((r["scene_name"], r["camera_name"]), []).append((int(r["frame_id"]), r["split_partition_name"]))
    return fl


def h5(z, name):
    with h5py.File(io.BytesIO(z.read(name)), "r") as f:
        return np.asarray(f["dataset"])


def fetch_scene(scene, cams, cam_info, out):
    K, Rimg, mpu = cam_info
    s = requests.Session()
    msgs = []
    try:
        z = zipfile.ZipFile(io.BufferedReader(HTTPFile(f"{URL}/{scene}.zip", s), buffer_size=1 << 20))
        names = set(z.namelist())
    except Exception as e:  # noqa: BLE001
        return scene, f"skip ({e!r})"
    Ki = np.linalg.inv(K)
    v, u = np.mgrid[0:H0, 0:W0]
    rn = np.linalg.norm(np.einsum("ij,hwj->hwi", Ki, np.stack([u, v, np.ones_like(u)], -1).astype(np.float64)), axis=-1)
    F = np.diag([1.0, -1, -1])
    for cam, frames in sorted(cams.items()):
        d = os.path.join(out, f"{scene}_{cam}")
        if os.path.exists(os.path.join(d, "DONE")):
            msgs.append(f"{cam} exists")
            continue
        try:
            pos = h5(z, f"{scene}/_detail/{cam}/camera_keyframe_positions.hdf5") * mpu
            ori = h5(z, f"{scene}/_detail/{cam}/camera_keyframe_orientations.hdf5")
            os.makedirs(d, exist_ok=True)
            fr, Es, splits = [], [], []
            for fid, split in sorted(frames):
                jn = f"{scene}/images/scene_{cam}_final_preview/frame.{fid:04d}.tonemap.jpg"
                dn = f"{scene}/images/scene_{cam}_geometry_hdf5/frame.{fid:04d}.depth_meters.hdf5"
                if jn not in names or dn not in names or fid >= len(pos):
                    continue
                dist = h5(z, dn).astype(np.float64)
                zc = dist / rn  # planar depth of the effective camera (the distance to the centre is rotation invariant)
                b = zc.reshape(H0 // 2, 2, W0 // 2, 2)
                mn, mx = np.nanmin(b, axis=(1, 3)), np.nanmax(b, axis=(1, 3))
                dh = np.nanmean(b, axis=(1, 3))
                bad = ~np.isfinite(b).all(axis=(1, 3)) | ~((mx - mn) <= 0.01 * mn) | ~(dh > 0) | (dh > 65.0)
                dh = np.where(bad, 0, np.round(dh * 1000)).astype(np.uint16)
                name = f"{fid:04d}"
                open(os.path.join(d, f"{name}.jpg"), "wb").write(z.read(jn))
                Image.fromarray(dh).save(os.path.join(d, f"{name}_depth.png"))
                Rcw = Rimg @ F @ ori[fid].T  # world -> effective OpenCV camera
                Es.append(np.concatenate([Rcw, (-Rcw @ pos[fid])[:, None]], 1))
                fr.append(name)
                splits.append(split)
            if len(fr) < 8:
                msgs.append(f"{cam} skip ({len(fr)} frames)")
                continue
            np.savez(os.path.join(d, "meta.npz"), frames=np.array(fr), K=np.tile(K, (len(fr), 1, 1)), E=np.stack(Es),
                     image_hw=np.array([H0, W0]), source="hypersim", split=splits[0])
            open(os.path.join(d, "DONE"), "w").write(f"{len(fr)}\n")
            msgs.append(f"{cam} {len(fr)} frames ({splits[0]})")
        except Exception as e:  # noqa: BLE001
            msgs.append(f"{cam} failed ({e!r})")
    return scene, ", ".join(msgs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--meta", default="workspace/distill/hypersim")
    ap.add_argument("--n", type=int, default=0, help="scenes (0 = all usable)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--check", action="store_true", help="fetch the first scene only and check it")
    a = ap.parse_args()
    cams = cameras(a.meta)
    fl = frame_lists(a.meta)
    scenes = sorted({s for s, _ in fl if s in cams})
    random.Random(a.seed).shuffle(scenes)
    if a.check:
        scenes = scenes[:1]
    elif a.n:
        scenes = scenes[: a.n]
    print(f"[hypersim] {len(scenes)} scenes, {sum(1 for s, _ in fl if s in set(scenes))} trajectories", flush=True)
    os.makedirs(a.out, exist_ok=True)
    jobs = [(s, {c: fl[(s2, c)] for s2, c in fl if s2 == s}) for s in scenes]
    with cf.ThreadPoolExecutor(a.workers) as ex:
        for k, (scene, msg) in enumerate(ex.map(lambda j: fetch_scene(j[0], j[1], cams[j[0]], a.out), jobs)):
            print(f"[{k + 1}/{len(jobs)}] {scene}: {msg}", flush=True)
    if a.check:
        for c in sorted(jobs[0][1]):
            d = os.path.join(a.out, f"{jobs[0][0]}_{c}")
            if os.path.exists(os.path.join(d, "DONE")):
                print(f"[check] {d}")
                check(d)


if __name__ == "__main__":
    main()
