"""Log for an early-stopping rule of Solv3R: per scene, 100 calls from the start state, and after every call the signals and the pose error.

Usage: .venv/bin/python scripts/solv3r_stop_log.py <scene source work dir> <out.jsonl> [calls=100] [datasets=hiroom,dtu64,eth3d,7scenes,scannetpp] [scenes=a,b]
  (scene source: a benchmark run that has gt_meta.npz of ALL scenes, e.g. workspace/evaluation/dvlt)

One line per scene: `dev` (one of the 22 dev scenes), and per call k = 1..calls
  res      relative state change |T(z_k) - z_k| / |z_k|  (what Solv3R.residual() returns; the state itself is the one after call k)
  cam_rot  mean / max over the views of the change (degrees) of the rotation relative to view 0 between the camera decodes after call k - 1 and k (gauge free)
  cam_f    mean relative change of the focal length between the same decodes
  auc03, auc30   pose AUC of the camera head after call k;  err   mean over view pairs of the relative-rotation error to the GT (degrees)
  feats    mean over views of the mean state token and of token 0, at the calls in KS (inputs of the learned head)
  t_call, t_cam   seconds per call and per camera decode (mean of the scene)
Dev scenes first, then the others, so a partial log is already useful. Resumable.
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
from depth_anything_3.bench.utils import compute_pose
from depth_anything_3.utils.geometry import as_homogeneous
from solv3r import Solv3R, load_images
from solv3r.model import autocast
from solv3r.network.cameras import pose_enc_to_extri_intri

KS = [2, 3, 4, 6, 8, 10, 12, 16, 20, 24, 32, 48, 64, 100]
DEFAULTS = {"calls": 100, "datasets": "hiroom,dtu64,eth3d,7scenes,scannetpp", "scenes": ""}


def decode_cams(model, z, ctx):
    with torch.no_grad(), autocast():
        enc = model.net.decode_cameras(z, ctx.pos)
    c2w, K = pose_enc_to_extri_intri(enc[None].float(), (ctx.H, ctx.W))
    ext = np.linalg.inv(as_homogeneous(c2w[0].cpu().numpy()))[:, :3]
    return ext, K[0, :, 0, 0].cpu().numpy()


def rel_rot(ext):
    R = ext[:, :3, :3]
    return np.einsum("iab,cb->iac", R, R[0])  # R_i R_0^T


def angle(M):
    return np.degrees(np.arccos(np.clip((np.trace(M, axis1=-2, axis2=-1) - 1) / 2, -1, 1)))


def pair_err(ext, gt_ext):
    Rp, Rg = ext[:, :3, :3], gt_ext[:, :3, :3]
    Mp = np.einsum("iab,jcb->ijac", Rp, Rp)
    Mg = np.einsum("iab,jcb->ijac", Rg, Rg)
    tr = (Mp * Mg).sum((-1, -2))  # trace(Mp Mg^T)
    a = np.degrees(np.arccos(np.clip((tr - 1) / 2, -1, 1)))
    return float(a[np.triu_indices(len(Rp), 1)].mean())


def pooled(z, S):
    z = z.float().reshape(S, -1, z.shape[-1])
    return z.mean(1).mean(0).cpu().numpy().astype(np.float16).tolist(), z[:, 0].mean(0).cpu().numpy().astype(np.float16).tolist()


def run_scene(model, gt, calls, device):
    images = load_images([str(f) for f in gt["image_files"]])
    S = images.shape[0]
    ctx = model.encode(images)
    z = model.start(ctx).float()
    gt_ext = gt["extrinsics"]
    gt_t = torch.from_numpy(as_homogeneous(gt_ext))
    log = {k: [] for k in ("res", "cam_rot_mean", "cam_rot_max", "cam_f", "auc03", "auc30", "err")}
    feats, t_call, t_cam = {}, [], []
    prev_rel, prev_f = None, None
    for k in range(1, calls + 1):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad(), autocast():
            zn = model.step(z, ctx).float()
        torch.cuda.synchronize()
        t_call.append(time.perf_counter() - t0)
        z_prev, z = z, zn
        log["res"].append(float((z - z_prev).norm() / z_prev.norm().clamp_min(1e-9)))  # change made by call k
        t0 = time.perf_counter()
        ext, f = decode_cams(model, z, ctx)
        t_cam.append(time.perf_counter() - t0)
        rel = rel_rot(ext)
        if prev_rel is None:
            log["cam_rot_mean"].append(None); log["cam_rot_max"].append(None); log["cam_f"].append(None)
        else:
            a = angle(np.einsum("iab,icb->iac", rel, prev_rel))
            log["cam_rot_mean"].append(float(a.mean())); log["cam_rot_max"].append(float(a.max()))
            log["cam_f"].append(float(np.abs(f / prev_f - 1).mean()))
        prev_rel, prev_f = rel, f
        m = compute_pose(torch.from_numpy(as_homogeneous(ext)), gt_t)
        log["auc03"].append(float(m["auc03"])); log["auc30"].append(float(m["auc30"]))
        log["err"].append(pair_err(ext, gt_ext))
        if k in KS:
            feats[str(k)] = pooled(z, S)
    return {**log, "feats": feats, "t_call": float(np.mean(t_call)), "t_cam": float(np.mean(t_cam)), "views": int(S)}


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    src, out_path = sys.argv[1], sys.argv[2]
    cfg = dict(DEFAULTS)
    for a in sys.argv[3:]:
        k, _, v = a.partition("=")
        cfg[k] = type(DEFAULTS[k])(v)
    sys.stdout.reconfigure(line_buffering=True)
    os.chdir(REPO_ROOT)
    device = torch.device("cuda")
    model = Solv3R.from_pretrained(device=device)
    done = set()
    if os.path.exists(out_path):
        done = {(json.loads(l)["dataset"], json.loads(l)["scene"]) for l in open(out_path)}
    todo = []
    for dataset in cfg["datasets"].split(","):
        data_dir = os.path.join(src, "model_results", dataset)
        scenes = sorted(os.path.dirname(p) for p, _, _ in os.walk(data_dir) if os.path.basename(p) == "unposed")
        todo += [(dataset, d, os.path.relpath(d, data_dir), i < pba.DEV[dataset]) for i, d in enumerate(scenes)]
    todo.sort(key=lambda t: not t[3])  # dev scenes first
    for dataset, scene_dir, scene, dev in todo:
        if (cfg["scenes"] and scene not in cfg["scenes"].split(",")) or (dataset, scene) in done:
            continue
        gt = dict(np.load(os.path.join(scene_dir, "unposed", "exports", "gt_meta.npz"), allow_pickle=True))
        try:
            row = run_scene(model, gt, cfg["calls"], device)
        except torch.cuda.OutOfMemoryError as e:
            print(f"[stop] {dataset} {scene} FAILED: {e!r}"[:200])
            torch.cuda.empty_cache()
            continue
        with open(out_path, "a") as f:
            f.write(json.dumps({"dataset": dataset, "scene": scene, "dev": dev, **row}) + "\n")
        print(f"[stop] {dataset} {scene} dev={dev} ({row['views']} views): auc03 k8 {100 * row['auc03'][7]:.0f} k16 {100 * row['auc03'][15]:.0f} k100 {100 * row['auc03'][-1]:.0f}  res k16 {row['res'][15]:.4f}", flush=True)


if __name__ == "__main__":
    main()
