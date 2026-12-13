"""Multi-model initialisation of the photometric TTO: average the cameras of several feed-forward models (aligned to a base model's frame), keep the base model's depth, run the TTO.

Usage: .venv/bin/python scripts/ensemble_init.py <out.jsonl> [subset=dev|heldout] [datasets=...] [seed=0] [singles=S16,V12,L,G] [ens=S16+L,S16+V12] [anchors=S16:G:16] [save=<dir>]
  (lists replace the defaults; `anchors=` empty switches the anchor method off; held-out scenes have no saved Solv3R prediction, S16 is then computed live with the camera-head decode;
  a trailing * on an ensemble (S16+L*) also fuses the depth maps (aligned to the base by the camera Sim3 scale and a median ratio per frame, averaged in log space);
  save=<dir> writes the TTO outputs of every single / ensemble to <dir>/<tag>_tto in the layout of a run_bench.py work dir, to be scored with eval_tto.py for the reconstruction F1)
Members (saved benchmark predictions on tum2, workspace/evaluation/<name> or workspace/time5090/<name>): S16 = Solv3R C = 16 (the base: its depth, confidence and image size are used), S8 = Solv3R C = 8,
V12 = DéjàView K = 12, V8 = DéjàView K = 8, L = DA3-LARGE-1.1, G = DA3-GIANT-1.1, B = DA3-BASE, S = DA3-SMALL.

Alignment of a member to the base: rotation R from the camera orientations (Kabsch over the 3x3 camera-to-world rotations), then scale s and translation t from the camera centres by least
squares (dst ~ s R src + t); the members' camera-to-world rotations become R @ R_m, centres s R c + t. The ensemble is the chordal mean of the rotations, the mean of the centres, and
the mean intrinsics (rescaled to the base image size). Second method `anchor` (ANCHORS): the cheap base's trajectory corrected with K evenly spaced cameras of a big model (G / L), the big model's saved full-scene predictions at the keyframes are used (an
optimistic stand-in for running the big model on the K keyframes only), spread to all frames by inverse-distance weights; the base's depth and intrinsics are kept, then the TTO.
Per scene it stores pose AUC@3 / AUC@30 of the start and after the photometric TTO (T = 25, defaults) for single members (their own
depth) and for each ensemble (the base's depth, the ensemble cameras), and the forward seconds of the members are in `time5090.json` (summed in the analysis).
"""

import json
import os
import shutil
import sys

import numpy as np
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import run_tto_pba as pba
from depth_anything_3.bench.utils import compute_pose
from depth_anything_3.utils.geometry import as_homogeneous

DIRS = {"S16": "workspace/time5090/solv3r_C16", "S8": "workspace/time5090/solv3r_C8", "V12": "workspace/evaluation/dvlt", "V8": "workspace/evaluation/dvlt_K8",
        "L": "workspace/evaluation/DA3-LARGE-1.1", "G": "workspace/evaluation/DA3-GIANT-1.1", "B": "workspace/evaluation/DA3-BASE", "S": "workspace/evaluation/DA3-SMALL"}
SINGLES = ["S16", "V12", "L", "G", "B"]
ANCHORS = [("S8", "G", 8), ("S8", "G", 16), ("S16", "G", 16), ("S8", "L", 16), ("V8", "G", 16), ("S8", "G", 24)]  # (cheap base, big model, number of keyframes)
ENSEMBLES = [("S16", "V12"), ("S16", "L"), ("S16", "G"), ("S16", "V12", "L"), ("S16", "V12", "G"), ("S16", "V12", "L", "G"), ("S8", "V8"), ("S8", "V8", "S")]
DEFAULTS = {"subset": "dev", "datasets": "hiroom,7scenes,scannetpp,dtu64,eth3d", "seed": 0, "singles": ",".join(SINGLES), "ens": ",".join("+".join(e) for e in ENSEMBLES),
            "anchors": ",".join(f"{b}:{g}:{k}" for b, g, k in ANCHORS), "save": "", "wfile": "workspace/study/ens_weights.json", "scenes": ""}


def cam(pred):
    """Camera-to-world rotations [S,3,3] and centres [S,3] of a prediction (extrinsics are world-to-camera 3x4)."""
    c2w = np.linalg.inv(as_homogeneous(pred["extrinsics"].astype(np.float64)))
    return c2w[:, :3, :3], c2w[:, :3, 3]


def kabsch(Rm, Rb):
    """Rotation R minimising sum ||R Rm_i - Rb_i||_F."""
    M = np.einsum("nij,nkj->ik", Rb, Rm)
    U, _, Vt = np.linalg.svd(M)
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    return U @ D @ Vt


def align(member, base):
    """Member cameras in the base frame: (rotations, centres)."""
    Rm, cm = cam(member)
    Rb, cb = cam(base)
    R = kabsch(Rm, Rb)
    src = (R @ (cm - cm.mean(0)).T).T
    dst = cb - cb.mean(0)
    s = float((dst * src).sum() / max((src * src).sum(), 1e-12))
    t = cb.mean(0) - s * (R @ cm.mean(0))
    return np.einsum("ij,njk->nik", R, Rm), s * (R @ cm.T).T + t


def align_scale(member, base):
    """The scale s of the Sim3 that align() applies (member lengths times s = base lengths)."""
    Rm, cm = cam(member)
    Rb, cb = cam(base)
    R = kabsch(Rm, Rb)
    src = (R @ (cm - cm.mean(0)).T).T
    dst = cb - cb.mean(0)
    return float((dst * src).sum() / max((src * src).sum(), 1e-12))


def fuse_depth(preds, names):
    """Depth of the ensemble: the members' depth maps in the base's scale (Sim3 scale of the camera alignment, then one median ratio per frame to the base depth), averaged in log space.
    Members with another depth resolution than the base are left out."""
    base = preds[names[0]]
    logs = [np.log(np.clip(base["depth"], 1e-6, None))]
    for n in names[1:]:
        d = preds[n]["depth"]
        if d.shape != base["depth"].shape:
            continue
        d = d * align_scale(preds[n], base)
        ratio = np.array([np.median(base["depth"][i] / np.clip(d[i], 1e-6, None)) for i in range(len(d))])[:, None, None]
        logs.append(np.log(np.clip(d * ratio, 1e-6, None)))
    return np.exp(np.mean(logs, 0)).astype(np.float32)


def chordal_mean(Rs, w=None):
    out = []
    for stack in zip(*Rs):
        U, _, Vt = np.linalg.svd(np.average(stack, axis=0, weights=w))
        out.append(U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt)
    return np.stack(out)


def ensemble(preds, names, fuse=False, weights=None):
    """weights: optional dict model -> weight for the camera average (rotations by the weighted chordal mean, centres and intrinsics by the weighted mean); None = equal weights."""
    base = preds[names[0]]
    w = None if weights is None else [weights[n] for n in names]
    aligned = [cam(base)] + [align(preds[n], base) for n in names[1:]]
    R = chordal_mean([a[0] for a in aligned], w)
    c = np.average([a[1] for a in aligned], axis=0, weights=w)
    c2w = np.tile(np.eye(4), (len(c), 1, 1))
    c2w[:, :3, :3], c2w[:, :3, 3] = R, c
    ext = np.linalg.inv(c2w)[:, :3].astype(np.float32)
    Hb, Wb = base["depth"].shape[1:]
    Ks = []
    for n in names:
        K = preds[n]["intrinsics"].astype(np.float64).copy()
        dh, dw = preds[n]["depth"].shape[1:]
        K[:, 0] *= Wb / dw
        K[:, 1] *= Hb / dh
        Ks.append(K)
    out = {**base, "extrinsics": ext, "intrinsics": np.average(Ks, axis=0, weights=w).astype(np.float32)}
    if fuse:
        out["depth"] = fuse_depth(preds, names)
    return out


def anchor(base, big, kidx, k=3):
    """Correct the trajectory of a cheap model with a few accurate cameras of a big model: align `big` to `base` with the keyframes `kidx` only (Sim3), take the rotation / centre residual at the
    keyframes and spread it to every frame by inverse-distance weights over the k nearest keyframes in the base's camera-centre space (exact at the keyframes). The base's depth and intrinsics are kept."""
    Rb, cb = cam(base)
    Rm, cm = cam(big)
    R = kabsch(Rm[kidx], Rb[kidx])
    src = (R @ (cm[kidx] - cm[kidx].mean(0)).T).T
    dst = cb[kidx] - cb[kidx].mean(0)
    s = float((dst * src).sum() / max((src * src).sum(), 1e-12))
    t = cb[kidx].mean(0) - s * (R @ cm[kidx].mean(0))
    Rbig, cbig = np.einsum("ij,njk->nik", R, Rm), s * (R @ cm.T).T + t
    Rres = np.einsum("nij,nkj->nik", Rbig[kidx], Rb[kidx])  # Rbig_k = Rres_k Rbase_k
    off = cbig[kidx] - cb[kidx]
    Rn, cn = np.empty_like(Rb), np.empty_like(cb)
    for i in range(len(cb)):
        d = np.linalg.norm(cb[kidx] - cb[i], axis=1)
        nn = np.argsort(d)[: min(k, len(kidx))]
        w = 1.0 / (d[nn] + 1e-6 * (d.max() + 1e-12))
        w /= w.sum()
        U, _, Vt = np.linalg.svd(np.tensordot(w, Rres[nn], 1))
        Rn[i] = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt @ Rb[i]
        cn[i] = cb[i] + w @ off[nn]
    c2w = np.tile(np.eye(4), (len(cb), 1, 1))
    c2w[:, :3, :3], c2w[:, :3, 3] = Rn, cn
    return {**base, "extrinsics": np.linalg.inv(c2w)[:, :3].astype(np.float32)}


def live_solv3r(model, files, calls=16):
    """Solv3R C = `calls` on the scene images (camera-head decode of scripts/solv3r_latent_study.py), for scenes without a saved benchmark prediction (held-out)."""
    from solv3r import load_images
    from solv3r_latent_study import decode_np
    images = load_images([str(f) for f in files])
    ctx = model.encode(images)
    return decode_np(model, model.solve(ctx, calls=calls), ctx)


def save_pred(root, tag, dataset, scene, pred, meta):
    exports = os.path.join(root, f"{tag}_tto", "model_results", dataset, scene, "unposed", "exports")
    os.makedirs(os.path.join(exports, "mini_npz"), exist_ok=True)
    np.savez(os.path.join(exports, "mini_npz", "results.npz"), **{k: pred[k] for k in ("depth", "conf", "extrinsics", "intrinsics")})
    shutil.copy(meta, os.path.join(exports, "gt_meta.npz"))


def score(pred, gt_ext):
    m = compute_pose(torch.from_numpy(as_homogeneous(pred["extrinsics"])), gt_ext)
    return {"auc03": float(m["auc03"]), "auc30": float(m["auc30"])}


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    out_path = sys.argv[1]
    cfg = dict(DEFAULTS)
    for a in sys.argv[2:]:
        k, _, v = a.partition("=")
        cfg[k] = type(DEFAULTS[k])(v)
    sys.stdout.reconfigure(line_buffering=True)
    os.chdir(REPO_ROOT)
    device = torch.device("cuda")
    pcfg = pba.parse_overrides(["iters=25", f"seed={cfg['seed']}"])
    singles = [x for x in cfg["singles"].split(",") if x]
    ensembles = [tuple(x.split("+")) for x in cfg["ens"].split(",") if x]  # a trailing '*' (S16+L*) also fuses the depths
    anchors = [(x.split(":")[0], x.split(":")[1], int(x.split(":")[2])) for x in cfg["anchors"].split(",") if x]
    s3 = None
    done = set()
    if os.path.exists(out_path):
        done = {(r["dataset"], r["scene"]) for r in map(json.loads, open(out_path))}
    for dataset in cfg["datasets"].split(","):
        data_dir = os.path.join("workspace/evaluation/dvlt", "model_results", dataset)  # the full scene list (the Solv3R run only has the dev scenes)
        scenes = sorted(os.path.dirname(p) for p, _, _ in os.walk(data_dir) if os.path.basename(p) == "unposed")
        n = pba.DEV[dataset]
        scenes = scenes[:n] if cfg["subset"] == "dev" else scenes[n:]
        for scene_dir in scenes:
            scene = os.path.relpath(scene_dir, data_dir)
            if (dataset, scene) in done or (cfg["scenes"] and scene not in cfg["scenes"].split(",")):
                continue
            rel = os.path.join("model_results", dataset, scene, "unposed", "exports")
            gt = dict(np.load(os.path.join("workspace/evaluation/dvlt", rel, "gt_meta.npz"), allow_pickle=True))
            gt_ext = torch.from_numpy(as_homogeneous(gt["extrinsics"]))
            files = gt["image_files"]
            preds = {}
            for name, d in DIRS.items():
                p = os.path.join(d, rel, "mini_npz", "results.npz")
                if os.path.exists(p):
                    q = dict(np.load(p))
                    if q["extrinsics"].shape[0] == len(files):
                        preds[name] = q
            if "S16" not in preds:  # held-out scenes: the Solv3R base is computed live
                if s3 is None:
                    sys.path.insert(0, os.path.join(REPO_ROOT, "third_party", "solv3r"))
                    from solv3r import Solv3R
                    s3 = Solv3R.from_pretrained(device=device)
                preds["S16"] = live_solv3r(s3, files)
            row = {"dataset": dataset, "scene": scene, "S": len(files), "members": sorted(preds), "single": {}, "ens": {}, "anchor": {}}
            try:
                meta = os.path.join("workspace/evaluation/dvlt", rel, "gt_meta.npz")
                for name in singles:
                    if name in preds:
                        o, _, _ = pba.refine_scene(files, preds[name], pcfg, device)
                        torch.cuda.empty_cache()
                        row["single"][name] = {"start": score(preds[name], gt_ext), "tto": score(o, gt_ext)}
                        if cfg["save"]:
                            save_pred(cfg["save"], name, dataset, scene, {**o, "conf": preds[name]["conf"]}, meta)
                for names in ensembles:
                    fuse = "*" in names[-1]
                    weighted = "~" in names[-1]  # S16+L~: the weights of scripts/ensemble_weights.py (estimated on the dev scenes) instead of equal weights
                    members = tuple(n.rstrip("*~") for n in names)
                    if all(n in preds for n in members):
                        wts = json.load(open(cfg["wfile"]))["+".join(members)]["weights"] if weighted else None
                        e = ensemble(preds, members, fuse=fuse, weights=wts)
                        o, _, _ = pba.refine_scene(files, e, pcfg, device)
                        torch.cuda.empty_cache()
                        key = "+".join(members) + ("*" if fuse else "") + ("~" if weighted else "")
                        row["ens"][key] = {"start": score(e, gt_ext), "tto": score(o, gt_ext)}
                        if cfg["save"]:
                            save_pred(cfg["save"], key.replace("+", "_").replace("*", "D").replace("~", "W"), dataset, scene, {**o, "conf": e["conf"]}, meta)
                for b, g, K in anchors:
                    if b in preds and g in preds and len(files) > K:
                        kidx = np.unique(np.linspace(0, len(files) - 1, K).round().astype(int))
                        e = anchor(preds[b], preds[g], kidx)
                        o, _, _ = pba.refine_scene(files, e, pcfg, device)
                        torch.cuda.empty_cache()
                        row["anchor"][f"{b}<-{g}@{K}"] = {"start": score(e, gt_ext), "tto": score(o, gt_ext)}
            except torch.cuda.OutOfMemoryError as e:
                print(f"[ens] {dataset} {scene} FAILED: {e!r}"[:200])
                torch.cuda.empty_cache()
                continue
            with open(out_path, "a") as f:
                f.write(json.dumps(row) + "\n")
            a = lambda d: f"{100 * d['start']['auc03']:.1f}>{100 * d['tto']['auc03']:.1f}"
            print(f"[ens] {dataset} {scene} S={len(files)}: " + " ".join(f"{k} {a(v)}" for k, v in {**row['single'], **row['ens'], **row['anchor']}.items()))


if __name__ == "__main__":
    main()
