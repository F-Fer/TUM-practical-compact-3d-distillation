"""Match-quality benchmark of the GMR refiners, without any BA: how far does a refiner pull geometric warps to the true
correspondences, and does its overlap confidence keep only what it captured?

    .venv/bin/python scripts/gmr_eval.py <out.json> [key=value ...]

For every state in `states` (saved predictions: a feed-forward model's raw output or a TTO run) and every scene of
`subset` of `datasets` (those with GT depth: HiRoom, ScanNet++, ETH3D), `src_frames` evenly spaced source frames are
warped into their `nbr` covisible neighbours by the state's geometry (as scripts/gmr_ba.py: same neighbour selection,
confident source pixels, stage schedule), the refiners correct the warp, and `pts` source pixels per source frame are
compared with the correspondence of the GT depth + cameras (scripts/gmr_ba.gt_correspondence). Errors are in px at the
prediction resolution. Per state and dataset, and binned by the initial (geometric) error:
  share     fraction of the GT-visible matches in the bin
  med       median error after refinement
  lt2       fraction below 2 px after refinement
  keep      fraction kept (overlap confidence > vis_thresh and inside the image)
  kept_lt2  fraction below 2 px among the kept
Scalars: captured = kept and < 2 px (of all GT-visible), false_keep = > 4 px (of the kept), keep_invis = kept among
source pixels whose GT says they are not visible in the neighbour (occluded or outside), init_lt2 = geometric warp
already < 2 px. The pairs depend only on the state and the seed, so two refiners are compared on identical pairs.
knowledge/ideas/guided-match-refinement.md.
"""

import json
import os
import sys
import time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import cv2
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gmr_ba as gb  # noqa: E402
import run_tto_pba as rp  # noqa: E402
import sba_fast as sf  # noqa: E402
from lpba_depth_oracle import try_gt  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
T = "workspace/tto"
DEFAULTS = {
    # label=dir pairs; dir holds model_results/<dataset>/<scene>/unposed/exports/{mini_npz/results.npz,gt_meta.npz}
    "states": f"S_raw=workspace/evaluation/DA3-SMALL,S_bp=workspace/tto/DA3-SMALL/bp25,B_raw=workspace/evaluation/DA3-BASE,"
              f"L_raw=workspace/evaluation/DA3-LARGE-1.1,D_raw=workspace/evaluation/dvlt",
    "datasets": "hiroom,scannetpp,eth3d",
    "subset": "dev",  # dev | held-out | all
    "src_frames": 8,  # source frames per scene (evenly spaced)
    "nbr": 10,
    "nbr_mode": "spread",
    "pts": 2048,  # source pixels per source frame
    "res": "384x512",
    "stages": "4@2,4,4,2,1",
    "refiner_ckpt": "",  # empty: RoMa v2's weights
    "vis_thresh": 0.5,
    "occ": 0.1,
    "logit0": 2.0,
    "amp": 1,
    "seed": 0,
    "swap": "",  # gtcam: the state's cameras replaced by the GT (translations in the state's depth scale) / gtdepth: its
    # depth replaced by the GT depth (in the state's scale, its own depth where the GT has none): which part of the
    # initial error comes from the cameras and which from the depth
    "affine": 0,  # 1: also the initial error left after one affine displacement field per pair (least squares on the
    # GT-visible points): how much of it a smooth per-pair correction could remove
}
EDGES = [0, 1, 2, 4, 8, 16, 32, 64, 1e9]


def bin_table(e0, e1, keep):
    rows = []
    for a, b in zip(EDGES[:-1], EDGES[1:]):
        mk = (e0 >= a) & (e0 < b)
        n = int(mk.sum())
        kept = mk & keep
        rows.append(dict(lo=a, hi=b, n=n, share=n / max(len(e0), 1),
                         med=float(np.median(e1[mk])) if n else float("nan"),
                         lt2=float((e1[mk] < 2).mean()) if n else float("nan"),
                         keep=float(keep[mk].mean()) if n else float("nan"),
                         kept_lt2=float((e1[kept] < 2).mean()) if kept.any() else float("nan")))
    return rows


def summary(e0, e1, keep, kinv):
    return dict(n=int(len(e0)), captured=float((keep & (e1 < 2)).mean()) if len(e0) else float("nan"),
                false_keep=float((e1[keep] > 4).mean()) if keep.any() else float("nan"),
                keep_invis=float(kinv.mean()) if len(kinv) else float("nan"),
                init_lt2=float((e0 < 2).mean()) if len(e0) else float("nan"),
                lt2=float((e1 < 2).mean()) if len(e0) else float("nan"))


@torch.inference_mode()
def eval_scene(m, files, gtm, preds, cfg):
    """preds: {label: results.npz dict}. Returns {label: {e0, e1, keep, kinv[, e0aff]}} (numpy arrays over the
    GT-visible matches; kinv over the GT-invisible ones)."""
    dev = "cuda"
    Hl, Wl = (int(x) for x in cfg["res"].split("x"))
    stages = gb.parse_stages(cfg["stages"])
    N, H, W = next(iter(preds.values()))["depth"].shape
    gdep = try_gt(files, H, W)
    if gdep is None:
        return None
    h0, w0 = cv2.imread(str(files[0])).shape[:2]
    gK = gtm["intrinsics"].astype(np.float64).copy()
    gK[:, 0] *= W / w0
    gK[:, 1] *= H / h0
    gE = gtm["extrinsics"].astype(np.float64)
    gtt = (torch.from_numpy(gdep).float().to(dev), torch.from_numpy(gE[:, :3, :3]).float().to(dev),
           torch.from_numpy(gE[:, :3, 3]).float().to(dev), torch.from_numpy(gK).float().to(dev))
    imgs = sf.load_images(files, H, W)
    lr = F.interpolate(imgs.to(dev), size=(Hl, Wl), mode="bicubic", align_corners=False, antialias=True).clamp(0, 1)
    feats = {}
    for k in sorted({k for s, k in stages if s}):  # (0, 0) = the affine snap, no features
        lk = lr if k == 1 else F.interpolate(lr, size=(Hl // k, Wl // k), mode="bicubic", align_corners=False, antialias=True).clamp(0, 1)
        need = {4 if s == 8 else s for s, kk in stages if kk == k}  # the wide refiner (8) reads the 1/4 features
        fk = {}
        for a in range(0, N, 8):
            for s_, x in m.refiner_features(lk[a : a + 8]).items():
                if s_ in need:
                    if s_ not in fk:
                        fk[s_] = torch.empty((N, *x.shape[1:]), dtype=x.dtype, device=dev)
                    fk[s_][a : a + 8] = x
        feats[k] = fk
    del lr
    if getattr(m, "ff", None) is not None:  # the feed-forward model's maps for refiner 4 (gmr_ffeat.py)
        import gmr_ffeat

        gmr_ffeat.combine(feats, gmr_ffeat.scene_ff(m, imgs)[0], m.ff_mode, Hl, Wl)
    srcs = np.unique(np.linspace(0, N - 1, min(cfg["src_frames"], N)).round().astype(int))
    out = {}
    for lab, pred in preds.items():
        g = torch.Generator(device=dev).manual_seed(cfg["seed"])
        dep = torch.from_numpy(pred["depth"].astype(np.float32)).to(dev)
        E = torch.from_numpy(pred["extrinsics"][:, :3].astype(np.float32)).to(dev)
        R, t = E[:, :, :3], E[:, :, 3]
        K = torch.from_numpy(pred["intrinsics"].astype(np.float32)).to(dev)
        conf = torch.from_numpy(pred["conf"].astype(np.float32)).to(dev)
        if cfg["swap"]:
            gd_t = gtt[0]
            ok = (gd_t > 0) & (dep > 0)
            sc = float((dep[ok] / gd_t[ok]).median())  # the state's depth scale relative to the GT
            if cfg["swap"] == "gtcam":
                R, t, K = gtt[1].clone(), gtt[2] * sc, gtt[3].clone()
            elif cfg["swap"] == "gtdepth":
                dep = torch.where(gd_t > 0, gd_t * sc, dep)
        thr = float(torch.quantile(conf.flatten()[:: max(1, conf.numel() // 100000)], 0.1))
        nb = rp.select_neighbors(dep, R, t, K, cfg["nbr"], 0.05, mode=cfg["nbr_mode"])
        acc = []
        for i in srcs:
            js = nb[i]
            js = js[js != i]
            B = len(js)
            warp0, warp, confd = gb.refine_warp(m, feats, dep, R, t, K, int(i), js, stages, cfg, Hl, Wl)
            hs, ws = warp.shape[1:3]
            c = F.interpolate(conf[i][None, None], size=(hs, ws), mode="bilinear", align_corners=False)[0, 0]
            idx = torch.nonzero((c > thr).flatten())[:, 0]
            idx = idx[torch.randperm(len(idx), device=dev, generator=g)[: cfg["pts"]]]
            gg = gb.norm_grid(hs, ws, dev).reshape(-1, 2)[idx]
            su = torch.stack([(gg[:, 0] + 1) / 2 * W - 0.5, (gg[:, 1] + 1) / 2 * H - 0.5], -1)
            tw = warp.reshape(B, -1, 2)[:, idx]
            tu = torch.stack([(tw[..., 0] + 1) / 2 * W - 0.5, (tw[..., 1] + 1) / 2 * H - 0.5], -1)
            ov = confd[..., 0].sigmoid().reshape(B, -1)[:, idx]
            inside = (tu[..., 0] >= 0) & (tu[..., 0] <= W - 1) & (tu[..., 1] >= 0) & (tu[..., 1] <= H - 1)
            keep = (ov > cfg["vis_thresh"]) & inside
            w0 = F.interpolate(warp0.permute(0, 3, 1, 2), size=(hs, ws), mode="bilinear", align_corners=False).permute(0, 2, 3, 1).reshape(B, -1, 2)[:, idx]
            t0 = torch.stack([(w0[..., 0] + 1) / 2 * W - 0.5, (w0[..., 1] + 1) / 2 * H - 0.5], -1)
            tg, vis, known = gb.gt_correspondence(*gtt, int(i), js, su)
            inv = known[None] & ~vis
            r = dict(e0=(t0 - tg).norm(dim=-1)[vis], e1=(tu - tg).norm(dim=-1)[vis], keep=keep[vis], kinv=keep[inv])
            if cfg["affine"]:
                A = torch.cat([su / torch.tensor([W, H], device=dev), torch.ones_like(su[:, :1])], 1).double()  # [P, 3]
                ea = torch.zeros_like(r["e0"])
                pos, off = [], 0
                for b in range(B):
                    vb = vis[b]
                    n = int(vb.sum())
                    if n >= 12:
                        dlt = (tg[b] - t0[b])[vb].double()
                        X = torch.linalg.lstsq(A[vb], dlt).solution
                        ea[off:off + n] = (dlt - A[vb] @ X).norm(dim=-1).float()
                    else:
                        ea[off:off + n] = r["e0"][off:off + n]
                    off += n
                r["e0aff"] = ea
            acc.append({k: v.cpu() for k, v in r.items()})
        out[lab] = {k: torch.cat([a[k] for a in acc]).numpy() for k in acc[0]}
    return out


def run(m, cfg, log=print):
    """The benchmark with the refiners of model m (scripts/gmr_ba.refiner_model); returns the report dict."""
    states = dict(s.split("=", 1) for s in cfg["states"].split(",") if s)
    first = next(iter(states.values()))
    t0 = time.time()
    res = {}  # label -> dataset -> list of arrays
    for ds in [d for d in cfg["datasets"].split(",") if d]:
        d0 = os.path.join(first, "model_results", ds)
        scenes = sorted(os.path.relpath(os.path.dirname(p), d0) for p, _, _ in os.walk(d0) if os.path.basename(p) == "unposed")
        if cfg["subset"] == "dev":
            scenes = scenes[: gb.DEV[ds]]
        elif cfg["subset"] == "held-out":
            scenes = scenes[gb.DEV[ds]:]
        for scene in scenes:
            ex = os.path.join(d0, scene, "unposed", "exports")
            gtm = dict(np.load(os.path.join(ex, "gt_meta.npz"), allow_pickle=True))
            preds = {}
            for lab, sd in states.items():
                p = os.path.join(sd, "model_results", ds, scene, "unposed", "exports", "mini_npz", "results.npz")
                if os.path.exists(p):
                    preds[lab] = dict(np.load(p))
            r = eval_scene(m, [str(f) for f in gtm["image_files"]], gtm, preds, cfg)
            if r is None:
                log(f"[gmr_eval] {ds} {scene}: no GT depth, skipped")
                continue
            for lab, arrs in r.items():
                res.setdefault(lab, {}).setdefault(ds, []).append(arrs)
            log(f"[gmr_eval] {ds} {scene}: " + " ".join(f"{lab} {summary(a['e0'], a['e1'], a['keep'], a['kinv'])['captured']:.3f}" for lab, a in r.items())
                + f" ({time.time() - t0:.0f} s)")
    report = {"cfg": {k: v for k, v in cfg.items() if not k.startswith("_")}, "states": {}}
    for lab, by_ds in res.items():
        rep = {}
        cat = {ds: {k: np.concatenate([a[k] for a in lst]) for k in lst[0]} for ds, lst in by_ds.items()}
        for ds, c in cat.items():
            rep[ds] = {**summary(c["e0"], c["e1"], c["keep"], c["kinv"]), "bins": bin_table(c["e0"], c["e1"], c["keep"])}
            if "e0aff" in c:
                rep[ds]["bins_affine"] = bin_table(c["e0aff"], c["e1"], c["keep"])  # share = initial error after the fit
        # mean over datasets (each dataset weighs the same, as the benchmark's AUC means)
        rep["mean"] = {k: float(np.mean([rep[ds][k] for ds in cat])) for k in ("captured", "false_keep", "keep_invis", "init_lt2", "lt2")}
        allc = {k: np.concatenate([cat[ds][k] for ds in cat]) for k in next(iter(cat.values()))}
        rep["all_bins"] = bin_table(allc["e0"], allc["e1"], allc["keep"])
        if "e0aff" in allc:
            rep["all_bins_affine"] = bin_table(allc["e0aff"], allc["e1"], allc["keep"])
        report["states"][lab] = rep
    return report


def main():
    outp = sys.argv[1]
    cfg = dict(DEFAULTS)
    for a in sys.argv[2:]:
        k, _, v = a.partition("=")
        if k not in DEFAULTS:
            sys.exit(f"unknown option {k}, expected one of {list(DEFAULTS)}")
        cfg[k] = type(DEFAULTS[k])(v)
    sys.stdout.reconfigure(line_buffering=True)
    os.chdir(REPO)
    torch.manual_seed(cfg["seed"])
    m = gb.refiner_model(cfg["refiner_ckpt"])
    report = run(m, cfg)
    os.makedirs(os.path.dirname(os.path.abspath(outp)), exist_ok=True)
    json.dump(report, open(outp, "w"), indent=1)
    ck = os.path.basename(cfg["refiner_ckpt"]) or "romav2"
    print(f"\n[gmr_eval] {ck}, {cfg['stages']}, {cfg['subset']}: captured / false_keep / keep_invis / init<2 per state (mean over datasets)")
    for lab, rep in report["states"].items():
        mm = rep["mean"]
        per = " ".join(f"{ds} {rep[ds]['captured']:.3f}" for ds in rep if not ds.startswith(("mean", "all_bins")))
        print(f"  {lab:8s} {mm['captured']:.3f} / {mm['false_keep']:.3f} / {mm['keep_invis']:.3f} / {mm['init_lt2']:.3f}   ({per})")
    print("  bins (all datasets pooled): init error | share | med | <2 | keep | kept<2")
    for lab, rep in report["states"].items():
        print(f"  {lab}: " + "  ".join(f"[{b['lo']:g},{b['hi']:g}) {b['share']:.2f} {b['med']:.1f} {b['lt2']:.2f} {b['keep']:.2f} {b['kept_lt2']:.2f}"
                                     for b in rep["all_bins"] if b["n"]))
    if cfg["affine"]:
        print("  initial error after one affine field per pair (share per bin):")
        for lab, rep in report["states"].items():
            print(f"  {lab}: " + "  ".join(f"[{b['lo']:g},{b['hi']:g}) {b['share']:.2f}" for b in rep["all_bins_affine"] if b["n"]))


if __name__ == "__main__":
    main()
