"""Scaled training of the GMR refiners (knowledge/ideas/guided-match-refinement.md, step 1 of the scale-up): windows of
any dataset in the scripts/gmr_data.py layout with feed-forward states from scripts/gmr_states.py, read by DataLoader
workers; several source frames per step; resumable. Successor of scripts/gmr_train.py (same losses and schedule; that
one keeps whole benchmark scenes in memory) once it reproduces the ARKit-only refiner (D0).

    .venv/bin/python scripts/gmr_train2.py <out.pt> data=arkit200:1 [key=value ...]

Per step: `sources` items, each = a random window of a dataset (picked by `data` weights), a random state of
`states` present for it, a random source frame and `pairs` of its 10 stored covisible neighbours (selected from the
state's geometry, as at test time). The initial warp is the state's geometric warp, the target the warp by the GT
depth and cameras where the GT says visible. Losses as gmr_train.py: robust L1 (px at the refiner resolution) on the
outputs of the trained stages (gamma-weighted towards the last), BCE on each trained full-resolution stage's overlap
logit towards "visible and within 3 px". BatchNorm stays in eval mode. <out> is rewritten every `save_every` steps with
the optimiser state (resume=1 continues from it), <out>.<step>.pt keeps the refiners of that step.
"""

import contextlib
import os
import sys
import time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
import torch.nn.functional as F
import torch.utils.checkpoint

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gmr_ba as gb  # noqa: E402
import sba_fast as sf  # noqa: E402
from gmr_data import read_depth, read_meta, scale_K  # noqa: E402
from gmr_train import gt_warp  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOTS = {  # dataset name -> window root (scripts/gmr_prep_*.py, lpba_prep_arkit_pose.py)
    "arkit200": "workspace/tto/DA3-SMALL/gmr/arkit",
    "arkit": "/cluster/vc17/pr26rb00/gmr_data/arkit",
    "hypersim": "/cluster/vc17/pr26rb00/gmr_data/hypersim",
    "tartanair": "/cluster/vc17/pr26rb00/gmr_data/tartanair",
}
DEFAULTS = {
    "data": "arkit200:1",  # name:weight,... (names of ROOTS; states in <states_dir>/<name>/<window>.npz)
    "roots": "",  # name=path,... overrides / extends ROOTS
    "states_dir": "workspace/gmr_data/states",
    "states": "S_raw,S_bp",  # which stored states start a warp (uniform among those present)
    "max_windows": 0,  # per dataset, 0 = all (data-size curves)
    "qa_max": 0.01,  # drop windows whose GT consistency (gmr_states.py qa: median relative depth error between nearby
    # frames) is above this; ARKit windows with fast motion reach 1.5-2 % (interpolated poses ~1 deg off), others 0.3-0.8 %
    "res": "384x512",
    "stages": "4@2,4,4,2,1",
    "train": "4",  # refiners trained (names: 4, 2, 1 and the copies of `separate`)
    "separate": "",  # e.g. 4@4,4@2: the coarse stages get their own copy of refiner 4 (scripts/gmr_ba.add_scale_refiners)
    "sources": 4,  # items per step
    "pairs": 4,  # neighbours per item
    "steps": 3000,
    "lr": 1e-4,
    "lr_w": 4e-4,  # learning rate of the wide refiner (trained from scratch, RAFT's rate)
    "pct_start": 0.05,
    "max_init": 64.0,
    "w_conf": 0.1,
    "gamma": 0.8,
    "grad_ckpt": 1,  # recompute the trained stages in the backward (RoMa's local correlation stores a 7 x 7 neighbourhood of
    # projected features per pass: 4 pairs needed ~8 GB, 16 run out of the 5090's 32 GB without it)
    "workers": 6,
    "seed": 0,
    "log": 100,
    "save_every": 1000,
    "resume": 1,
    "hours": 0.0,  # > 0: save and stop after this long (the job is resubmitted with resume=1)
    "eval_every": 0,  # > 0: scripts/gmr_eval.py on dev (S_raw, S_bp) every this many steps
    "init": "",  # refiners to start from (default RoMa v2's)
    "wide": "",  # settings of the wide refiner (stage w, scripts/gmr_wide.py), e.g. levels=4,radius=4,iters=6
    "ffeat": "",  # the feed-forward model's own maps as refiner 4's input (scripts/gmr_ffeat.py names, e.g. rn1,fmain;
    # empty: VGG only)
    "ffeat_model": "depth-anything/DA3-SMALL",
    "ffeat_mode": "cat",  # cat: next to VGG (the new projection columns start at 0, so training starts at `init`) |
    # rep: instead of VGG (the projection starts as the least-squares fit of the VGG projection's output)
    "ffeat_ctx": 24,  # frames of the window DA3 sees per item: the item's frames + random others, in window order
}


def qa(path):
    """GT consistency stored by gmr_states.py (windows from before it stored one count as fine)."""
    with np.load(path) as f:
        return float(f["qa"]) if "qa" in f.files else 0.0


class Windows(torch.utils.data.IterableDataset):
    def __init__(self, cfg):
        roots = dict(ROOTS)
        roots.update(dict(x.split("=", 1) for x in cfg["roots"].split(",") if x))
        self.Hl, self.Wl = (int(x) for x in cfg["res"].split("x"))
        self.states, self.pairs, self.seed = cfg["states"].split(","), cfg["pairs"], cfg["seed"]
        self.ffctx = cfg["ffeat_ctx"] if cfg["ffeat"] else 0
        self.sets = []
        for spec in cfg["data"].split(","):
            name, w = spec.split(":") if ":" in spec else (spec, "1")
            sd = os.path.join(cfg["states_dir"], name)
            ws = sorted(f[:-4] for f in os.listdir(sd) if f.endswith(".npz") and not f.endswith(".tmp.npz"))
            n0 = len(ws)
            if cfg["qa_max"] > 0:
                ws = [w for w in ws if qa(os.path.join(sd, w + ".npz")) <= cfg["qa_max"]]
            if cfg["max_windows"]:
                ws = ws[: cfg["max_windows"]]
            self.sets.append((name, roots[name], sd, ws, float(w)))
            print(f"[train2] {name}: {len(ws)} windows with states ({n0 - len(ws)} dropped by qa_max), weight {w}", flush=True)
        p = np.array([s[4] for s in self.sets])
        self.p = p / p.sum()

    def item(self, rng):
        name, root, sd, ws, _ = self.sets[rng.choice(len(self.sets), p=self.p)]
        w = ws[rng.integers(len(ws))]
        st = np.load(os.path.join(sd, w + ".npz"))
        have = [s for s in self.states if f"{s}_nb" in st.files]
        s = have[rng.integers(len(have))]
        nb = st[f"{s}_nb"].astype(np.int64)
        i = int(rng.integers(len(nb)))
        js = nb[i][nb[i] != i]
        js = js[rng.permutation(len(js))[: self.pairs]]
        fr = np.concatenate([[i], js])
        d = os.path.join(root, w)
        m = read_meta(d)
        if self.ffctx:  # DA3 sees the item's frames among others of the window (its features depend on the views)
            others = rng.permutation(np.setdiff1d(np.arange(len(nb)), fr))[: max(0, self.ffctx - len(fr))]
            ctx = np.sort(np.concatenate([fr, others]))
            pos = np.searchsorted(ctx, fr)
        else:
            ctx, pos = fr, np.arange(len(fr))
        files = [os.path.join(d, f"{m['frames'][k]}.jpg") for k in ctx]
        img504 = sf.load_images(files, 378, 504)  # as the test path: the prediction's resolution, then the refiners'
        img = F.interpolate(img504[pos], size=(self.Hl, self.Wl), mode="bicubic", align_corners=False, antialias=True).clamp(0, 1)
        extra = dict(ffimg=(img504 * 255).round().to(torch.uint8), ffpos=torch.from_numpy(pos)) if self.ffctx else {}
        gd = np.stack([read_depth(os.path.join(d, f"{m['frames'][k]}_depth.png"), m["depth_format"]) for k in fr])
        gK = scale_K(m["K"][fr], m["image_hw"], gd.shape[1:])
        return dict(name=f"{name}/{w}/{s}", img=(img * 255).round().to(torch.uint8),
                    sd=torch.from_numpy(st[f"{s}_depth"][fr].astype(np.float32)), sK=torch.from_numpy(st[f"{s}_K"][fr]),
                    sE=torch.from_numpy(st[f"{s}_E"][fr]), gd=torch.from_numpy(gd), gK=torch.from_numpy(gK).float(),
                    gE=torch.from_numpy(m["E"][fr]).float(), **extra)

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        rng = np.random.default_rng([self.seed, wi.id if wi else 0, int(time.time() * 1000) % (1 << 30)])
        fails = 0
        while True:
            try:
                x = self.item(rng)
                fails = 0
                yield x
            except Exception as e:  # noqa: BLE001  (a broken window must not stop the training, a bug must)
                fails += 1
                print(f"[train2] item failed: {e!r}", flush=True)
                if fails >= 20:
                    raise


def step_loss(m, items, cfg, stages, train_ids, dev, Hl, Wl):
    """Forward of one step over all pairs of all items; returns the loss and a log record."""
    px = torch.tensor([Wl / 2, Hl / 2], device=dev)
    P = [len(it["img"]) - 1 for it in items]
    ks = sorted({k for s, k in stages if s})  # (0, 0) = the affine snap, no features
    with torch.no_grad():
        imgs = torch.cat([it["img"] for it in items]).to(dev).float() / 255  # [M, 3, Hl, Wl]
        feats = {}
        for k in ks:
            lk = imgs if k == 1 else F.interpolate(imgs, size=(Hl // k, Wl // k), mode="bicubic", align_corners=False, antialias=True).clamp(0, 1)
            feats[k] = m.refiner_features(lk)
        if getattr(m, "ff", None) is not None:  # refiner 4 also / only reads the feed-forward model's maps
            import gmr_ffeat

            gmr_ffeat.combine(feats, item_ff(m, items, dev), m.ff_mode, Hl, Wl)
        off = np.cumsum([0] + [p + 1 for p in P])
        ia = torch.tensor(np.concatenate([[off[b]] * P[b] for b in range(len(items))]), device=dev)  # source of each pair
        ib = torch.tensor(np.concatenate([np.arange(off[b] + 1, off[b + 1]) for b in range(len(items))]), device=dev)
        G = [{k: v.to(dev) for k, v in it.items() if torch.is_tensor(v)} for it in items]
        s0, k0 = stages[0]
        w0, v0 = zip(*[gb.geo_warp(g["sd"], g["sE"][:, :, :3], g["sE"][:, :, 3], g["sK"], 0, torch.arange(1, len(g["sd"]), device=dev),
                                   Hl // (s0 * k0), Wl // (s0 * k0), 0.1) for g in G])
        warp = torch.cat(w0)
        warp_geo = warp.clone()
        confd = torch.where(torch.cat(v0), 2.0, -2.0)[..., None].float()
    loss, n_st, rec = 0.0, len(stages), {}
    for si, (s, k) in enumerate(stages):
        if s == 0:  # affine snap (gb.affine_snap): not trained, the next stages learn from the snapped warps
            with torch.no_grad():
                h_, w_ = warp.shape[1:3]
                w0 = F.interpolate(warp_geo.permute(0, 3, 1, 2), size=(h_, w_), mode="bilinear", align_corners=False).permute(0, 2, 3, 1)
                warp = gb.affine_snap(warp.detach().float(), w0, confd[..., 0] > 0, px)
            continue
        hs, ws = Hl // (s * k), Wl // (s * k)
        if warp.shape[1] != hs:
            warp = F.interpolate(warp.permute(0, 3, 1, 2), size=(hs, ws), mode="bilinear", align_corners=False).permute(0, 2, 3, 1)
            confd = F.interpolate(confd.permute(0, 3, 1, 2), size=(hs, ws), mode="bilinear", align_corners=False).permute(0, 2, 3, 1)
        with torch.no_grad():
            wg, vg, known = zip(*[gt_warp(g["gd"], g["gE"][:, :, :3], g["gE"][:, :, 3], g["gK"], 0, torch.arange(1, len(g["gd"]), device=dev), hs, ws)
                                  for g in G])
            wg, vg, known = torch.cat(wg), torch.cat(vg), torch.cat(known)
            e_in = ((warp.detach() - wg) * px).norm(dim=-1)
            sup = vg & (e_in < cfg["max_init"])
        if s == 8:  # the wide recurrent refiner (scripts/gmr_wide.py) at 1/8: every iteration supervised
            f4 = feats[1][4]
            with torch.set_grad_enabled("w" in train_ids):
                warps, logit = m.refiners["w"](f4[ia], f4[ib], warp.detach().float(), confd[..., :1].detach().float())
            e_out = ((warps[-1] - wg) * px).norm(dim=-1)
            if sup.any():
                if "w" in train_ids:
                    T = len(warps)
                    wts = [cfg["gamma"] ** (T - 1 - t) for t in range(T)]
                    lw = sum(wt * torch.sqrt(((w_ - wg) * px).norm(dim=-1)[sup] ** 2 + 0.01).clamp(max=2 * cfg["max_init"]).mean()
                             for wt, w_ in zip(wts, warps)) / sum(wts)
                    loss = loss + cfg["gamma"] ** (n_st - 1 - si) * lw
                    if known.any():
                        lc = F.binary_cross_entropy_with_logits(logit[..., 0][known], (vg & (e_out.detach() < 3.0)).float()[known])
                        loss = loss + cfg["w_conf"] * lc
                        rec[f"conf{si}"] = float(lc)
                log_stage(rec, si, e_in, e_out, sup)
            warp, confd = warps[-1].float(), logit.float()
            continue
        scale = torch.tensor((Wl / k / m.anchor_width, Hl / k / m.anchor_height), device=dev)
        fs = feats[k][s]
        rn = f"{s}@{k}" if k > 1 and f"{s}@{k}" in m.refiners else str(s)  # the module this stage runs (gb.stage_refiner)
        kw = dict(f_A=fs[ia], f_B=fs[ib], prev_warp=warp.detach().float(),
                  prev_confidence=(confd[..., :1] if k > 1 else confd).detach().float(), scale_factor=scale)
        if rn in train_ids and cfg["grad_ckpt"]:
            # the module itself, not a closure: one over rn would see a later stage's name when the backward recomputes it
            o = torch.utils.checkpoint.checkpoint(m.refiners[rn], use_reentrant=False, **kw)
        else:
            with torch.set_grad_enabled(rn in train_ids):
                o = m.refiners[rn](**kw)
        warp = o["warp"].float()
        last = not (si + 1 < n_st and stages[si + 1] == (s, k))
        if k == 1 and last:
            confd = o["confidence"].float()
        e_out = ((warp - wg) * px).norm(dim=-1)
        if sup.any():
            if rn in train_ids:
                loss = loss + cfg["gamma"] ** (n_st - 1 - si) * torch.sqrt(e_out[sup] ** 2 + 0.01).clamp(max=32.0).mean()
                if k == 1 and known.any():
                    tgt = (vg & (e_out.detach() < 3.0)).float()
                    lc = F.binary_cross_entropy_with_logits(o["confidence"][..., 0].float()[known], tgt[known])
                    loss = loss + cfg["w_conf"] * lc
                    rec[f"conf{si}"] = float(lc)
            log_stage(rec, si, e_in, e_out, sup)
    return loss, rec


def item_ff(m, items, dev):
    """The feed-forward maps of every item's frames (list of [M, C_i, h_i, w_i]; DA3 on the item's context frames), in
    img order."""
    per = [[f[it["ffpos"].to(dev)] for f in m.ff(it["ffimg"].to(dev).float() / 255)] for it in items]
    return [torch.cat(fs) for fs in zip(*per)]


def save_ckpt(obj, path):
    """torch.save through a temp file. On a full NFS disk the write can fail, or leave an empty file without an error
    (2026-11-28: every checkpoint of w3 was 0 bytes and replaced the good one), so a failed or empty write keeps the
    previous file and the training goes on."""
    tmp = path + ".tmp"
    try:
        torch.save(obj, tmp)
        ok = os.path.getsize(tmp) > 0
    except OSError as e:  # noqa: PERF203
        print(f"[train2] saving {path} failed: {e!r}", flush=True)
        ok = False
    if ok:
        os.replace(tmp, path)
    else:
        print(f"[train2] saving {path} failed, kept the previous file", flush=True)
        with contextlib.suppress(OSError):
            os.remove(tmp)
    return ok


class SafeOut:
    """stdout whose failed writes are dropped: the job pipes it through grep into a log file, and when that write fails
    (full disk) grep exits and the next print would kill the training with a broken pipe."""

    def __init__(self, f):
        self.f = f

    def write(self, s):
        try:
            return self.f.write(s)
        except OSError:
            return len(s)

    def flush(self):
        with contextlib.suppress(OSError):
            self.f.flush()

    def __getattr__(self, k):
        return getattr(self.f, k)


def log_stage(rec, si, e_in, e_out, sup):
    """Median error before / after stage si (refiner pixels), also over the tail that starts > 16 px (tin / tout)."""
    rec[f"in{si}"] = float(e_in[sup].median())
    rec[f"out{si}"] = float(e_out[sup].detach().median())
    big = sup & (e_in > 16)
    if big.any():
        rec[f"tin{si}"] = float(e_in[big].median())
        rec[f"tout{si}"] = float(e_out[big].detach().median())


def main():
    out = sys.argv[1]
    cfg = dict(DEFAULTS)
    for a in sys.argv[2:]:
        k, _, v = a.partition("=")
        if k not in DEFAULTS:
            sys.exit(f"unknown option {k}, expected one of {list(DEFAULTS)}")
        cfg[k] = type(DEFAULTS[k])(v)
    os.chdir(REPO)
    sys.stdout.reconfigure(line_buffering=True)
    sys.stdout = SafeOut(sys.stdout)
    torch.manual_seed(cfg["seed"])
    dev = "cuda"
    Hl, Wl = (int(x) for x in cfg["res"].split("x"))
    stages = gb.parse_stages(cfg["stages"])
    train_ids = {x for x in cfg["train"].split(",") if x}
    m = gb.refiner_model(cfg["init"])
    if (8, 1) in stages and "w" not in m.refiners:  # a wide refiner in `init` (gmr_wide.py merge) is kept
        import gmr_wide

        gmr_wide.add_wide(m, **gmr_wide.parse_kw(cfg["wide"]))
    gb.add_scale_refiners(m, sorted({n for n in m.refiners if "@" in n} | {x for x in cfg["separate"].split(",") if x}))
    if cfg["ffeat"]:
        import gmr_ffeat

        gmr_ffeat.attach(m, cfg)
        print(f"[train2] feed-forward maps {cfg['ffeat']} of {cfg['ffeat_model']}: {m.ff.dim} channels, mode {cfg['ffeat_mode']}, "
              f"context {cfg['ffeat_ctx']} frames", flush=True)
    need_lsq = bool(cfg["ffeat"]) and cfg["ffeat_mode"] == "rep" and hasattr(m.refiners["4"], "_vgg_proj_w")
    m.eval()
    for p in m.refiners.parameters():
        p.requires_grad_(False)
    groups = [(k_, [p for p in r.parameters()]) for k_, r in m.refiners.items() if k_ in train_ids]
    params = [p for _, ps in groups for p in ps]
    for p in params:
        p.requires_grad_(True)
    lrs = [cfg["lr_w"] if k_ == "w" else cfg["lr"] for k_, _ in groups]
    opt = torch.optim.AdamW([{"params": ps, "lr": lr} for (_, ps), lr in zip(groups, lrs)], weight_decay=0.0)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lrs, total_steps=cfg["steps"], pct_start=cfg["pct_start"])
    step0 = 0
    if cfg["resume"] and os.path.exists(out):
        ck = torch.load(out, map_location=dev)
        if "opt" in ck:
            m.refiners.load_state_dict(ck["refiners"])
            opt.load_state_dict(ck["opt"])
            sched.load_state_dict(ck["sched"])
            step0 = ck["step"]
            print(f"[train2] resumed at step {step0}", flush=True)
    if step0 >= cfg["steps"]:
        print("[train2] already done")
        return
    ds = Windows(cfg)
    dl = torch.utils.data.DataLoader(ds, batch_size=cfg["sources"], num_workers=cfg["workers"], collate_fn=lambda x: x,
                                     prefetch_factor=4 if cfg["workers"] else None, persistent_workers=bool(cfg["workers"]))
    it = iter(dl)
    if need_lsq and step0 == 0:  # rep: the new projection starts as the least-squares fit of the VGG projection's output
        import gmr_ffeat

        pairs = []
        for _ in range(8):
            items = next(it)
            with torch.no_grad():
                v = m.refiner_features(torch.cat([x["img"] for x in items]).to(dev).float() / 255)[4]  # [M, h, w, 256]
                g = gmr_ffeat.stage_maps(item_ff(m, items, dev), v.shape[1], v.shape[2])
                sel = torch.randint(0, v.shape[0] * v.shape[1] * v.shape[2], (20000,), device=dev)
                pairs.append((v.reshape(-1, v.shape[-1])[sel].float(), g.reshape(-1, g.shape[-1])[sel].float()))
        print(f"[train2] rep: projection fitted to the VGG projection, relative residual {gmr_ffeat.lsq_init(m, pairs):.3f}", flush=True)
    t0, logs = time.time(), []
    ev_cfg = None
    for step in range(step0, cfg["steps"]):
        items = next(it)
        loss, rec = step_loss(m, items, cfg, stages, train_ids, dev, Hl, Wl)
        if torch.is_tensor(loss):
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            rec["loss"] = float(loss)
        sched.step()
        logs.append(rec)
        done = step + 1
        if done % cfg["log"] == 0:
            keys = sorted({k_ for r in logs for k_ in r})
            print(f"[train2] step {done} {time.time() - t0:.0f}s lr {sched.get_last_lr()[0]:.2e} "
                  + " ".join(f"{k_} {np.mean([r[k_] for r in logs if k_ in r]):.3f}" for k_ in keys), flush=True)
            logs = []
        stop = cfg["hours"] > 0 and time.time() - t0 > cfg["hours"] * 3600
        if done % cfg["save_every"] == 0 or done == cfg["steps"] or stop:
            os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
            save_ckpt({"refiners": m.refiners.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "step": done, "cfg": cfg}, out)
            save_ckpt({"refiners": m.refiners.state_dict(), "cfg": cfg, "step": done}, f"{out[:-3] if out.endswith('.pt') else out}.{done}.pt")
        if cfg["eval_every"] and (done % cfg["eval_every"] == 0 or done == cfg["steps"]):
            import gmr_eval as ge

            ev_cfg = ev_cfg or {**ge.DEFAULTS, "states": "S_raw=workspace/evaluation/DA3-SMALL,S_bp=workspace/tto/DA3-SMALL/bp25",
                                "stages": cfg["stages"], "src_frames": 4}
            r = ge.run(m, ev_cfg)
            print(f"[train2] eval step {done}: " + " ".join(f"{lab} captured {rep['mean']['captured']:.3f} false_keep {rep['mean']['false_keep']:.3f}"
                                                         for lab, rep in r["states"].items()), flush=True)
        if stop:
            print(f"[train2] time limit at step {done}", flush=True)
            break


if __name__ == "__main__":
    main()
