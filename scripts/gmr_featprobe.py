"""Which of the feed-forward model's own features could replace VGG in the GMR refiner? A training-free probe of local
discrimination on the GMR training windows (Hypersim / TartanAir, never the benchmark).

    .venv/bin/python scripts/gmr_featprobe.py [windows=12] [pairs=16] [pts=256] [radius=4] [model=depth-anything/DA3-SMALL]

Per window, DA3 runs on all its frames as for the training states (scripts/gmr_states.py: 504 px, ref_view_strategy
first), and hooks on its DualDPT head keep: the normed tokens of the 4 layers the head reads (tok<l>, 1/14), the head's
per-level maps (rn1-rn4: 64 ch at 4x / 2x / 1x / 0.5x the token grid for SMALL), and the fused maps from which it decodes
depth (fmain) and rays (faux), both at 4x the token grid. VGG19-BN = RoMa v2's refiner features at 1/4 of 384 x 512, also
on the images downscaled by 2 / 4 (what the stages 4@2 / 4@4 see). For random visible source cells of covisible pairs
(GT depth + cameras), every feature (centred per frame, L2-normalised) is compared with the target's features on a
(2r+1)^2 grid of spacing c px (384 x 512 refiner pixels) centred on the true correspondence: hit = the true location is
the most similar (chance 1 / (2r+1)^2), for c = 4 / 8 / 16 px (the cells of the stages 4, 4@2, 4@4). A feature that the
refiner's correlation could use must be locally discriminative; a learned projection can only do better, so the probe
ranks candidates, it doesn't bound them. knowledge/ideas/guided-match-refinement.md (DA3 features).
"""

import os
import sys
import time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gmr_ba as gb  # noqa: E402
import sba_fast as sf  # noqa: E402
from gmr_data import read_depth, read_meta, scale_K  # noqa: E402
from gmr_train import gt_warp  # noqa: E402
from gmr_train2 import ROOTS, qa  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG = {"windows": 12, "pairs": 16, "pts": 256, "radius": 4, "model": "depth-anything/DA3-SMALL", "seed": 0,
       "states_dir": "workspace/gmr_data/states", "data": "hypersim,tartanair"}
HL, WL = 384, 512


class Hooks:
    """Forward hooks on DA3's head; maps are collected per chunk of frames (the head runs in chunks) in frame order."""

    def __init__(self, head):
        self.maps, self.hs = {}, []
        self.tok_i = 0
        self.hs.append(head.norm.register_forward_hook(self._tok))
        for k in range(1, 5):
            self.hs.append(getattr(head.scratch, f"layer{k}_rn").register_forward_hook(self._map(f"rn{k}")))
        self.hs.append(head.scratch.output_conv1.register_forward_hook(self._map("fmain")))
        self.hs.append(head.scratch.output_conv1_aux[-1].register_forward_hook(self._map("faux")))
        self.grid = None

    def _tok(self, mod, inp, out):  # 4 calls per chunk: the layers in head order
        b, n, c = out.shape
        ph, pw = self.grid
        self.maps.setdefault(f"tok{self.tok_i}", []).append(out.reshape(b, ph, pw, c).permute(0, 3, 1, 2).half())
        self.tok_i = (self.tok_i + 1) % 4

    def _map(self, name):
        def f(mod, inp, out):
            self.maps.setdefault(name, []).append(out.half())

        return f

    def take(self):
        out = {k: torch.cat(v) for k, v in self.maps.items()}
        self.maps, self.tok_i = {}, 0
        return out


def norm_feat(x):
    """[N, C, h, w] -> centred per frame, L2-normalised per location."""
    x = x.float()
    x = x - x.mean(dim=(2, 3), keepdim=True)
    return F.normalize(x, dim=1)


def sample(fm, uv):
    """fm [C, h, w], uv [..., 2] normalised coordinates (align_corners=False) -> [..., C]."""
    sh = uv.shape[:-1]
    s = F.grid_sample(fm[None], uv.reshape(1, -1, 1, 2).float(), mode="bilinear", align_corners=False)[0, :, :, 0]
    return s.T.reshape(*sh, -1)


def main():
    cfg = dict(CFG)
    for a in sys.argv[1:]:
        k, _, v = a.partition("=")
        cfg[k] = type(CFG[k])(v)
    os.chdir(REPO)
    sys.stdout.reconfigure(line_buffering=True)
    dev = "cuda"
    rng = np.random.default_rng(cfg["seed"])
    from depth_anything_3.api import DepthAnything3

    api = DepthAnything3.from_pretrained(cfg["model"]).to(dev).eval()
    hk = Hooks(api.model.head)
    m = gb.refiner_model()
    R = cfg["radius"]
    dl = torch.arange(-R, R + 1, device=dev, dtype=torch.float32)
    off = torch.stack(torch.meshgrid(dl, dl, indexing="xy"), -1).reshape(-1, 2)  # [(2R+1)^2, 2] in cells (x, y)
    centre = len(off) // 2
    spacings = (4, 8, 16)
    hits = {}  # (feature, spacing) -> list of hit arrays
    t0 = time.time()
    for ds in cfg["data"].split(","):
        sd = os.path.join(cfg["states_dir"], ds)
        ws = sorted(f[:-4] for f in os.listdir(sd) if f.endswith(".npz") and not f.endswith(".tmp.npz"))
        ws = [w for w in ws if qa(os.path.join(sd, w + ".npz")) <= 0.01]
        for w in [ws[i] for i in rng.choice(len(ws), cfg["windows"], replace=False)]:
            st = np.load(os.path.join(sd, w + ".npz"))
            d = os.path.join(ROOTS[ds], w)
            meta = read_meta(d)
            files = [os.path.join(d, f"{f}.jpg") for f in meta["frames"]]
            hk.grid = None
            # the token grid of DA3's input (504 px longest side, multiple of 14; every window is 4:3)
            hk.grid = (378 // 14, 504 // 14)
            with torch.no_grad():
                api.inference(files, ref_view_strategy="first")
            maps = hk.take()
            N = len(files)
            assert all(len(v) == N for v in maps.values()), {k: v.shape for k, v in maps.items()}
            imgs = sf.load_images(files, 378, 504)
            imgs = F.interpolate(imgs, size=(HL, WL), mode="bicubic", align_corners=False, antialias=True).clamp(0, 1).to(dev)
            with torch.no_grad():
                for k in (1, 2, 4):
                    lk = imgs if k == 1 else F.interpolate(imgs, size=(HL // k, WL // k), mode="bicubic", align_corners=False, antialias=True).clamp(0, 1)
                    v = torch.cat([m.refiner_features(lk[a : a + 8])[4] for a in range(0, N, 8)])  # [N, h, w, 256]
                    maps[f"vgg@{k}"] = v.permute(0, 3, 1, 2).half()
            maps["rn_cat"] = None  # built per pair below from rn1-rn4
            nb = st["S_raw_nb"].astype(np.int64)
            gd_all = {}
            for p in range(cfg["pairs"]):
                i = int(rng.integers(N))
                js = nb[i][nb[i] != i]
                j = int(js[rng.integers(len(js))])
                for f in (i, j):
                    if f not in gd_all:
                        gd_all[f] = read_depth(os.path.join(d, f"{meta['frames'][f]}_depth.png"), meta["depth_format"])
                gd = torch.from_numpy(np.stack([gd_all[i], gd_all[j]])).float().to(dev)
                gK = torch.from_numpy(scale_K(meta["K"][[i, j]], meta["image_hw"], gd.shape[1:])).float().to(dev)
                gE = torch.from_numpy(meta["E"][[i, j]]).float().to(dev)
                wg, vg, _ = gt_warp(gd, gE[:, :, :3], gE[:, :, 3], gK, 0, torch.tensor([1], device=dev), HL // 4, WL // 4)
                cells = vg[0].nonzero()
                if len(cells) < 32:
                    continue
                cells = cells[torch.from_numpy(rng.choice(len(cells), min(cfg["pts"], len(cells)), replace=False)).to(dev)]
                src = gb.norm_grid(HL // 4, WL // 4, dev)[cells[:, 0], cells[:, 1]]  # [P, 2]
                tgt = wg[0][cells[:, 0], cells[:, 1]]  # [P, 2]
                px = torch.tensor([2 / WL, 2 / HL], device=dev)  # normalised units per refiner px
                ok = (tgt.abs() < 1 - 16 * R * px).all(-1)  # the whole window inside the target image
                src, tgt = src[ok], tgt[ok]
                if len(src) < 16:
                    continue
                for name in [k for k in maps if k != "rn_cat"] + ["rn_cat"]:
                    if name == "rn_cat":
                        fa = torch.cat([sample(norm_feat(maps[f"rn{k}"][[i]])[0], src) for k in range(1, 5)], -1) / 2
                        cand = {c: torch.cat([sample(norm_feat(maps[f"rn{k}"][[j]])[0], tgt[:, None] + off[None] * c * px) for k in range(1, 5)], -1) / 2
                                for c in spacings}
                    else:
                        fi, fj = norm_feat(maps[name][[i]])[0], norm_feat(maps[name][[j]])[0]
                        fa = sample(fi, src)
                        cand = {c: sample(fj, tgt[:, None] + off[None] * c * px) for c in spacings}
                    for c in spacings:
                        sim = (cand[c] * fa[:, None]).sum(-1)  # [P, (2R+1)^2]
                        hits.setdefault((name, c), []).append((sim.argmax(1) == centre).float().cpu().numpy())
                        hits.setdefault((name, c, ds), []).append((sim.argmax(1) == centre).float().cpu().numpy())
            print(f"[featprobe] {ds}/{w}: {N} frames ({time.time() - t0:.0f} s)", flush=True)
    names = sorted({k[0] for k in hits}, key=lambda n: (not n.startswith("vgg"), n))
    dss = cfg["data"].split(",")
    print(f"\n[featprobe] hit rate (true correspondence = best of {(2 * R + 1) ** 2} on a grid of spacing c px at 384 x 512; "
          f"chance {1 / (2 * R + 1) ** 2:.3f}), pooled and per dataset")
    print(f"{'feature':10} {'C':>5} {'grid':>9} " + " ".join(f"{'c=' + str(c):>7}" for c in spacings) + "   " +
          "  ".join(" ".join(f"{d[:4] + str(c):>7}" for c in spacings) for d in dss))
    for n in names:
        shape = "-" if n == "rn_cat" else f"{maps[n].shape[2]}x{maps[n].shape[3]}"
        ch = 256 if n == "rn_cat" else maps[n].shape[1]
        row = " ".join(f"{np.concatenate(hits[(n, c)]).mean():7.3f}" for c in spacings)
        per = "  ".join(" ".join(f"{np.concatenate(hits[(n, c, d)]).mean():7.3f}" for c in spacings) for d in dss)
        print(f"{n:10} {ch:5d} {shape:>9} {row}   {per}")
    print(f"[featprobe] {sum(len(x) for x in hits[(names[0], 4)])} source cells, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
