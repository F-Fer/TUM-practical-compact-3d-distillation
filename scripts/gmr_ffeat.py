"""The feed-forward model's own features in the GMR refiner (knowledge/ideas/guided-match-refinement.md, "DA3 features").

RoMa v2's 1/4 refiner (and its coarse stages 4@2 / 4@4) reads VGG19-BN features through a linear projection
(256 -> 192 channels) before its local correlation. Here maps that DA3 computes anyway (hooks on its DualDPT head) enter
that projection instead of VGG (mode rep) or next to it (mode cat: the projection's VGG columns start as the trained
refiner's, the DA3 columns at zero, so training starts exactly at that refiner). The 1/2 and 1/1 refiners keep VGG.

Maps (names; channels for SMALL / BASE / LARGE): tok0-tok3 = the normed tokens of the 4 layers the head reads (1/14 of
the input; 768 / 1536 / 2048), rn1-rn4 = the head's per-level maps before fusion (4x / 2x / 1x / 0.5x the token grid;
`features` = 64 / 128 / 256 channels), fmain / faux = the fused maps from which it decodes depth / rays (4x the token
grid, features / 2; fmain / faux are after the last fusion block's 2x upsampling, so 8x). Every selected map is
RMS-normalised per location and kept at its own resolution; each refiner stage resamples them to its grid (bilinear,
antialiased when smaller) and concatenates them.

At test time scripts/gmr_ba.py / gmr_eval.py recompute the maps with one DA3 forward of the scene's frames at the
prediction resolution (in a deployed pipeline they come out of the forward that made the prediction; the time is
reported as ff_s and not counted as TTO time). The training (scripts/gmr_train2.py ffeat=...) runs DA3 on `ffeat_ctx`
frames of the window around each item's frames.
"""

import dataclasses
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
VGG_DIM = 256  # RoMa v2's 1/4 refiner features


def da3_size(H, W, res=504, patch=14):
    """DA3's input size for an H x W image (upper_bound_resize: longest side res, each side to the nearest multiple of 14)."""
    s = res / max(H, W)
    return max(patch, round(H * s / patch) * patch), max(patch, round(W * s / patch) * patch)


class FF:
    """DA3 with forward hooks on its head; __call__(imgs [N, 3, H, W] in [0, 1]) -> list of [N, C_i, h_i, w_i] float16."""

    def __init__(self, model, names, dev="cuda"):
        from depth_anything_3.api import DepthAnything3

        self.model_name, self.names = model, [n for n in names.split(",") if n]
        self.api = DepthAnything3.from_pretrained(model).to(dev).eval()
        for p in self.api.parameters():
            p.requires_grad_(False)
        self.dev = dev
        head = self.api.model.head
        self.maps, self.tok_i, self.grid = {}, 0, None
        if any(n.startswith("tok") for n in self.names):
            head.norm.register_forward_hook(self._tok)
        for k in range(1, 5):
            if f"rn{k}" in self.names:
                getattr(head.scratch, f"layer{k}_rn").register_forward_hook(self._map(f"rn{k}"))
        if "fmain" in self.names:
            head.scratch.output_conv1.register_forward_hook(self._map("fmain"))
        if "faux" in self.names:
            head.scratch.output_conv1_aux[-1].register_forward_hook(self._map("faux"))
        self.dim = None

    def _tok(self, mod, inp, out):  # called for the 4 layers in head order, per chunk of frames
        name = f"tok{self.tok_i}"
        self.tok_i = (self.tok_i + 1) % 4
        if name in self.names:
            b, n, c = out.shape
            self.maps.setdefault(name, []).append(out.reshape(b, *self.grid, c).permute(0, 3, 1, 2).half())

    def _map(self, name):
        def f(mod, inp, out):
            self.maps.setdefault(name, []).append(out.half())

        return f

    @torch.no_grad()
    def __call__(self, imgs, ref="first"):
        N, _, H, W = imgs.shape
        h, w = da3_size(H, W)
        x = imgs.to(self.dev).float()
        if (h, w) != (H, W):
            x = F.interpolate(x, size=(h, w), mode="bicubic", align_corners=False, antialias=True).clamp(0, 1)
        x = (x - MEAN.to(x.device)) / STD.to(x.device)
        self.grid, self.maps, self.tok_i = (h // 14, w // 14), {}, 0
        self.api.forward(x[None], export_feat_layers=[], ref_view_strategy=ref)
        out = []
        for n in self.names:
            f = torch.cat(self.maps[n]).float()
            assert len(f) == N, (n, f.shape)
            out.append((f * torch.rsqrt(f.pow(2).mean(1, keepdim=True) + 1e-6)).half())
        self.maps = {}
        self.dim = sum(f.shape[1] for f in out)
        return out


def stage_maps(ff, hs, ws):
    """The maps [N, C_i, h_i, w_i] -> [N, hs, ws, sum C_i] at a stage's grid."""
    return torch.cat([F.interpolate(f.float(), size=(hs, ws), mode="bilinear", align_corners=False, antialias=hs < f.shape[2])
                      for f in ff], 1).permute(0, 2, 3, 1)


def combine(feats, ff, mode, Hl, Wl):
    """feats {k: {s: [N, h, w, C]}} (RoMa's features of the images downscaled by k): refiner 4's input at every k gets
    the feed-forward maps ff (list of [N, C_i, h_i, w_i]), concatenated to VGG (cat) or instead of it (rep)."""
    for k, fk in feats.items():
        if 4 not in fk:
            continue
        g = stage_maps(ff, Hl // (4 * k), Wl // (4 * k)).to(fk[4].dtype)
        fk[4] = torch.cat([fk[4], g], -1) if mode == "cat" else g
    return feats


def adapt_refiner(m, dim, mode):
    """Refiner 4 (and its copies 4@k) with a projection for dim feed-forward channels (+ VGG's 256 for cat); dim 0
    restores VGG alone. The new VGG columns are the old projection, the new ones start at zero."""
    din = VGG_DIM + dim if mode == "cat" or not dim else dim
    for n, r in m.refiners.items():
        if n.split("@")[0] != "4" or r.proj.in_features == din:
            continue
        old = r.proj
        if old.in_features == VGG_DIM:  # kept for lsq_init
            r._vgg_proj_w, r._vgg_proj_b = old.weight.detach().clone(), old.bias.detach().clone()
        new = nn.Linear(din, old.out_features).to(old.weight.device)
        with torch.no_grad():
            new.weight.zero_()
            new.bias.copy_(old.bias)
            if old.in_features == VGG_DIM and din >= VGG_DIM and mode != "rep":
                new.weight[:, :VGG_DIM] = old.weight
        r.proj = new
        r.cfg = dataclasses.replace(r.cfg, feat_dim=din)


def lsq_init(m, pairs, lam=1e-3):
    """Mode rep: refiner 4's projection fitted by ridge regression so that the feed-forward maps predict what its VGG
    projection gave (pairs: list of (vgg [M, 256], ff [M, C]) samples at the same locations), so the trained layers
    behind it start from inputs like the ones they were trained on."""
    r = m.refiners["4"]
    X = torch.cat([p[1] for p in pairs]).float()
    with torch.no_grad():
        Y = torch.cat([p[0] for p in pairs]).float() @ r._vgg_proj_w.T + r._vgg_proj_b
        Xa = torch.cat([X, torch.ones_like(X[:, :1])], 1)
        A = Xa.T @ Xa + lam * len(Xa) * torch.eye(Xa.shape[1], device=X.device)
        Wb = torch.linalg.solve(A, Xa.T @ Y)  # [C + 1, 192]
        r.proj.weight.copy_(Wb[:-1].T)
        r.proj.bias.copy_(Wb[-1])
        res = (Xa @ Wb - Y).pow(2).mean() / Y.var(0).mean()
    return float(res)


def attach(m, cfg, dev="cuda"):
    """Feed-forward features for refiner m from a config (a checkpoint's or gmr_train2's): sets m.ff (FF or None),
    m.ff_mode and adapts refiner 4. Returns m."""
    names = cfg.get("ffeat", "") if cfg else ""
    if not names:
        if getattr(m, "ff", None) is not None or m.refiners["4"].proj.in_features != VGG_DIM:
            adapt_refiner(m, 0, None)
        m.ff, m.ff_mode = None, None
        return m
    key = (cfg.get("ffeat_model", "depth-anything/DA3-SMALL"), names)
    if getattr(m, "ff", None) is None or (m.ff.model_name, ",".join(m.ff.names)) != key:
        m.ff = FF(*key, dev=dev)
        m.ff(torch.zeros(1, 3, 378, 504))  # sets the channel count
    m.ff_mode = cfg.get("ffeat_mode", "cat")
    adapt_refiner(m, m.ff.dim, m.ff_mode)
    return m


_CACHE = {}


def scene_ff(m, imgs):
    """The feed-forward maps of a scene's frames (cached for the scene: W2 asks once per round) and the seconds spent."""
    # by content: a freed scene's memory can be reused by the next one's images
    key = (tuple(imgs.shape), float(imgs[:, :, ::7, ::7].double().sum()), float(imgs[:, 0, ::5, ::3].double().pow(2).sum()))
    if _CACHE.get("key") != key:
        torch.cuda.synchronize()
        t = time.perf_counter()
        _CACHE.update(key=key, ff=m.ff(imgs))
        torch.cuda.synchronize()
        return _CACHE["ff"], time.perf_counter() - t
    return _CACHE["ff"], 0.0
