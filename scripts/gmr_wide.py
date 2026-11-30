"""Wide recurrent refiner for GMR (step 2 of the scale-up, W3; knowledge/ideas/guided-match-refinement.md).

RoMa v2's 1/4 refiner sees +-3 cells around the current warp (+-12 px at 384 x 512); the errors of a raw feed-forward
prediction reach 16-64 px. This module widens the reach RAFT-style: an all-pairs correlation volume of learned
projections of RoMa's 1/4 VGG features at 1/8 of the refiner resolution, pooled into `levels` levels, looked up in a
(2 radius + 1)^2 window around the current warp at every level (reach +-radius * 8 * 2^(levels-1) px), and a
convolutional GRU that iterates the warp from the geometric one. Inputs per pair: source / target features, the
geometric warp and its visibility logit. Outputs: the warp after each iteration (all supervised) and an overlap logit;
RoMa's refiners (stage tokens 4, 2, 1) continue from there for sub-pixel accuracy.

Stage token "w" in scripts/gmr_ba.py / gmr_train2.py / gmr_eval.py (e.g. stages=w,4,4,2,1); the module lives in
m.refiners["w"] (add_wide), so it is saved and loaded with the other refiners.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvGRU(nn.Module):
    def __init__(self, hidden, inp):
        super().__init__()
        self.convz = nn.Conv2d(hidden + inp, hidden, 3, padding=1)
        self.convr = nn.Conv2d(hidden + inp, hidden, 3, padding=1)
        self.convq = nn.Conv2d(hidden + inp, hidden, 3, padding=1)

    def forward(self, h, x):
        hx = torch.cat([h, x], 1)
        z, r = torch.sigmoid(self.convz(hx)), torch.sigmoid(self.convr(hx))
        q = torch.tanh(self.convq(torch.cat([r * h, x], 1)))
        return (1 - z) * h + z * q


class WideRefiner(nn.Module):
    def __init__(self, feat_dim=256, corr_dim=128, levels=4, radius=4, hidden=128, context=128, iters=6, fixed=1):
        super().__init__()
        self.levels, self.radius, self.hidden, self.iters, self.fixed = levels, radius, hidden, iters, fixed
        down = lambda cout: nn.Sequential(nn.Conv2d(feat_dim, 256, 3, stride=2, padding=1), nn.GroupNorm(8, 256), nn.ReLU(inplace=True),  # noqa: E731
                                          nn.Conv2d(256, cout, 1))
        self.fnet = down(corr_dim)  # 1/4 -> 1/8, the features that are correlated
        self.cnet = down(hidden + context)  # context of the source frame and the GRU's initial state
        # fixed = 1: a second correlation pyramid of RoMa's own 1/4 features (centred per image, pooled to 1/8, cosine),
        # looked up next to the learned one. It carries the matching signal from the first step: the learned correlation
        # alone starts with little contrast (cosine at the GT 0.063 vs 0.055 in the window, centred VGG 0.42 vs 0.11) and
        # a smoke test learned nothing in 700 steps (2026-11-28).
        cc = levels * (2 * radius + 1) ** 2 * (2 if fixed else 1)
        self.convc1, self.convc2 = nn.Conv2d(cc, 192, 1), nn.Conv2d(192, 128, 3, padding=1)
        self.convf1, self.convf2 = nn.Conv2d(4, 64, 7, padding=3), nn.Conv2d(64, 32, 3, padding=1)
        self.conv = nn.Conv2d(128 + 32, 124, 3, padding=1)
        self.gru = ConvGRU(hidden, 124 + 4 + 1 + context)
        self.flow_head = nn.Sequential(nn.Conv2d(hidden, 256, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(256, 2, 3, padding=1))
        self.conf_head = nn.Sequential(nn.Conv2d(hidden, 128, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(128, 1, 1))
        # start near the identity (initial corrections ~0.1 px) but not at it: a zero last layer leaves every earlier
        # layer without gradient, and the 300-step smoke test (w3s) stayed at the identity (last layer norm 0.017,
        # feature net unchanged from its init)
        with torch.no_grad():
            self.flow_head[-1].weight.mul_(0.1)
        nn.init.zeros_(self.flow_head[-1].bias)

    def pyramid(self, fa, fb, scale=None):
        B, C, h, w = fa.shape
        corr = torch.einsum("bchw,bcxy->bhwxy", fa, fb).reshape(B * h * w, 1, h, w) * (C ** -0.5 if scale is None else scale)
        pyr = [corr]
        for _ in range(self.levels - 1):
            pyr.append(F.avg_pool2d(pyr[-1], 2, stride=2))
        return pyr

    def lookup(self, pyr, warp):
        """Correlation around warp [B, h, w, 2] (normalised coordinates) at every level: [B, levels * (2r+1)^2, h, w]."""
        B, h, w, _ = warp.shape
        r = self.radius
        d = torch.arange(-r, r + 1, device=warp.device, dtype=warp.dtype)
        dy, dx = torch.meshgrid(d, d, indexing="ij")
        out = []
        for c in pyr:
            hl, wl = c.shape[-2:]
            off = torch.stack([dx * 2 / wl, dy * 2 / hl], -1).reshape(1, -1, 1, 2)  # level-l pixels in normalised units
            g = warp.reshape(B * h * w, 1, 1, 2) + off  # [Bhw, (2r+1)^2, 1, 2]
            s = F.grid_sample(c, g.to(c.dtype), mode="bilinear", padding_mode="zeros", align_corners=False)
            out.append(s.reshape(B, h, w, -1))
        return torch.cat(out, -1).permute(0, 3, 1, 2)

    def forward(self, f_A, f_B, warp0, logit0, iters=None):
        """f_A, f_B [B, h4, w4, C] (RoMa's 1/4 features, channels last), warp0 [B, h8, w8, 2] normalised target
        coordinates (the geometric warp at 1/8), logit0 [B, h8, w8, 1]. Returns the warps of every iteration and
        the overlap logit [B, h8, w8, 1]."""
        fa, fb = f_A.permute(0, 3, 1, 2).float(), f_B.permute(0, 3, 1, 2).float()
        fa8, fb8 = self.fnet(fa), self.fnet(fb)
        h8, w8 = fa8.shape[-2:]
        if warp0.shape[1:3] != (h8, w8):
            raise ValueError(f"warp0 {tuple(warp0.shape)} does not match the 1/8 grid {(h8, w8)}")
        pyr = self.pyramid(fa8, fb8)
        if self.fixed:
            ca, cb = (F.normalize(F.avg_pool2d(x - x.mean((2, 3), keepdim=True), 2), dim=1) for x in (fa, fb))
            pyr_f = self.pyramid(ca, cb, scale=1.0)
        cx = self.cnet(fa)
        hid, ctx = torch.tanh(cx[:, : self.hidden]), torch.relu(cx[:, self.hidden:])
        ys = torch.linspace(-1 + 1 / h8, 1 - 1 / h8, h8, device=fa.device)
        xs = torch.linspace(-1 + 1 / w8, 1 - 1 / w8, w8, device=fa.device)
        grid = torch.stack(torch.meshgrid(ys, xs, indexing="ij")[::-1], -1)[None]  # [1, h8, w8, 2] (x, y)
        to_px = torch.tensor([w8 / 2, h8 / 2], device=fa.device)
        warp = warp0.detach().float()
        l0 = logit0.permute(0, 3, 1, 2).float()
        warps = []
        for _ in range(iters or self.iters):
            warp = warp.detach()
            corr = self.lookup(pyr, warp)
            if self.fixed:
                corr = torch.cat([corr, self.lookup(pyr_f, warp)], 1)
            # geometric displacement and the correction so far, in 1/8-grid pixels (scaled to ~unit range)
            flow = torch.cat([(warp - grid) * to_px / 16, (warp - warp0) * to_px], -1).permute(0, 3, 1, 2)
            mc = F.relu(self.convc2(F.relu(self.convc1(corr))))
            mf = F.relu(self.convf2(F.relu(self.convf1(flow))))
            mot = torch.cat([F.relu(self.conv(torch.cat([mc, mf], 1))), flow], 1)
            hid = self.gru(hid, torch.cat([mot, l0, ctx], 1))
            delta = self.flow_head(hid).permute(0, 2, 3, 1)  # 1/8-grid pixels
            warp = warp + delta / to_px
            warps.append(warp)
        return warps, self.conf_head(hid).permute(0, 2, 3, 1) + logit0


def parse_kw(spec):
    """"levels=4,radius=4,iters=6" -> keyword arguments of WideRefiner."""
    return {k: int(v) for k, v in (x.split("=") for x in spec.split(",") if x)}


def add_wide(m, **kw):
    if "w" not in m.refiners:
        m.refiners["w"] = WideRefiner(**kw).to(next(m.refiners.parameters()).device)
    return m.refiners["w"]


def merge(refiners_ckpt, wide_ckpt, out, stages="w,4@2,4,4,2,1"):
    """A wide refiner trained alone (gmr_train2.py stages=w train=w) + the refiners of another checkpoint -> one
    checkpoint that gmr_ba.py / gmr_eval.py load (its cfg carries the wide settings and the stage schedule)."""
    rk, wk = torch.load(refiners_ckpt, map_location="cpu"), torch.load(wide_ckpt, map_location="cpu")
    sd = {k: v for k, v in rk["refiners"].items() if not k.startswith("w.")}
    sd.update({k: v for k, v in wk["refiners"].items() if k.startswith("w.")})
    cfg = {**rk.get("cfg", {}), "stages": stages, "wide": wk["cfg"]["wide"], "merged": f"{refiners_ckpt} + {wide_ckpt}"}
    torch.save({"refiners": sd, "cfg": cfg, "step": wk.get("step")}, out)
    print(f"[gmr_wide] {out}: refiners of {refiners_ckpt}, wide of {wide_ckpt} (step {wk.get('step')}), stages {stages}")


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 5 or sys.argv[1] != "merge":
        sys.exit("usage: gmr_wide.py merge <refiners.pt> <wide.pt> <out.pt> [stages]")
    merge(*sys.argv[2:])
