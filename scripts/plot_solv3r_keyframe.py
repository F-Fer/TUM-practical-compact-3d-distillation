"""Keyframes + cached localisation, Solv3R, held-out scenes: pose and reconstruction against forward time, and the time against the number of views.

Usage: .venv/bin/python scripts/plot_solv3r_keyframe.py
Reads results/solv3r/study/{keyframe_heldout2,keyframe_heldout_s1,keyframe_f1_heldout,scaling_time}.jsonl and keyframe_f1_heldout/<tag>_tto/metric_results; writes results/figures/solv3r_keyframe.png.
Left: pose AUC@3 after the photometric TTO, the 22 held-out 7-Scenes (5) and ScanNet++ (17) scenes (100 frames each), mean of two TTO seeds. Middle: recon F1 (unposed) after the TTO, the same 22 scenes, mean of the two\ndataset means; the forward times are the same in both panels. Models on the x axis, the metric on the y axis, the mean forward seconds per scene (encode + calls + decode, no image loading, RTX 5090) above every marker. Right: forward time against the number of views (timing only, 50 to 800 views).
"""

import glob
import json
import os
from collections import defaultdict

import numpy as np

import plot_style as S
import matplotlib.pyplot as plt
import matplotlib.ticker

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, "results", "solv3r", "study")


def rows(name):
    return [json.loads(l) for l in open(os.path.join(R, name))]


def cfg(r):
    return ("full", r["C1"]) if r["mode"] == "full" else ("key", r["K"], r["C1"], r["C2"])


KEY = ("key", 48, 16, 8)
K32 = ("key", 32, 16, 4)
ALL = [("full", 4), ("full", 8), ("full", 16)]

# pose: scenes with all three configs in both seeds
by = defaultdict(lambda: defaultdict(dict))
for seed, name in enumerate(("keyframe_heldout2.jsonl", "keyframe_heldout_s1.jsonl")):
    for r in rows(name):
        by[(r["dataset"], r["scene"])][cfg(r)][seed] = r
for seed, name in enumerate(("keyframe_c4_heldout.jsonl", "keyframe_c4_heldout_s1.jsonl")):  # all views at C = 4 and 32:16:4 (scripts/slurm_solv3r_c4_heldout.sh)
    for r in rows(name):
        by[(r["dataset"], r["scene"])][cfg(r)][seed] = r
scenes = [s for s in by if s[0] in ("7scenes", "scannetpp") and all(c in by[s] and len(by[s][c]) == 2 for c in ALL + [K32, KEY])]  # the scenes of the F1 panel
pose = {c: (np.mean([100 * np.mean([by[s][c][k]["tto"]["auc03"] for k in (0, 1)]) for s in scenes]), np.mean([np.mean([by[s][c][k]["fwd_s"] for k in (0, 1)]) for s in scenes])) for c in ALL + [K32, KEY]}
print(f"pose: {len(scenes)} scenes", {c: tuple(round(x, 2) for x in v) for c, v in pose.items()})

# F1: held-out 7-Scenes + ScanNet++, same scenes for all three
f1_rows = defaultdict(dict)
for r in rows("keyframe_f1_heldout.jsonl"):
    f1_rows[(r["dataset"], r["scene"])][cfg(r)] = r


def f1_of(tag):
    out = {}
    for f in glob.glob(os.path.join(R, "keyframe_f1_heldout", f"{tag}_tto", "metric_results", "*_recon_unposed.json")):
        ds = os.path.basename(f).split("_")[0]
        d = json.load(open(f))
        d.pop("mean", None)
        out[ds] = {k: v["fscore"] for k, v in d.items() if isinstance(v, dict) and "fscore" in v}
    return out


tags = {("full", 4): "full4", ("full", 8): "full8", ("full", 16): "full16", K32: "key32_16_4", KEY: "key48_16_8"}
F = {c: f1_of(t) for c, t in tags.items()}
common = {ds: set.intersection(*[set(F[c][ds]) for c in tags]) for ds in ("7scenes", "scannetpp")}
f1 = {}
for c in tags:
    mean = np.mean([100 * np.mean([F[c][ds][s] for s in common[ds]]) for ds in common])
    f1[c] = (mean, pose[c][1])  # the same scenes as the pose panel, hence the same forward times
assert {(ds, sc) for ds in common for sc in common[ds]} == set(scenes), "pose and F1 panels must use the same scenes"
print(f"F1: {sum(len(v) for v in common.values())} scenes", {c: tuple(round(x, 2) for x in v) for c, v in f1.items()})

fig, axes = plt.subplots(1, 3, figsize=(17, 4.6))
COLUMNS = [(("full", 4), "All views\nC = 4", S.GREY), (("full", 8), "All views\nC = 8", S.GREY), (("full", 16), "All views\nC = 16", S.GREY), (K32, "32 keyframes\n+ 4 cached\ncalls", S.BLUE), (KEY, "48 keyframes\n+ 8 cached\ncalls", S.BLUE)]
for ax, title, data, ylim in ((axes[0], "Pose AUC@3 (%), 22 held-out scenes", pose, (0, 100)), (axes[1], "Recon F1, unposed (%), 22 held-out scenes", f1, (0, 100))):
    COLS = [t for t in COLUMNS if t[0] in data]
    x = np.arange(len(COLS))
    have = [True] * len(COLS)
    ax.scatter(x[have], [data[c][0] for (c, _, _), h in zip(COLS, have) if h], s=70, color=[col for (_, _, col), h in zip(COLS, have) if h], zorder=3, edgecolor=S.SURFACE, linewidth=1.2)
    for xi, (c, _, _) in zip(x, COLS):
        d = 0.03 * (ylim[1] - ylim[0])
        ax.text(xi, data[c][0] + d, f"{data[c][1]:.1f} s", ha="center", va="bottom", fontsize=9, color=S.INK, zorder=4, bbox=dict(boxstyle="square,pad=0.1", fc=S.SURFACE, ec="none"))
        ax.text(xi, data[c][0] - d, f"{data[c][0]:.1f}", ha="center", va="top", fontsize=9, color=S.INK, zorder=4, bbox=dict(boxstyle="square,pad=0.1", fc=S.SURFACE, ec="none"))
    ax.set_xticks(x, [n for _, n, _ in COLS], fontsize=8.5)
    ax.set_xlim(-0.6, len(COLS) - 0.4)
    ax.set_ylim(*ylim)
    ax.set_title(title, fontsize=10, color=S.INK)
    S.clean(ax)
sc = {m: sorted((r for r in rows("scaling_time.jsonl") if r["method"] == m and not r.get("oom")), key=lambda r: r["S"]) for m in ("full", "key")}
ax = axes[2]
ax.plot([r["S"] for r in sc["full"]], [r["fwd_s"] for r in sc["full"]], color=S.GREY, lw=2, marker="o", ms=5, mec=S.SURFACE, mew=1.2)
ax.plot([r["S"] for r in sc["key"]], [r["fwd_s"] for r in sc["key"]], color=S.BLUE, lw=1.5, marker="o", ms=5, mec=S.SURFACE, mew=1.2)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xticks([50, 100, 200, 400, 800])
ax.set_yticks([1, 3, 10, 30, 100])
for axis in (ax.xaxis, ax.yaxis):
    axis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    axis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.set_xlabel("number of views")
ax.set_title("Forward time per scene (s)", fontsize=10, color=S.INK)
ax.minorticks_off()
S.clean(ax)
from matplotlib.lines import Line2D
handles = [Line2D([], [], marker="o", ls="none", color=S.GREY, ms=7), Line2D([], [], marker="o", ls="none", color=S.BLUE, ms=7), Line2D([], [], color=S.SURFACE)]
fig.legend(handles, ["all views", "keyframes + cached calls", "above a marker: forward time per scene (s), below: the score"], loc="lower center", ncol=3, frameon=False, fontsize=9)
fig.tight_layout(rect=(0, 0.08, 1, 1))
out = os.path.join(ROOT, "results", "figures", "solv3r_keyframe.png")
fig.savefig(out, dpi=150)
print(out)
