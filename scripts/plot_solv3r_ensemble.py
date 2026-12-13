"""Camera averaging of two models before the photometric TTO: error correlation, pose and reconstruction.

Usage: .venv/bin/python scripts/plot_solv3r_ensemble.py
Reads results/solv3r/study/{error_correlation_dev.json, ensemble_weighted_heldout.jsonl, ensemble_heldout_s1.jsonl, ens_f1, ens_f1b}; writes results/figures/solv3r_ensemble.png.
Left: correlation of the camera rotation errors of the models (pooled over the cameras of the 22 dev scenes). Middle: pose AUC@3 after the TTO on the 59 held-out scenes, mean of two TTO seeds, single models
(grey) against the average of the cameras of two models (blue). Right: recon F1 (unposed) after the TTO on the 18 dev F1 scenes: the single models, the average with the base's depth and with the fused depth.
"""

import glob
import json
import os

import numpy as np

import plot_style as S
import matplotlib
import matplotlib.colors
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, "results", "solv3r", "study")
NAMES = {"S16": "Solv3R", "V12": "DéjàView", "L": "DA3-Large", "G": "DA3-Giant"}

# error correlation (dev, pooled rotation errors)
corr = json.load(open(os.path.join(R, "error_correlation_dev.json")))["pairs"]
order = ["V12", "S16", "L", "G"]
M = np.eye(4)
for i, a in enumerate(order):
    for j, b in enumerate(order):
        if i != j:
            M[i, j] = (corr.get(f"{a}-{b}") or corr[f"{b}-{a}"])["rho_rot"]

# held-out pose, two seeds
held = {}
for seed, name in enumerate(("ensemble_weighted_heldout.jsonl", "ensemble_heldout_s1.jsonl")):
    for line in open(os.path.join(R, name)):
        r = json.loads(line)
        held.setdefault((r["dataset"], r["scene"]), {})[seed] = r
keys = [k for k in held if len(held[k]) == 2]


def pose(n):
    return np.mean([100 * np.mean([(held[k][s]["single"].get(n) or held[k][s]["ens"][n])["tto"]["auc03"] for s in (0, 1)]) for k in keys])


singles = ["S16", "L", "G"]
sets = ["S16+L", "S16+G"]
print(f"pose: {len(keys)} scenes", {n: round(pose(n), 1) for n in singles + sets})


def f1_of(folder, tag):
    out = {}
    for f in glob.glob(os.path.join(R, folder, f"{tag}_tto", "metric_results", "*_recon_unposed.json")):
        ds = os.path.basename(f).split("_")[0]
        d = json.load(open(f))
        d.pop("mean", None)
        out[ds] = {k: v["fscore"] for k, v in d.items() if isinstance(v, dict) and "fscore" in v}
    return out


F = {"S16": f1_of("ens_f1", "S16"), "L": f1_of("ens_f1b", "L"), "G": f1_of("ens_f1b", "G"), "S16+L": f1_of("ens_f1b", "S16_L"), "S16+L*": f1_of("ens_f1b", "S16_LD"), "S16+G": f1_of("ens_f1b", "S16_G"), "S16+G*": f1_of("ens_f1b", "S16_GD")}
dss = ["hiroom", "7scenes", "scannetpp", "eth3d"]
common = {ds: set.intersection(*[set(F[t][ds]) for t in F]) for ds in dss}
f1 = {t: np.mean([100 * np.mean([F[t][ds][s] for s in common[ds]]) for ds in dss]) for t in F}
print(f"F1: {sum(len(v) for v in common.values())} scenes", {t: round(v, 1) for t, v in f1.items()})

FULL = {"S16": "Solv3R", "V12": "DéjàView", "L": "DA3-Large", "G": "DA3-Giant"}
# forward seconds per scene on the RTX 5090 (dev means of the benchmark timings, results/solv3r/time5090.json and knowledge/evaluation.md) and peak GPU memory in GiB
# (Solv3R: time5090.json; DA3: mean over the benchmark, run_bench.py logs). A set runs its members one after the other on one GPU: the time is the sum, the peak memory the larger member's.
# (Run in parallel on one GPU each, the time would be the max, 1.6 s for Solv3R + DA3-Large, and the memory the sum, 8.9 GiB; not shown, not measured.)
FWD = {"S16": 1.36, "V12": 1.10, "L": 1.60, "G": 3.10}
MEM = {"S16": 3.5, "V12": 3.9, "L": 5.4, "G": 10.1}


def cost(label):
    return sum(FWD[m] for m in label.replace("*", "").split("+"))


def peak(label):
    return max(MEM[m] for m in label.replace("*", "").split("+"))


def stack(label):
    """Model names on separate lines, so that the labels under the axis never overlap."""
    return "\n+ ".join(FULL[m] for m in label.split("+"))


def dots(ax, labels, values, times, colors, ylim, title, hollow=None, gap=0.5, mems=None):
    """Vertical dot plot, the y axis from 0: models on the x axis, the metric on the y axis, the forward time above every column and the score below every marker.
    hollow: optional second value per column (None = none): the averaged models with the depth of the base model only, a hollow marker beside the filled one."""
    x = 1.2 * (np.arange(len(labels)) + np.r_[np.zeros(sum(c == S.GREY for c in colors)), np.ones(sum(c != S.GREY for c in colors)) * gap])
    d = 0.03 * (ylim[1] - ylim[0])
    off = 0.28
    top = []
    for i, (xi, v, c) in enumerate(zip(x, values, colors)):
        h = hollow[i] if hollow is not None else None
        if h is None:
            ax.scatter([xi], [v], s=70, color=c, zorder=3, edgecolor=S.SURFACE, linewidth=1.2)
            ax.text(xi, v - d, f"{v:.1f}", ha="center", va="top", fontsize=9, color=S.INK, bbox=dict(boxstyle="square,pad=0.1", fc=S.SURFACE, ec="none"))
            top.append(v)
        else:
            ax.scatter([xi + off], [v], s=70, color=c, zorder=3, edgecolor=S.SURFACE, linewidth=1.2)
            ax.text(xi + off, v - d, f"{v:.1f}", ha="center", va="top", fontsize=9, color=S.INK, bbox=dict(boxstyle="square,pad=0.1", fc=S.SURFACE, ec="none"))
            ax.scatter([xi - off], [h], s=70, facecolor=S.SURFACE, edgecolor=S.BLUE, linewidth=1.8, zorder=3)
            ax.text(xi - off, h - d, f"{h:.1f}", ha="center", va="top", fontsize=9, color=S.INK, bbox=dict(boxstyle="square,pad=0.1", fc=S.SURFACE, ec="none"))
            top.append(max(v, h))
    for xi, v, t, m in zip(x, top, times, mems):
        ax.text(xi, v + d, f"{t:.1f} s · {m:.1f} GiB", ha="center", va="bottom", fontsize=9, color=S.INK, bbox=dict(boxstyle="square,pad=0.1", fc=S.SURFACE, ec="none"))
    ax.set_xticks(x, labels, fontsize=8)
    ax.set_xlim(x[0] - 0.7, x[-1] + 0.7)
    ax.set_ylim(*ylim)
    ax.set_title(title, fontsize=10, color=S.INK)
    S.clean(ax)


fig, axes = plt.subplots(1, 3, figsize=(19, 5.0), gridspec_kw={"width_ratios": [0.8, 1.4, 1.4]})
# error correlation of the camera rotations (matrix, as before)
ax = axes[0]
ax.imshow(M, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("rho", [S.SURFACE, S.BLUE]), vmin=0, vmax=1)
for i in range(4):
    for j in range(4):
        ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=10, color="white" if M[i, j] > 0.6 else S.INK)
ax.set_xticks(range(4), [FULL[m] for m in order], fontsize=9, rotation=30, ha="right")
ax.set_yticks(range(4), [FULL[m] for m in order], fontsize=9)
ax.tick_params(length=0)
for sp in ax.spines.values():
    sp.set_visible(False)
ax.set_title("Error correlation of the camera rotations", fontsize=10, color=S.INK)
ax.set_anchor("N")

cols = singles + sets
labels = [stack(n) for n in cols]
colors = [S.GREY] * len(singles) + [S.BLUE] * len(sets)
times = [cost(n) for n in cols]
mems = [peak(n) for n in cols]
dots(axes[1], labels, [pose(n) for n in cols], times, colors, (0, 100), "Pose AUC@3 (%), 59 held-out scenes", mems=mems)
dots(axes[2], labels, [f1[n + "*"] if n + "*" in f1 else f1[n] for n in cols], times, colors, (0, 100), "Recon F1, unposed (%), 18 dev scenes", mems=mems)
from matplotlib.lines import Line2D
handles = [Line2D([], [], marker="o", ls="none", color=S.GREY, ms=7), Line2D([], [], marker="o", ls="none", color=S.BLUE, ms=7),
           Line2D([], [], color=S.SURFACE)]
fig.legend(handles, ["single model", "models averaged (cameras and depth maps)", "above a column: forward time per scene · peak memory, below a marker: the score"],
           loc="lower center", ncol=3, frameon=False, fontsize=9)
fig.tight_layout(rect=(0, 0.07, 1, 1))
out = os.path.join(ROOT, "results", "figures", "solv3r_ensemble.png")
fig.savefig(out, dpi=150)
print(out)
