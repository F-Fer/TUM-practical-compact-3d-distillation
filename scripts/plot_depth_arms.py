"""Depth-TTO arms against the base TTO (results/depth_arms/summary.json from the scoring of scripts/slurm_depth_arms.sh): change of recon F1 (18 dev scenes) and DTU-49 Chamfer (4 scenes), one dot per model.

Usage: .venv/bin/python scripts/plot_depth_arms.py  -> results/figures/depth_arms.png
Arms: confidence filter, multi-view consistency filter, per-pixel refinement (cameras frozen), depth-only polish with 16 cells, 12 / 16 cells jointly with the poses (24 / 32 cells ran out of memory on the 100-frame scenes: not shown).
"""

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def score(m, a):
    """Mean F1 (points) over the 18 dev scenes and mean DTU-49 Chamfer (mm) over 4 scenes of one arm; None unless every scene is there."""
    d = os.path.join(ROOT, "results", "depth_arms", m, a, "metric_results")
    f = []
    try:
        for ds in ("hiroom", "7scenes", "scannetpp", "eth3d"):
            f += [v["fscore"] for k, v in json.load(open(f"{d}/{ds}_recon_unposed.json")).items() if k != "mean"]
        c = [v["overall"] for k, v in json.load(open(f"{d}/dtu_recon_unposed.json")).items() if k != "mean"]
    except FileNotFoundError:
        return None
    return (100 * sum(f) / len(f), sum(c) / len(c)) if len(f) == 18 and len(c) == 4 else None


MODELS = [("DA3-SMALL", "DA3-S", "#eb6834"), ("DA3-BASE", "DA3-B", "#2a78d6"), ("DA3-LARGE-1.1", "DA3-L", "#7570b3"), ("solv3r_C8", "Solv3R C=8", "#3a9a5b"), ("solv3r_C16", "Solv3R C=16", "#b8860b")]
ARMS = [("conf0.05", "confidence\nfilter 5 %"), ("geo0.01_2", "consistency\nfilter"), ("free-w_prior=1-w_tv=1", "per-pixel\nrefinement"), ("polish_g16", "depth-only\npolish, 16 cells"), ("joint_g12", "12 cells\n(with poses)"), ("joint_g16", "16 cells\n(with poses)"), ("sparse_frame", "sparse\nper-frame scale"), ("g16_sparse_frame", "16 cells +\nsparse scale")]
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE, "text.color": INK, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID, "font.size": 10})
fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
for ax, idx, title in ((axes[0], 0, "Recon F1, change (points), 18 dev scenes"), (axes[1], 1, "DTU-49 Chamfer, change (%, lower is better), 4 scenes")):
    for m, label, color in MODELS:
        base = score(m, "base")[idx]
        xs, ys = [], []
        for i, (a, _) in enumerate(ARMS):
            r = score(m, a)
            if r:
                xs.append(i)
                ys.append(r[idx] - base if idx == 0 else 100 * (r[idx] / base - 1))
        ax.plot(xs, ys, "o", color=color, ms=6, mec=SURFACE, mew=1, label=label)
    ax.axhline(0, color=MUTED, lw=1)
    ax.set_xticks(range(len(ARMS)), [n for _, n in ARMS], fontsize=7)
    ax.set_title(title, fontsize=10, color=INK)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=5, frameon=False, fontsize=9)
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig(os.path.join(ROOT, "results", "figures", "depth_arms.png"), dpi=150)
print("wrote depth_arms.png")
