"""Camera vs depth share of the recon F1 after the TTO: per model, F1 of the feed-forward start, of its depth with GT cameras, of the TTO and of the TTO depth with GT cameras.

Usage: .venv/bin/python scripts/plot_tto_f1_split.py   (reads results/tto_split/summary.json from the scoring of scripts/tto_f1_split.py; writes results/figures/tto_f1_split.png)
All 18 dev scenes with an F1 (HiRoom 10, 7-Scenes 2, ScanNet++ 3, ETH3D 3), unposed recon.
"""

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S = json.load(open(os.path.join(ROOT, "results", "tto_split", "summary.json")))
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
ARMS = [("start", "feed-forward", "#9a9994"), ("pred_gtcam", "feed-forward depth + GT cameras", "#c9c7c0"), ("tto", "photometric TTO", "#eb6834"), ("tto_gtcam", "TTO depth + GT cameras", "#f2b194")]
MODELS = [("DA3-SMALL", "DA3-S"), ("DA3-BASE", "DA3-B"), ("DA3-LARGE-1.1", "DA3-L"), ("dvlt", "DéjàView")]
plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE, "text.color": INK, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID, "font.size": 10})
fig, ax = plt.subplots(figsize=(9, 4.6))
w = 0.2
for j, (arm, label, color) in enumerate(ARMS):
    xs = [i + (j - 1.5) * w for i in range(len(MODELS))]
    ys = [S[m][arm] for m, _ in MODELS]
    ax.bar(xs, ys, width=w * 0.92, color=color, label=label)
    for x, y in zip(xs, ys):
        ax.annotate(f"{y:.0f}", (x, y), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8, color=INK)
ax.set_xticks(range(len(MODELS)), [n for _, n in MODELS])
ax.set_ylim(0, 100)
ax.set_title("Recon F1, unposed (%), 18 dev scenes (HiRoom, 7-Scenes, ScanNet++, ETH3D)", fontsize=10, color=INK)
ax.grid(axis="y", color=GRID, lw=0.8)
ax.set_axisbelow(True)
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False, fontsize=8.5)
fig.tight_layout(rect=(0, 0.08, 1, 1))
fig.savefig(os.path.join(ROOT, "results", "figures", "tto_f1_split.png"), dpi=150)
print("wrote tto_f1_split.png")
