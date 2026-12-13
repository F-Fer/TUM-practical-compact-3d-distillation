"""Per scene: pose quality of the start against after the photometric TTO (T = 25), 22 dev scenes x 5 models (DA3-S / B / L / G-1.1, DéjàView K = 12), 110 points.

Usage: .venv/bin/python scripts/plot_tto_scene_gain.py   (reads results/pba_scene/<model>/<dataset>_pba.json, writes results/figures/tto_scene_gain.png)
Left: AUC@3, right: AUC@30 of the scene (the per-scene AUC of its relative poses). A point above the dashed diagonal is a scene the TTO improved.
"""

import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = [("DA3-SMALL", "DA3-S", "#eb6834"), ("DA3-BASE", "DA3-B", "#2a78d6"), ("DA3-LARGE-1.1", "DA3-L", "#7570b3"), ("DA3-GIANT-1.1", "DA3-G", "#3a9a5b"), ("dvlt", "DéjàView", "#52514e")]
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE, "text.color": INK, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID, "font.size": 10})
fig, axes = plt.subplots(1, 2, figsize=(11, 5))
count = 0
for ax, key, title in zip(axes, ("auc03", "auc30"), ("Pose AUC@3 per scene (%)", "Pose AUC@30 per scene (%)")):
    for m, label, color in MODELS:
        xs, ys = [], []
        for f in glob.glob(os.path.join(ROOT, "results", "pba_scene", m, "*_pba.json")):
            for k, v in json.load(open(f)).items():
                if k != "mean":
                    xs.append(100 * v[key + "_init"])
                    ys.append(100 * v[key])
        assert len(xs) == 22, (m, len(xs))
        count = max(count, len(xs))
        ax.plot(xs, ys, "o", color=color, ms=4.5, alpha=0.75, mec=SURFACE, mew=0.6, label=label)
    ax.plot([0, 100], [0, 100], color=MUTED, lw=1, ls="--")
    ax.set_xlim(-2, 102)
    ax.set_ylim(-2, 102)
    ax.set_xlabel("start (feed-forward)")
    ax.set_ylabel("after the TTO")
    ax.set_title(title, fontsize=10, color=INK)
    ax.set_aspect("equal")
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=5, frameon=False, fontsize=9)
fig.tight_layout(rect=(0, 0.06, 1, 1))
fig.savefig(os.path.join(ROOT, "results", "figures", "tto_scene_gain.png"), dpi=150)
print("wrote tto_scene_gain.png")
