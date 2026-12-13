"""Motivation slide: existing methods are either fast or precise. results/talk/motivation.png.

Usage: .venv/bin/python scripts/plot_talk_motivation.py
Reads results/talk/gmr_compute.md (81 pose scenes, RTX 5090); no result of ours is in it.
"""

import os

from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

from plot_style import BLUE, INK, MUTED, ORANGE, PURPLE, clean, plt

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "talk")
rows = {}
for line in open(os.path.join(ROOT, "gmr_compute.md")):
    c = [x.strip() for x in line.strip().strip("|").split("|")]
    if len(c) >= 8 and c[0] not in ("model", "---"):
        rows[c[0], c[1], c[2]] = (float(c[3]), float(c[5]))

fig, ax = plt.subplots(figsize=(13.33, 5.4))
groups = [("feed-forward: fast, less precise", BLUE, [(("DA3-SMALL", "feed-forward", "alone"), "DA3-Small", (14, -4), "left"),
                                                      (("DéjàView", "feed-forward", "alone"), "DéjàView", (0, -24), "center")]),
          ("matching + optimization: precise, slow", ORANGE, [(("DéjàView", "RoMa + BA", "turbo"), "RoMa v2 + BA", (0, 12), "center"),
                                                              (("–", "COLMAP", "incremental"), "COLMAP", (0, -24), "center"),
                                                              (("DéjàView", "GLUEMAP", ""), "GLUEMAP", (0, 12), "center")])]
for name, color, points in groups:
    for i, (key, label, off, ha) in enumerate(points):
        x, y = rows[key]
        ax.plot(x, y, "o", ms=14, color=color, label=name if i == 0 else None)
        ax.annotate(f"{label}  {y:.0f}", (x, y), off, textcoords="offset points", ha=ha, fontsize=14, color=INK)
ax.add_patch(FancyBboxPatch((0.45, 79), 3.6, 17, boxstyle="square,pad=0", fc="none", ec=PURPLE, lw=2.5, ls="--"))
ax.text(1.35, 87.5, "goal: fast and precise", ha="center", va="center", fontsize=17, color=PURPLE, fontweight="bold")
ax.set_xscale("log")
ax.set_xlim(0.25, 600)
ax.set_ylim(0, 100)
ax.xaxis.set_major_locator(FixedLocator([0.5, 1, 3, 10, 30, 100, 300]))
ax.xaxis.set_minor_locator(NullLocator())
ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g} s"))
ax.tick_params(labelsize=14)
ax.set_xlabel("time per scene", fontsize=14, color=MUTED)
ax.set_ylabel("pose AUC@3 (%)", fontsize=14)
clean(ax)
fig.legend(loc="lower center", ncol=2, frameon=False, fontsize=14)
fig.tight_layout(rect=(0, 0.08, 1, 1))
fig.savefig(os.path.join(ROOT, "motivation.png"), dpi=200)
