"""Pipeline diagram for the midterm talk: results/talk/pipeline.png.

Usage: .venv/bin/python scripts/plot_talk_pipeline.py
"""

import os

from matplotlib.patches import FancyBboxPatch

from plot_style import BLUE, INK, MUTED, ORANGE, PURPLE, SURFACE, plt

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "talk", "pipeline.png")

fig, ax = plt.subplots(figsize=(13.33, 3.6))
ax.set_xlim(0, 133.3)
ax.set_ylim(0, 36)
ax.axis("off")


def box(x, w, title, body, color):
    ax.add_patch(FancyBboxPatch((x, 8), w, 18, boxstyle="round,pad=0,rounding_size=1.5", fc=SURFACE, ec=color, lw=2.2))
    ax.text(x + w / 2, 21.5, title, ha="center", va="center", fontsize=13.5, color=INK, fontweight="bold")
    ax.text(x + w / 2, 13.8, body, ha="center", va="center", fontsize=11.5, color=MUTED, linespacing=1.5)


def arrow(x0, x1):
    ax.annotate("", (x1, 17), (x0, 17), arrowprops={"arrowstyle": "-|>", "color": MUTED, "lw": 1.8, "mutation_scale": 16})


ax.text(1, 17, "Images\n(unposed)", ha="left", va="center", fontsize=12.5, color=INK)
boxes = [(14, 52, "Faster start", "fast image loading → Solv3R on keyframes,\nother views from cached calls", BLUE),
         (70, 28, "Guided match\nrefinement", "predicted geometry\n→ learned refiner\n→ bundle adjustment", PURPLE),
         (102, 19, "Depth TTO", "photometric,\ncameras\nfixed", ORANGE)]
end = 10
for x, w, title, body, color in boxes:
    arrow(end + 0.5, x - 0.5)
    box(x, w, title, body, color)
    end = x + w
arrow(end + 0.5, end + 4)
ax.text(end + 4.5, 17, "Cameras\n+ depth", ha="left", va="center", fontsize=12.5, color=INK)

for x0, x1, label, color in [(14, 66, "cheaper initial prediction", BLUE), (70, 121, "test-time refinement", PURPLE)]:
    ax.plot([x0, x0, x1, x1], [28.5, 30, 30, 28.5], color=color, lw=1.5)
    ax.text((x0 + x1) / 2, 32.5, label, ha="center", va="center", fontsize=13, color=color)

fig.subplots_adjust(0, 0, 1, 1)
fig.savefig(OUT, dpi=200)
