"""Keyframe idea diagram: results/talk/keyframes.png.

Usage: .venv/bin/python scripts/plot_talk_keyframes.py <folder with the frames of one scene>
Frames in sequence order; every 4th one shown is a keyframe (evenly spaced in index, as in solv3r_keyframe.py).
"""

import glob
import os
import sys

from matplotlib.patches import FancyBboxPatch, Rectangle
from PIL import Image, ImageOps

from plot_style import BLUE, GREY, INK, MUTED, PURPLE, SURFACE, plt

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "talk", "keyframes.png")
frames = sorted(glob.glob(os.path.join(sys.argv[1], "*.jpg")) + glob.glob(os.path.join(sys.argv[1], "*.png")))
assert len(frames) >= 12, f"need 12 frames, found {len(frames)}"
frames = [ImageOps.fit(Image.open(f).convert("RGB"), (400, 300)) for f in frames[:12]]
key = [i for i in range(12) if i % 4 == 0]

fig, ax = plt.subplots(figsize=(13.33, 5.6))
ax.set_xlim(0, 133.3)
ax.set_ylim(0, 56)
ax.axis("off")


def frame(i, x, y, w, color, lw):
    h = w * 0.75
    ax.imshow(frames[i], extent=(x, x + w, y, y + h), aspect="auto", zorder=2)
    ax.add_patch(Rectangle((x, y), w, h, fill=False, ec=color, lw=lw, zorder=3))


def box(x, y, w, h, title, body, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.5", fc=SURFACE, ec=color, lw=2.5))
    ax.text(x + w / 2, y + h * 0.67, title, ha="center", va="center", fontsize=16, color=INK, fontweight="bold")
    ax.text(x + w / 2, y + h * 0.28, body, ha="center", va="center", fontsize=13, color=MUTED)


def arrow(a, b, color=MUTED, ls="-"):
    ax.annotate("", b, a, arrowprops={"arrowstyle": "-|>", "color": color, "lw": 2, "ls": ls, "mutation_scale": 18})


# all views, keyframes marked
for i in range(12):
    frame(i, 1.5 + i * 11, 45, 9.8, BLUE if i in key else GREY, 4 if i in key else 1)
ax.text(1.5, 54.3, "all views, in order  (blue: keyframes)", fontsize=14, color=INK)

# top path: keyframes
for n, i in enumerate(key):
    frame(i, 3 + n * 11, 27, 10, BLUE, 3)
ax.text(19, 37.2, "keyframes", ha="center", fontsize=14, color=BLUE)
arrow((36.5, 30.7), (46, 30.7), BLUE)
box(47, 24, 34, 13.5, "Solv3R, C = 16", "full network", BLUE)
# bottom path: the other views
others = [i for i in range(12) if i not in key]
for n, i in enumerate(others):
    frame(i, 2.5 + (n % 5) * 6.7, 9.5 - (n // 5) * 5.6, 6.3, GREY, 1)
ax.text(19, 20, "other views", ha="center", fontsize=14, color=MUTED)
arrow((36.5, 8), (46, 8))
box(47, 1.5, 34, 13.5, "Solv3R, C ≤ 8", "no update of the keyframes", MUTED)
# the cache links the two
arrow((64, 23.5), (64, 15.8), PURPLE)
ax.text(66, 19.6, "cached K/V (global attention)", va="center", fontsize=14, color=PURPLE)
# output
arrow((82, 30.7), (103, 22.5), BLUE)
arrow((82, 8), (103, 16.5))
box(104, 12.5, 28, 14, "Cameras + depth", "for all views", INK)

fig.subplots_adjust(0, 0, 1, 1)
fig.savefig(OUT, dpi=200)
