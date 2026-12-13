"""Shared look of the experiment figures (the palette and axes of plot_dvlt_tto.py / plot_solv3r_latent_error.py)."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
GREY, DARK, BLUE, PURPLE, ORANGE = "#b8b6b0", "#52514e", "#2a78d6", "#7570b3", "#eb6834"

plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE, "text.color": INK, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID, "font.size": 10})


def clean(ax, axis="y"):
    """Light grid on one axis, no top / right spines, as in the older figures."""
    ax.grid(axis=axis, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def bar_labels(ax, xs, values, fmt="{:.1f}", dy=0.012, color=INK, fontsize=10):
    """Value above every bar; dy is a fraction of the y range."""
    lo, hi = ax.get_ylim()
    for x, v in zip(xs, values):
        ax.text(x, v + dy * (hi - lo), fmt.format(v), ha="center", va="bottom", fontsize=fontsize, color=color)
