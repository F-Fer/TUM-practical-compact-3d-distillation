"""Pose AUC@3 against time per scene for the midterm slide "GMR reaches the goal, even from a compact model": GMR and
RoMa v2 + BA from DéjàView and DA3-SMALL, GLUEMAP with the same starts, COLMAP and the models alone. Colour = method (the
deck's code: purple GMR, orange matching from scratch, blue the model alone), marker and line style = start model.
Reads results/gmr/roma_compute.md like plot_gmr_roma_bars.py; writes <out>.png (300 dpi) and <out>.pdf.

PLOT_FONTS=<dir with Arimo .ttf> uv run scripts/plot_gmr_roma_time.py [--out results/gmr/roma_vs_gmr_time]
"""
import argparse
import glob
import logging
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullLocator

from plot_gmr_roma_bars import INK, MUTED, ORANGE, PURPLE, REPO, read_rows

BLUE, GRID = "#2a78d1", "#e3e6ec"
STARTS = [("DéjàView", "o", "-"), ("DA3-SMALL", "D", "--")]  # start model, marker, line style
VERSIONS = ["turbo", "fast", "base", "precise"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default=f"{REPO}/results/gmr/roma_compute.md")
    ap.add_argument("--out", default=f"{REPO}/results/gmr/roma_vs_gmr_time")
    a = ap.parse_args()
    rows = read_rows(a.table)
    pt = lambda r: (float(r["total s"]), float(r["AUC@3"]))

    from matplotlib import font_manager

    for d in filter(None, os.environ.get("PLOT_FONTS", "").split(":")):
        for f in glob.glob(os.path.join(d, "*.ttf")):
            font_manager.fontManager.addfont(f)
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Arimo", "Liberation Sans", "DejaVu Sans"],
                         "font.size": 13})
    fig, ax = plt.subplots(figsize=(10, 5.6), dpi=300)
    fig.subplots_adjust(left=0.09, right=0.98, top=0.97, bottom=0.12)
    ms = {"o": 8, "D": 7, "^": 10, "s": 8.5}
    ring = dict(markeredgecolor="white", markeredgewidth=1.5)

    def series(xy, col, mk, ls, z):
        x, y = zip(*xy)
        ax.plot(x, y, ls, color=col, lw=2.2, marker=mk, ms=ms[mk], zorder=z, **ring)

    for model, mk, ls in STARTS:
        series([pt(rows[(model, "RoMa + BA", v)]) for v in VERSIONS], ORANGE, mk, ls, 3)
        series([pt(rows[(model, "GMR", v)]) for v in VERSIONS], PURPLE, mk, ls, 4)
        x, y = pt(rows[(model, "feed-forward", "alone")])
        ax.plot(x, y, mk, ms=ms[mk] + 1, mfc="white", mec=BLUE, mew=2.2, zorder=5)
        ax.annotate(f"{model} alone", (x, y), xytext=(9, 0), textcoords="offset points", va="center", color=INK)
        x, y = pt(rows[(model, "GLUEMAP", "")])
        ax.plot(x, y, "^", color=ORANGE, ms=ms["^"], zorder=5, **ring)
        ax.annotate(f"GLUEMAP ({model})", (x, y), xytext=(9, 0), textcoords="offset points", va="center", color=INK)
    x, y = pt(rows[("–", "COLMAP", "incremental")])
    ax.plot(x, y, "s", color=ORANGE, ms=ms["s"], zorder=5, **ring)
    ax.annotate("COLMAP", (x, y), xytext=(0, -9), textcoords="offset points", ha="center", va="top", color=INK)
    # the two GMR lines get direct labels at their slowest version
    for model, dy in (("DéjàView", 7), ("DA3-SMALL", -2)):
        x, y = pt(rows[(model, "GMR", "precise")])
        ax.annotate(f"{model} + GMR", (x, y), xytext=(10, dy), textcoords="offset points", va="center", color=INK,
                    fontweight="bold")

    ax.set_xscale("log")
    ax.set_xlim(0.25, 3000)
    ax.set_ylim(8, 90)
    ticks = [0.5, 1, 3, 10, 30, 100, 300, 1000]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels([f"{t:g} s" for t in ticks])
    ax.set_yticks([20, 40, 60, 80])
    ax.grid(axis="y", color=GRID, lw=1)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#9aa2ae")
    ax.tick_params(colors=INK, labelsize=12.5)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Time per scene (forward pass + refinement, RTX 5090, image loading excluded)", color=MUTED, fontsize=12.5)
    ax.set_ylabel("Pose AUC@3 (%), 81 scenes", color=MUTED, fontsize=12.5)

    # legend inside the plot, in the empty lower right: colour = method, marker / line = start model
    L = lambda **k: Line2D([], [], **k)
    handles = [L(color=PURPLE, lw=2.2, marker="o", ms=7, **ring), L(color=ORANGE, lw=2.2, marker="o", ms=7, **ring), L(ls="", marker="^", color=ORANGE, ms=9), L(ls="", marker="s", color=ORANGE, ms=8),
               (L(ls="", marker="o", mfc="white", mec=BLUE, mew=2, ms=8), L(ls="", marker="D", mfc="white", mec=BLUE, mew=2, ms=7)),
               L(color=MUTED, lw=2.2, ls="-", marker="o", ms=7, **ring), L(color=MUTED, lw=2.2, ls="--", marker="D", ms=6, **ring)]
    labels = ["GMR (ours)", "RoMa v2 + BA", "GLUEMAP", "COLMAP (no model)", "model alone", "from DéjàView",
              "from DA3-SMALL"]
    leg = ax.legend(handles, labels, handler_map={tuple: HandlerTuple(ndivide=None, pad=0.6)}, ncol=2, loc="lower right",
                    bbox_to_anchor=(1.0, 0.03), frameon=True, fontsize=12.5, handlelength=3.6, columnspacing=1.6,
                    borderpad=0.8, labelspacing=0.55)
    leg.get_frame().set(edgecolor=GRID, facecolor="white", linewidth=1)

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(f"{a.out}.{ext}", facecolor="white")
    print(f"{a.out}.png / .pdf")


if __name__ == "__main__":
    main()
