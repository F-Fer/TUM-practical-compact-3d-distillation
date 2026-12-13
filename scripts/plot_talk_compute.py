"""Slide version of Finn's compute plot: pose AUC@3 and recon F1 against time per scene, one image per build step.

Usage: .venv/bin/python scripts/plot_talk_compute.py
Reads results/talk/gmr_compute.md (copy of Finn's results/gmr/roma_compute.md, 81 pose scenes, RTX 5090) and writes
results/talk/compute_{1_feedforward,2_baselines,3_ours}.png with identical axes.
"""

import os

from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

from plot_style import BLUE, DARK, INK, MUTED, PURPLE, SURFACE, clean, plt

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "talk")
YELLOW = "#eda100"  # DéjàView, as in Finn's plot
MODELS = [("DéjàView", YELLOW), ("DA3-SMALL", BLUE)]


def read_table(path):
    rows = {}
    for line in open(path):
        c = [x.strip() for x in line.strip().strip("|").split("|")]
        if len(c) < 8 or c[0] in ("model", "---"):
            continue
        model, method, setting, total, _, auc3, _, f1 = c[:8]
        rows[model, method, setting] = (float(total), float(auc3), None if f1 in ("–", "") else float(f1))
    return rows


def draw(rows, step, name, hole=False):
    fig, axes = plt.subplots(1, 2, figsize=(13.33, 5.6))
    for ax, (title, i, ylim) in zip(axes, [("Pose AUC@3 (%), 81 scenes", 1, (4, 90)), ("Recon F1 (%), 4 datasets", 2, (25, 80))]):
        for model, color in MODELS:
            x, *y = rows[model, "feed-forward", "alone"]
            ax.plot(x, y[i - 1], "o", ms=11, mfc=SURFACE, mec=color, mew=2.8)
            ax.annotate(f"{y[i - 1]:.1f}", (x, y[i - 1]), (0, -20), textcoords="offset points", ha="center", color=INK, fontsize=12)
            for method, marker, ls, first in [("RoMa + BA", "o", "-", 2), ("GMR", "D", "--", 3)]:
                if step < first:
                    continue
                pts = [rows[model, method, s] for s in ("turbo", "fast", "base", "precise")]
                ax.plot([p[0] for p in pts], [p[i] for p in pts], marker=marker, ls=ls, color=color, lw=2.2, ms=8, mec=SURFACE, mew=1)
                best = max(pts, key=lambda p: p[i])
                ax.annotate(f"{best[i]:.1f}", (best[0], best[i]), (-24, 7) if (model, method, i) == ("DA3-SMALL", "GMR", 1) else (0, 9), textcoords="offset points", ha="center", color=INK, fontsize=12)
        if step >= 2 and i == 1:  # F1 of COLMAP / GLUEMAP was not computed
            for key, marker, color, label, off, ha in [(("–", "COLMAP", "incremental"), "s", DARK, "COLMAP", (0, -34), "center"),
                                                       (("DéjàView", "GLUEMAP", ""), "^", YELLOW, "GLUEMAP", (0, 10), "center"),
                                                       (("DA3-SMALL", "GLUEMAP", ""), "^", BLUE, "GLUEMAP", (0, -19), "center")]:
                x, y, _ = rows[key]
                ax.plot(x, y, marker, ms=10, color=color, mec=SURFACE, mew=1)
                ax.annotate(f"{label} {y:.1f}", (x, y), off, textcoords="offset points", ha=ha, color=INK, fontsize=12)
        ax.set_xscale("log")
        ax.set_xlim(0.27, 600)
        ax.xaxis.set_major_locator(FixedLocator([0.5, 1, 3, 10, 30, 100, 300]))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.set_ylim(*ylim)
        ax.set_title(title, fontsize=15)
        ax.set_xlabel("seconds per scene (forward + refinement, without image loading)", fontsize=12)
        ax.tick_params(labelsize=12)
        clean(ax)

    def key(label, **kw):
        return Line2D([], [], label=label, **{"color": MUTED, "lw": 0, "ms": 9, **kw})

    handles = [key(m, color=c, marker="o") for m, c in MODELS]
    handles.append(key("model alone", marker="o", mfc=SURFACE, mec=MUTED, mew=2.4))
    if step >= 2:
        handles.append(key("RoMa v2 + BA", marker="o", lw=2.2))
    if step >= 3:
        handles.append(key("GMR (ours)", marker="D", lw=2.2, ls="--"))
    if hole:  # the merged pipeline is not run yet: a legend entry only, no point
        handles.append(key("ours (merged): TBD", marker="*", ms=13, color=PURPLE))
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, fontsize=13)
    fig.tight_layout(rect=(0, 0.09, 1, 1), w_pad=3)
    fig.savefig(os.path.join(ROOT, name), dpi=200)
    plt.close(fig)


rows = read_table(os.path.join(ROOT, "gmr_compute.md"))
for step, name in enumerate(["1_feedforward", "2_baselines", "3_ours"], 1):
    draw(rows, step, f"compute_{name}.png")
draw(rows, 2, "compute_merged.png", hole=True)
