"""Scaling curves of the current GMR recipe (2026-12-13, `gmr_ba.py` VERSIONS): AUC@3, AUC@1 and recon F1 against the
total time per scene (the model's forward pass + GMR), from the model alone through turbo, fast, base and precise, for
DéjàView and DA3-SMALL (wide family). All 81 pose scenes (F1: 4 sets, no DTU), RTX 5090, image loading excluded.
AUC = mean over the seeds run (3 for base / precise, else seed 0), F1 and time from seed 0 (runs: plot_gmr_recipe.RUNS
"after"). Reads only metric JSONs (login node is fine).

    PLOT_FONTS=<dir with Arimo .ttf> .venv/bin/python scripts/plot_gmr_scaling.py [out dir, default results/gmr]

Writes gmr_scaling.{png,pdf} (300 dpi, slides) and gmr_scaling.md / .json (the table).
"""
import glob
import json
import logging
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_gmr_recipe as pr  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

FWD = {"dvlt": 1.27, "DA3-SMALL": 0.44}  # mean forward pass per scene in the benchmark runs (results/gmr/roma_compute.md)
COL = {"dvlt": "#4b2e91", "DA3-SMALL": "#1a9e8f"}  # dark purple (the deck's "ours"), teal: apart in hue and lightness
INK, MUTED, GRID = "#1f2328", "#5a6270", "#e3e6ea"
VERS = ["turbo", "fast", "base", "precise"]


def alone(m):
    """The feed-forward model alone: its AUC from the *_init fields of a GMR run, its F1 from the benchmark run."""
    a3, a1 = [], []
    for ds in pr.POSE:
        d = pr.ga.load(os.path.join(pr.run_dir(m, "r_fast" if m == "dvlt" else "r_fast_wide"), "metric_results", f"{ds}_pba.json"))
        a3.append(100 * np.mean([v["auc03_init"] for v in d.values()]))
        a1.append(100 * np.mean([v["auc01_init"] for v in d.values()]))
    name = {"dvlt": "DéjàView", "DA3-SMALL": "DA3-SMALL"}[m]  # F1 alone: the feed-forward row of the comparison table
    for line in open(os.path.join(pr.rf.REPO, "results", "gmr", "roma_compute.md"), encoding="utf-8"):
        c = [x.strip() for x in line.strip().strip("|").split("|")]
        if c[:3] == [name, "feed-forward", "alone"]:
            f1 = float(c[7])
    return {"auc03": float(np.mean(a3)), "auc01": float(np.mean(a1)), "f1": f1, "tto": 0.0}


def collect():
    T = pr.collect()
    out = {}
    for m in ("dvlt", "DA3-SMALL"):
        rows = {"alone": alone(m)}
        for v in VERS:
            e = T[m, "after", v]
            rows[v] = {"auc03": float(e["auc03"]), "auc01": float(e["auc01"]), "f1": e["f1"], "tto": float(e["time"]),
                       "seeds": int(e["seeds"])}
        for r in rows.values():
            r["total"] = r["tto"] + FWD[m]
        out[m] = rows
    return out


def style():
    for d in filter(None, os.environ.get("PLOT_FONTS", "").split(":")):
        for f in glob.glob(os.path.join(d, "*.ttf")):
            font_manager.fontManager.addfont(f)
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Arimo", "Liberation Sans", "DejaVu Sans"],
                         "font.size": 13, "axes.edgecolor": "#9aa0a8", "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED})


def plot(R, out):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.0), dpi=300)
    for ax, (k, lab) in zip(axes, [("auc03", "Pose AUC@3 (%)"), ("auc01", "Pose AUC@1 (%)"), ("f1", "Reconstruction F1 (%)")]):
        for m, name in (("dvlt", "DéjàView"), ("DA3-SMALL", "DA3-SMALL")):
            rows = R[m]
            xs = [rows[v]["total"] for v in VERS]
            ys = [rows[v][k] for v in VERS]
            a = rows["alone"]
            ax.plot([a["total"], xs[0]], [a[k], ys[0]], ls=(0, (2, 2)), color=COL[m], lw=1.5, zorder=2)
            ax.plot(xs, ys, "-o", color=COL[m], lw=2, ms=8, mec="white", mew=1.5, zorder=3, label=f"{name} + GMR")
            ax.plot([a["total"]], [a[k]], "o", ms=8, mfc="white", mec=COL[m], mew=2, zorder=3)
            for x, y, v in zip(xs, ys, VERS):  # version names on the DéjàView curve only (the same ladder for both)
                if m == "dvlt":  # turbo up-left (the curve climbs steeply to its right), the others above
                    off, ha = ((-9, 3), "right") if v == "turbo" else ((0, 9), "center")
                    ax.annotate(v, (x, y), xytext=off, textcoords="offset points", ha=ha, fontsize=11, color=MUTED)
            ax.annotate(f"{name} alone", (a["total"], a[k]), xytext=(6, -14) if m == "dvlt" else (11, -4), textcoords="offset points",
                        fontsize=11, color=MUTED)
        ax.set_xscale("log")
        ax.set_xticks([0.5, 1, 2, 4, 8], ["0.5", "1", "2", "4", "8"])
        ax.xaxis.set_minor_formatter(plt.NullFormatter())
        ax.set_xlim(0.35, 9)
        ax.set_xlabel("Time per scene (s, forward pass + GMR)")
        ax.set_title(lab, color=INK, fontsize=14, fontweight="bold", loc="left")
        ax.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[1].set_ylim(top=max(R["dvlt"]["precise"]["auc01"], R["DA3-SMALL"]["precise"]["auc01"]) + 6)
    axes[0].legend(frameon=False, loc="lower right", fontsize=12)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{out}.{ext}", facecolor="white")


def table(R, out):
    lines = ["| model | version | time per scene (s) | AUC@3 | AUC@1 | F1 |", "|---|---|---|---|---|---|"]
    for m, name in (("dvlt", "DéjàView"), ("DA3-SMALL", "DA3-SMALL")):
        for v in ["alone"] + VERS:
            r = R[m][v]
            lines.append(f"| {name} | {v} | {r['total']:.1f} | {r['auc03']:.1f} | {r['auc01']:.1f} | {r['f1']:.1f} |")
    open(out + ".md", "w").write("\n".join(lines) + "\n\nTime = forward pass + GMR, mean over the 81 scenes (RTX 5090, image "
                                 "loading excluded). AUC over 81 pose scenes, mean of 3 seeds for base / precise; F1 over 4 sets (seed 0).\n")
    json.dump(R, open(out + ".json", "w"), indent=1)
    print("\n".join(lines))


def main():
    out = os.path.join(sys.argv[1] if len(sys.argv) > 1 else os.path.join(pr.rf.REPO, "results", "gmr"), "gmr_scaling")
    style()
    R = collect()
    table(R, out)
    plot(R, out)
    print(out + ".png")


if __name__ == "__main__":
    main()
