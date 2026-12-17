"""Per-dataset pose AUC@3 of RoMa v2 + BA vs GMR from the same feed-forward start (midterm slide "same start, same BA,
only the matches differ"). Reads the rows of results/gmr/roma_compute.md (written by plot_roma.py), so the bars follow
the table. Writes <out>.png (300 dpi, for slides) and <out>.pdf (vector, for LaTeX).

uv run scripts/plot_gmr_roma_bars.py [--model DéjàView] [--roma turbo] [--gmr fast] [--out results/gmr/roma_vs_gmr_bars]
    --baseline glob3r: Glob3R (its own Pi3X pipeline) in place of RoMa v2 + BA, default out results/gmr/glob3r_vs_gmr_bars
The deck uses Arial; tum2 has no Arial-metric font, so PLOT_FONTS=<dir> registers the .ttf files there (e.g. Arimo 400 / 700
from Google Fonts), otherwise matplotlib's DejaVu Sans is used.
"""
import argparse
import glob
import logging
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SETS = [("hiroom", "HiRoom"), ("7scenes", "7-Scenes"), ("scannetpp", "ScanNet++"), ("dtu64", "DTU-64"), ("eth3d", "ETH3D")]
ORANGE, PURPLE = "#e8692f", "#756bb1"  # the deck's colours: matching from scratch, predicted geometry (GMR)
INK, MUTED, RULE = "#1f2328", "#5a6270", "#c9ced6"


def read_rows(path):
    """model, method, setting -> dict of the table's columns."""
    rows, head = {}, None
    for line in open(path, encoding="utf-8"):
        if not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if cells[0] == "model":
            head = cells
        elif head and not set(cells[0]) <= {"-", ":"}:
            rows[tuple(cells[:3])] = dict(zip(head, cells))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default=f"{REPO}/results/gmr/roma_compute.md")
    ap.add_argument("--model", default="DéjàView")
    ap.add_argument("--roma", default="turbo", help="RoMa + BA setting (turbo is its fastest and most accurate)")
    ap.add_argument("--gmr", default="fast", help="GMR version")
    ap.add_argument("--baseline", default="roma", choices=["roma", "glob3r"])
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    a.out = a.out or f"{REPO}/results/gmr/{'roma' if a.baseline == 'roma' else 'glob3r'}_vs_gmr_bars"
    rows = read_rows(a.table)
    r = rows[(a.model, "RoMa + BA", a.roma)] if a.baseline == "roma" else rows[("Pi3X", "Glob3R", "")]
    bname = "RoMa v2 + BA" if a.baseline == "roma" else "Glob3R"
    g = rows[(a.model, "GMR", a.gmr)]
    cats = [lab for _, lab in SETS] + ["All 81 scenes"]
    rv = [float(r[k]) for k, _ in SETS] + [float(r["AUC@3"])]
    gv = [float(g[k]) for k, _ in SETS] + [float(g["AUC@3"])]
    rt, gt = float(r["total s"]), float(g["total s"])

    from matplotlib import font_manager

    for d in filter(None, os.environ.get("PLOT_FONTS", "").split(":")):
        for f in glob.glob(os.path.join(d, "*.ttf")):
            font_manager.fontManager.addfont(f)
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Arimo", "Liberation Sans", "DejaVu Sans"],
                         "font.size": 13})
    fig = plt.figure(figsize=(10, 5.4), dpi=300)
    ax = fig.add_axes([0.15, 0.15, 0.8, 0.73])
    h, gap = 0.34, 0.06  # bar thickness and the gap between the two bars of a dataset (y units; one dataset = 1)
    ys = [i + (0.45 if i == len(SETS) else 0) for i in range(len(cats))]  # extra space before the overall row
    ax.set_xlim(0, 108)
    ax.set_ylim(ys[-1] + 0.62, -0.62)
    fig.canvas.draw()
    bb = ax.get_window_extent()
    px_x, px_y = bb.width / 108, bb.height / (ys[-1] + 1.24)
    rad = 3.5 * fig.dpi / 100 / px_x  # ~3.5 px rounding at 100 dpi, in x units

    def bar(y0, w, col):  # rounded data end; the left rounding starts before x = 0 and is clipped (square baseline)
        ax.add_patch(FancyBboxPatch((-3 * rad, y0), w + 3 * rad, h, boxstyle=f"round,pad=0,rounding_size={rad}",
                                    mutation_aspect=px_x / px_y, fc=col, ec="none", clip_on=True))

    for y, a_, b_, cat in zip(ys, rv, gv, cats):
        bar(y - gap / 2 - h, a_, ORANGE)
        bar(y + gap / 2, b_, PURPLE)
        ax.text(a_ + 0.8, y - gap / 2 - h / 2, f"{a_:.1f}", va="center", ha="left", color=INK, fontsize=13)
        ax.text(b_ + 0.8, y + gap / 2 + h / 2, f"{b_:.1f}", va="center", ha="left", color=INK, fontsize=13,
                fontweight="bold")
    sep = (ys[-2] + ys[-1]) / 2
    ax.axhline(sep, color=INK, lw=1.2, xmin=-0.17, clip_on=False)
    ax.set_yticks(ys, cats, fontweight="bold", color=INK, fontsize=14)
    ax.tick_params(axis="y", length=0, pad=10)
    ax.set_xticks([])
    for s in ax.spines.values():
        s.set_visible(False)

    # legend: swatch + name + time per scene, in one row above the bars
    lx, ly = 0.15, 0.925
    for col, txt in ((ORANGE, f"{bname} · {rt:.1f} s per scene"), (PURPLE, f"GMR {a.gmr} (ours) · {gt:.1f} s per scene")):
        fig.patches.append(FancyBboxPatch((lx, ly - 0.012), 0.016, 0.03, boxstyle="round,pad=0,rounding_size=0.003",
                                          transform=fig.transFigure, fc=col, ec="none"))
        t = fig.text(lx + 0.024, ly, txt, va="center", ha="left", color=INK, fontsize=14)
        fig.canvas.draw()
        lx = t.get_window_extent().transformed(fig.transFigure.inverted()).x1 + 0.04
    note = (f"Pose AUC@3 (%). Both start from {a.model}'s prediction and use the same GPU BA and camera model.\n"
            "Time per scene = forward pass + refinement (mean over the 81 scenes, image loading excluded), RTX 5090."
            if a.baseline == "roma" else
            f"Pose AUC@3 (%). GMR starts from {a.model}'s prediction; Glob3R (NeurIPS 2026) runs its whole pipeline on Pi3X.\n"
            "Time per scene: GMR forward pass + refinement, Glob3R its full pipeline (image loading excluded), RTX 5090.")
    fig.text(0.15, 0.035, note, color=MUTED, fontsize=11.5, ha="left", linespacing=1.4)

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(f"{a.out}.{ext}", facecolor="white")
    print(f"{a.out}.png / .pdf: {bname} {rv[-1]:.1f} at {rt:.2f} s, GMR {a.gmr} {gv[-1]:.1f} at {gt:.2f} s")


if __name__ == "__main__":
    main()
