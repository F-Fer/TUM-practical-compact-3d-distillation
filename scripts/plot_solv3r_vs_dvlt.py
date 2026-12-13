"""Solv3R against DéjàView on the RTX 5090 (same layout as plot_dvlt_tto.py), and Solv3R with up to 100 calls.

Usage: .venv/bin/python scripts/plot_solv3r_vs_dvlt.py
Reads results/solv3r/time5090.json (scripts/time_table_5090.py: times and pose AUC@3 of the 22 dev scenes) and results/solv3r/f1/<model>/{init,pho_it25}/<ds>_recon_unposed.json
(F1 of the 18 dev scenes of HiRoom, 7-Scenes, ScanNet++, ETH3D, mean of the four dataset means; DTU-49 Chamfer of its 4 dev scenes; a model or C with a missing scene is not drawn; DéjàView from the earlier 5090 runs, Solv3R from slurm_solv3r_f1.sh / slurm_full_recon.sh).
Writes results/figures/solv3r_vs_dvlt.png (pose AUC@3 and recon F1 against time per scene = forward pass + TTO, points labelled with C / K)
and results/figures/solv3r_long.png (the same two metrics against the number of solver calls, 4 ... 100, forward time under the points).
"""

import json
import os
import statistics as st

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = json.load(open(os.path.join(ROOT, "results", "solv3r", "time5090.json")))
F1_DIR = os.path.join(ROOT, "results", "solv3r", "f1")
RECON_DS = {"hiroom": 10, "7scenes": 2, "scannetpp": 3, "eth3d": 3}
DEV_SCENES = {"eth3d": ["courtyard", "delivery_area", "electro"], "dtu": ["scan1", "scan10", "scan11", "scan110"]}  # the full runs of DéjàView hold all scenes
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
ORANGE, BLUE = "#eb6834", "#2a78d6"
plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE, "text.color": INK, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID, "font.size": 10})


def recon(model, method, key, datasets):
    """Mean over the datasets of the per-dataset mean of `key`; None unless every dev scene of every dataset is there (n/a, never a partial mean)."""
    vals = []
    for d, n in datasets.items():
        p = os.path.join(F1_DIR, model, method, f"{d}_recon_unposed.json")
        if not os.path.exists(p):
            return None
        s = json.load(open(p))
        s.pop("mean", None)
        if d in DEV_SCENES:
            s = {k: v for k, v in s.items() if k in DEV_SCENES[d]}
        if len(s) != n:
            return None
        vals.append(st.mean(v[key] for v in s.values()))
    return st.mean(vals)


def f1(model, method):
    v = recon(model, method, "fscore", RECON_DS)
    return None if v is None else 100 * v


def chamfer(model, method):
    v = recon(model, method, "overall", {"dtu": 4})
    return v  # already in mm


def model_dir(family, n):
    return f"solv3r_C{n}" if family == "Solv3R" else ("dvlt" if n == 12 else f"dvlt_K{n}")


def points(family):
    """[(n, forward_s, forward_s + opt_s, auc init, auc tto, f1 init, f1 tto)] sorted by n."""
    out = []
    for key, v in R.items():
        if key.startswith(family[:3]):
            n = int(key.split("=")[1])
            m = model_dir(family, n)
            out.append((n, v["forward_s"], v["forward_s"] + v["opt_s"], v["auc03_start"], v["auc03"], f1(m, "init"), f1(m, "pho_it25"), chamfer(m, "init"), chamfer(m, "pho_it25")))
    return sorted(out)


def style(ax):
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def draw(ax, xs, ys, color, label, ns, dashed=False, dy=4):
    ok = [i for i, y in enumerate(ys) if y is not None]
    if not ok:
        return
    ax.plot([xs[i] for i in ok], [ys[i] for i in ok], color=color, lw=1.5, ls="--" if dashed else "-", marker="o", ms=5, mec=SURFACE, mew=1.2, alpha=0.55 if dashed else 1, label=label)
    if not dashed:
        for i in ok:
            ax.annotate(str(ns[i]), (xs[i], ys[i]), xytext=(5, dy), textcoords="offset points", fontsize=8, color=color)


# ---------------------------------------------------------------- Solv3R vs DéjàView
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6))
for ax, title, ia, it in ((axes[0], "Pose AUC@3 (%)", 3, 4), (axes[1], "Recon F1, unposed (%)", 5, 6)):
    for family, color in (("Solv3R", ORANGE), ("DéjàView", BLUE)):
        pts = [p for p in points(family) if p[2] < 3.0 and (family == "DéjàView" or p[0] <= 32)]
        ns = [p[0] for p in pts]
        draw(ax, [p[1] for p in pts], [p[ia] for p in pts], color, f"{family}, no TTO", ns, dashed=True)
        draw(ax, [p[2] for p in pts], [p[it] for p in pts], color, f"{family} + photometric TTO", ns)
    ax.set_xlim(0, 3)
    ax.set_ylim(0, 100)
    ax.set_xlabel("time per scene (s): forward pass + TTO, RTX 5090")
    ax.set_title(title, fontsize=9.5, color=INK)
    style(ax)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=9)
fig.tight_layout(rect=(0, 0.11, 1, 1))
fig.savefig(os.path.join(ROOT, "results", "figures", "solv3r_vs_dvlt.png"), dpi=150)
print("chamfer", {(f, p[0]): (round(p[7], 1) if p[7] is not None else None, round(p[8], 1) if p[8] is not None else None) for f in ("Solv3R", "DéjàView") for p in points(f)})

# ---------------------------------------------------------------- long runs
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6))
pts = [p for p in points("Solv3R") if p[0] >= 4]
for ax, title, ia, it in ((axes[0], "Pose AUC@3 (%)", 3, 4), (axes[1], "Recon F1, unposed (%)", 5, 6)):
    for idx, color, label, dashed in ((ia, MUTED, "calls only", False), (it, ORANGE, "calls + photometric TTO", False)):
        ys = [p[idx] for p in pts]
        ok = [i for i, y in enumerate(ys) if y is not None]
        if ok:
            ax.plot([pts[i][0] for i in ok], [ys[i] for i in ok], color=color, lw=1.5, marker="o", ms=5, mec=SURFACE, mew=1.2, label=label)
    ys = [p[it] for p in pts]
    for p, y in zip(pts, ys):  # time per scene (forward pass + TTO) above the point of the TTO line
        if y is not None:
            ax.annotate(f"{p[2]:.1f} s", (p[0], y), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=8, color=MUTED)
    ax.set_xticks([p[0] for p in pts], [str(p[0]) for p in pts])
    ax.set_xlim(-3, 106)
    ax.set_ylim(0, 100)
    ax.set_xlabel("solver calls C")
    ax.set_title(title, fontsize=9.5, color=INK)
    style(ax)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=2, frameon=False, fontsize=9)
fig.tight_layout(rect=(0, 0.09, 1, 1))
fig.savefig(os.path.join(ROOT, "results", "figures", "solv3r_long.png"), dpi=150)
print("wrote solv3r_vs_dvlt.png, solv3r_long.png")
