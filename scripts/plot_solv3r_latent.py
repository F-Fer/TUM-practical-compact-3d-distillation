"""Latent optimisation of the Solv3R state: pose AUC@3 and the loss on a fixed evaluation batch against the optimisation steps (10 HiRoom dev scenes,
C = 8 start). Usage: .venv/bin/python scripts/plot_solv3r_latent.py   (reads results/solv3r/study/diag_*.jsonl, writes results/figures/solv3r_latent_steps.png)
Same style as plot_dvlt_tto.py."""

import json
import os
import statistics as st

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STUDY = os.path.join(ROOT, "results", "solv3r", "study")
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE, "text.color": INK, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID, "font.size": 10})
# (file, loss, lr, target, label, colour, linestyle): grey photometric = no-TTO ink, feature-metric = the feature-metric purple, camera-only = blue
SERIES = [
    ("diag_hiroom_fixedfalse.jsonl", "grey", 1e-4, "both", "grey loss, lr 1e-4", MUTED, "-"),
    ("diag_hiroom_fixedfalse.jsonl", "grey", 1e-3, "both", "grey loss, lr 1e-3", MUTED, "--"),
    ("diag_v_it50.jsonl", "vgg", 3e-4, "both", "feature-metric loss, lr 3e-4", "#7570b3", "-"),
    ("diag_v_cams_long.jsonl", "vgg", 3e-4, "cams", "feature-metric, camera-only (depth frozen), lr 3e-4", "#2a78d6", "-"),
]
OUTPUT_SPACE_TTO = 73.5  # HiRoom dev scenes, C = 8, photometric TTO T = 25 (results/solv3r/summary.md, per-dataset value)


def curve(fname, loss, lr, target):
    rows = [json.loads(l) for l in open(os.path.join(STUDY, fname))]
    rs = [r for r in rows if r["loss"] == loss and abs(r["lr"] - lr) < 1e-12 and r.get("target", "both") == target and not r["fixed"]]
    assert len(rs) == 10, (fname, loss, lr, len(rs))  # all 10 HiRoom dev scenes
    steps = [t["step"] for t in rs[0]["trace"]]
    auc = [100 * st.mean(r["trace"][i]["auc03"] for r in rs) for i in range(len(steps))]
    loss_ = [st.mean(r["trace"][i]["loss_eval"] for r in rs) for i in range(len(steps))]
    return steps, auc, loss_


fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
for fname, loss, lr, target, label, color, ls in SERIES:
    steps, auc, loss_ = curve(fname, loss, lr, target)
    for ax, ys in zip(axes, (auc, loss_)):
        ax.plot(steps, ys, color=color, lw=1.5, ls=ls, marker="o", ms=5, mec=SURFACE, mew=1.2, label=label)
axes[0].axhline(OUTPUT_SPACE_TTO, color=MUTED, lw=1, ls=":")
axes[0].text(2, OUTPUT_SPACE_TTO + 1.5, "output-space photometric TTO: 73.5", fontsize=8, color=MUTED)
axes[0].set_ylim(0, 100)
axes[1].set_ylim(0, 0.03)
for ax, title in zip(axes, ("Pose AUC@3 (%)", "Loss on a fixed evaluation batch")):
    ax.set_xlabel("optimisation steps (Adam on a residual of the state)")
    ax.set_title(title, fontsize=10, color=INK)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=2, frameon=False, fontsize=9)
fig.tight_layout(rect=(0, 0.15, 1, 1))
out = os.path.join(ROOT, "results", "figures", "solv3r_latent_steps.png")
fig.savefig(out, dpi=150)
print(out)
