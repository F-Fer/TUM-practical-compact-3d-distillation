"""Interleaving Solv3R solver calls with optimisation (17 dev scenes: HiRoom 10, DTU-64 4, ETH3D 3; pose AUC@3 = mean of the dataset means).
Usage: .venv/bin/python scripts/plot_solv3r_interleave.py   (reads results/solv3r/study/il_*.jsonl, writes results/figures/solv3r_interleave.png)
Left: latent feature-metric steps interleaved with the calls against the same calls followed by all steps. Right: a TTO result fitted back into the state
between calls, against plain calls + TTO. Same style as plot_dvlt_tto.py."""

import json
import os
import statistics as st

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STUDY = os.path.join(ROOT, "results", "solv3r", "study")
NEED = {"hiroom": 10, "dtu64": 4, "eth3d": 3}
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE, "text.color": INK, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID, "font.size": 10})


def stage(fname, key):
    rows = [json.loads(l) for l in open(os.path.join(STUDY, fname))]
    per = {d: [100 * r["stages"][key]["auc03"] for r in rows if r["dataset"] == d] for d in NEED}
    assert all(len(per[d]) == NEED[d] for d in NEED), (fname, {d: len(v) for d, v in per.items()})  # all 17 scenes or nothing
    return st.mean(st.mean(v) for v in per.values())


LEFT = [("4 calls + 4 x (20 steps, 1 call)", "il_alt2_a_4_1x4_cams.jsonl"), ("6 calls + 4 x (20 steps, 1 call)", "il_alt2_a_6_1x4_cams.jsonl"),
        ("4 calls + 2 x (40 steps, 2 calls)", "il_alt2_a_4_2x4_both.jsonl")]
RIGHT = [("4 + 4", "il_c4_4.jsonl"), ("6 + 2", "il_c6_2.jsonl"), ("8 + 4", "il_c8_4.jsonl"), ("4 + 4 x 1", "il_c4_1x4.jsonl"), ("4 + 4 (feature-metric)", "il_c4_4_fmh.jsonl")]
ORANGE, BLUE = "#eb6834", "#2a78d6"

fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
ax = axes[0]
for k, (label, f) in enumerate(LEFT):
    for dx, key, color, name in ((-0.2, "ref", MUTED, "plain calls"), (0.0, "final", ORANGE, "latent steps interleaved"), (0.2, "ref_lat", BLUE, "all steps after the last call")):
        v = stage(f, key)
        ax.plot([k + dx], [v], "o", color=color, ms=7, mec=SURFACE, mew=1.2, label=name if k == 0 else None)
        ax.annotate(f"{v:.1f}", (k + dx, v), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8, color=color)
ax.set_xticks(range(len(LEFT)), [l.replace(" + ", "\n+ ", 1) for l, _ in LEFT], fontsize=8)
ax.set_title("Latent steps: interleaved or after the last call, AUC@3 (%)", fontsize=10, color=INK)
ax = axes[1]
for k, (label, f) in enumerate(RIGHT):
    for dx, key, color, name in ((-0.12, "ref_tto", MUTED, "plain calls, then TTO (right)"), (0.12, "final_tto", ORANGE, "TTO fitted back between calls, final TTO (right)")):
        v = stage(f, key)
        ax.plot([k + dx], [v], "o", color=color, ms=7, mec=SURFACE, mew=1.2, label=name if k == 0 else None)
        ax.annotate(f"{v:.1f}", (k + dx, v), xytext=(-6 if dx < 0 else 6, 7), textcoords="offset points", ha="right" if dx < 0 else "left", fontsize=8, color=color)
ax.set_xticks(range(len(RIGHT)), [l.replace(" (", "\n(") for l, _ in RIGHT], fontsize=8)
ax.set_title("TTO result written back into the state, AUC@3 (%)", fontsize=10, color=INK)
for ax in axes:
    ax.set_ylim(0, 100)
    ax.set_xlim(-0.6, len(LEFT if ax is axes[0] else RIGHT) - 0.4)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
h0, l0 = axes[0].get_legend_handles_labels()
h1, l1 = axes[1].get_legend_handles_labels()
fig.legend(h0 + h1, l0 + l1, loc="lower center", ncol=3, frameon=False, fontsize=9)
fig.tight_layout(rect=(0, 0.15, 1, 1))
out = os.path.join(ROOT, "results", "figures", "solv3r_interleave.png")
fig.savefig(out, dpi=150)
print(out)
