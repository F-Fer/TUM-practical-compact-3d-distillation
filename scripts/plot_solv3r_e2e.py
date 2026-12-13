"""End-to-end time from disk per scene and the pose error, 39 held-out scenes (7-Scenes, ScanNet++, DTU-64, ETH3D), one process.

Usage: .venv/bin/python scripts/plot_solv3r_e2e.py
Reads results/solv3r/study/{e2e,e2e_draft}.jsonl (scripts/solv3r_e2e.py); writes results/figures/solv3r_e2e.png.
Left: seconds per scene, stacked: image loading, forward pass, photometric TTO, for the baseline (sequential loader, all views at C = 16), the keyframe rule with the threaded loader, and with the
reduced-size JPEG decode. Right: pose AUC@3 after the TTO of the same runs (error plot of the same scenes).
"""

import json
import os

import numpy as np

import plot_style as S
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, "results", "solv3r", "study")
a = [json.loads(l) for l in open(os.path.join(R, "e2e.jsonl"))]
b = {(r["dataset"], r["scene"]): r for r in map(json.loads, open(os.path.join(R, "e2e_draft.jsonl")))}
a = [r for r in a if (r["dataset"], r["scene"]) in b]
runs = [("All views, C = 16\nsequential loading", [r["base"] for r in a]),
        ("Keyframes if S > 52\nthreaded loading", [r["ours"] for r in a]),
        ("Keyframes if S > 52\nreduced-size decoding", [b[(r["dataset"], r["scene"])]["ours"] for r in a])]
parts = [("load_s", "image loading", S.GREY), ("fwd_s", "forward pass", S.BLUE), ("tto_s", "photometric TTO", S.ORANGE)]
print(len(a), "scenes", [round(np.mean([x["total_s"] for x in rr]), 2) for _, rr in runs])

fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), gridspec_kw={"width_ratios": [1.25, 1]})
ax = axes[0]
x = np.arange(len(runs))
bottom = np.zeros(len(runs))
for key, label, color in parts:
    v = np.array([np.mean([r[key] for r in rr]) for _, rr in runs])
    ax.bar(x, v, bottom=bottom, color=color, width=0.55, label=label)
    for xi, vi, bi in zip(x, v, bottom):
        if vi > 0.28:
            ax.text(xi, bi + vi / 2, f"{vi:.2f}", ha="center", va="center", fontsize=9, color="white" if color != S.GREY else S.INK)
    bottom += v
for xi, t in zip(x, bottom):
    ax.text(xi, t + 0.08, f"{t:.2f} s", ha="center", va="bottom", fontsize=10, color=S.INK)
ax.set_xticks(x, [n for n, _ in runs], fontsize=8.5)
ax.set_ylim(0, 5.8)
ax.set_title("Time per scene (s)", fontsize=10, color=S.INK)
S.clean(ax)

ax = axes[1]
vals = [100 * np.mean([r["auc03"] for r in rr]) for _, rr in runs]
ax.scatter(x, vals, s=70, color=[S.GREY, S.BLUE, S.BLUE], zorder=3, edgecolor=S.SURFACE, linewidth=1.2)
for xi, v, (_, rr) in zip(x, vals, runs):
    ax.text(xi, v + 3, f"{np.mean([r['total_s'] for r in rr]):.2f} s", va="bottom", ha="center", fontsize=9, color=S.INK, bbox=dict(boxstyle="square,pad=0.1", fc=S.SURFACE, ec="none"))
    ax.text(xi, v - 3, f"{v:.1f}", va="top", ha="center", fontsize=9, color=S.INK, bbox=dict(boxstyle="square,pad=0.1", fc=S.SURFACE, ec="none"))
ax.set_xticks(x, [n for n, _ in runs], fontsize=8)
ax.set_xlim(-0.5, len(runs) - 0.5)
ax.set_ylim(0, 100)
ax.set_title("Pose AUC@3 after the TTO (%)", fontsize=10, color=S.INK)
S.clean(ax)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=9)
fig.tight_layout(rect=(0, 0.07, 1, 1))
out = os.path.join(ROOT, "results", "figures", "solv3r_e2e.png")
fig.savefig(out, dpi=150)
print(out)
