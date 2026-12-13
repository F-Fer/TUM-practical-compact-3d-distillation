"""One slide for "a faster start" (keyframes + cached calls + fast image loading): results/talk/faster_start.png.

Usage: .venv/bin/python scripts/plot_talk_start.py
Left: seconds per scene from disk, 39 held-out scenes (results/solv3r/study/{e2e,e2e_draft}.jsonl, photometric TTO).
Middle: pose AUC@3 of the same runs. Right: recon F1 of all views vs keyframes, 22 held-out 7-Scenes + ScanNet++
scenes (keyframe_f1_heldout/; these runs did not use the fast loading). Colours of the GMR charts: vertical bars,
baseline orange, ours purple; the stages of the time bar differ in saturation.
"""

import json
import os

import numpy as np
from matplotlib.colors import hsv_to_rgb, rgb_to_hsv, to_rgb
from matplotlib.patches import Patch

from plot_style import INK, MUTED, ORANGE, PURPLE, SURFACE, plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, "results", "solv3r", "study")


def rows(name):
    return [json.loads(line) for line in open(os.path.join(R, name))]


def f1(tag):
    """Mean of the two dataset means, as in plot_solv3r_keyframe.py."""
    means = []
    for ds in ("7scenes", "scannetpp"):
        d = json.load(open(os.path.join(R, "keyframe_f1_heldout", f"{tag}_tto", "metric_results", f"{ds}_recon_unposed.json")))
        d.pop("mean", None)
        means.append(np.mean([v["fscore"] for v in d.values()]))
    return 100 * np.mean(means)


draft = {(r["dataset"], r["scene"]): r["ours"] for r in rows("e2e_draft.jsonl")}
e2e = [r for r in rows("e2e.jsonl") if (r["dataset"], r["scene"]) in draft]
runs = [[r["base"] for r in e2e], [draft[r["dataset"], r["scene"]] for r in e2e]]

auc = [100 * np.mean([r["auc03"] for r in rr]) for rr in runs]
fscore = [f1("full16"), f1("key48_16_8")]

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial"]})
COLORS, X = [ORANGE, PURPLE], [0, 1]
fig, axes = plt.subplots(1, 3, figsize=(13.33, 5.2))

ax = axes[0]
bottom = np.zeros(2)
for key, name, sat in [("load_s", "load", 0.35), ("fwd_s", "forward", 1.0), ("tto_s", "TTO", 0.65)]:  # share of the method colour's saturation
    v = np.array([np.mean([r[key] for r in rr]) for rr in runs])
    hsv = [rgb_to_hsv(to_rgb(c)) for c in COLORS]
    shades = [hsv_to_rgb((h, sa * sat, va + (1 - va) * (1 - sat))) for h, sa, va in hsv]  # lighter as it gets less saturated
    ax.bar(X, v, bottom=bottom, color=shades, width=0.62, edgecolor=SURFACE, linewidth=2.5)
    for x, vi, bi in zip(X, v, bottom):
        ax.text(x, bi + vi / 2, f"{vi:.1f}", ha="center", va="center", fontsize=12, color="white" if sat == 1 else INK)
    ax.text(0.37, bottom[0] + v[0] / 2, name, ha="left", va="center", fontsize=12, color=MUTED)  # stage names once, beside the first bar
    bottom += v
for x, t in zip(X, bottom):
    ax.text(x, t + 0.08, f"{t:.2f} s", ha="center", va="bottom", fontsize=15, color=INK)
ax.set_ylim(0, 5.5)
ax.set_title(f"Seconds per scene, {len(e2e)} scenes", fontsize=15)

for ax, values, title in [(axes[1], auc, f"Pose AUC@3 (%), {len(e2e)} scenes"), (axes[2], fscore, "Recon F1 (%), 22 scenes")]:
    ax.bar(X, values, color=COLORS, width=0.62)
    for x, v in zip(X, values):
        ax.text(x, v + 1.5, f"{v:.1f}", ha="center", va="bottom", fontsize=15, color=INK)
    ax.set_ylim(0, 85)
    ax.set_title(title, fontsize=15)

for ax in axes:
    ax.set_xlim(-0.6, 1.6)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.axhline(0, color=MUTED, lw=1)

fig.legend([Patch(color=c) for c in COLORS], ["all views, sequential loading", "keyframes, fast loading (ours)"],
           loc="upper center", ncol=2, frameon=False, fontsize=14, handlelength=1)
fig.text(0.01, 0.03, "Solv3R + photometric TTO, RTX 5090. The F1 runs compare keyframes alone, without the fast loading.", fontsize=11, color=MUTED)
fig.tight_layout(rect=(0, 0.06, 1, 0.9), w_pad=3)
fig.savefig(os.path.join(ROOT, "results", "talk", "faster_start.png"), dpi=200)
