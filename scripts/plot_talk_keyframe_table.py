"""Keyframe results as a table, in the style of the GMR table: results/talk/keyframe_table.png.

Usage: .venv/bin/python scripts/plot_talk_keyframe_table.py
Solv3R, the 22 held-out 7-Scenes (5) and ScanNet++ (17) scenes, after the photometric TTO. Pose: mean over the scenes
and the two TTO seeds. F1: mean of the two dataset means (as in plot_solv3r_keyframe.py). Time: mean per scene,
forward pass and forward pass + TTO, without image loading.
"""

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, "results", "solv3r", "study")
BG = "#fcfcfb"
FULL = [("full", 4), ("full", 8), ("full", 16)]
KEYS = [("key", 32, 16, 4), ("key", 48, 16, 8)]
ROWS = list(zip(FULL + KEYS,
                ["All views, C = 4", "All views, C = 8", "All views, C = 16", "32 keyframes (ours)", "48 keyframes (ours)"],
                ["full4", "full8", "full16", "key32_16_4", "key48_16_8"]))


def rows(name):
    return [json.loads(line) for line in open(os.path.join(R, name))]


def cfg(r):
    return ("full", r["C1"]) if r["mode"] == "full" else ("key", r["K"], r["C1"], r["C2"])


runs = {}  # (dataset, scene) -> config -> seed -> row
for seed, names in enumerate((("keyframe_heldout2", "keyframe_c4_heldout"), ("keyframe_heldout_s1", "keyframe_c4_heldout_s1"))):
    for name in names:
        for r in rows(f"{name}.jsonl"):
            runs.setdefault((r["dataset"], r["scene"]), {}).setdefault(cfg(r), {})[seed] = r
scenes = [s for s, c in runs.items() if s[0] in ("7scenes", "scannetpp") and all(len(c.get(k, {})) == 2 for k in FULL + KEYS)]
assert len(scenes) == 22, len(scenes)


def mean(config, value):
    return np.mean([np.mean([value(runs[s][config][k]) for k in (0, 1)]) for s in scenes])


def f1(tag):
    means = []
    for ds in ("7scenes", "scannetpp"):
        d = json.load(open(os.path.join(R, "keyframe_f1_heldout", f"{tag}_tto", "metric_results", f"{ds}_recon_unposed.json")))
        means.append(np.mean([d[scene]["fscore"] for dataset, scene in scenes if dataset == ds]))
    return 100 * np.mean(means)


table = [[label,
          100 * mean(c, lambda r: r["tto"]["auc03"]),
          100 * mean(c, lambda r: r["tto"]["auc30"]),
          f1(tag),
          mean(c, lambda r: r["fwd_s"]),
          mean(c, lambda r: r["fwd_s"] + r["tto"]["tto_s"])] for c, label, tag in ROWS]
for t in table:
    print(f"{t[0]:22s} " + " ".join(f"{v:6.2f}" for v in t[1:]))

plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True})
fig = plt.figure(figsize=(9, 3.5), facecolor=BG)
ax = fig.add_axes((0, 0, 1, 1))
ax.set_xlim(0, 9)
ax.set_ylim(0, 3.5)
ax.axis("off")
x = [0.25, 4.0, 5.2, 6.1, 7.35, 8.7]  # method (left aligned), then right edges of the number columns


def line(y, width):
    ax.plot([0.15, 8.85], [y, y], color="black", lw=width)


def text(i, y, s, **kw):
    ax.text(x[i], y, s, ha="left" if i == 0 else "right", va="center", fontsize=15, **kw)


line(3.38, 1.6)
for i, h in enumerate(["Method (Solv3R)", "AUC@3", "AUC@30", "F1", "Forward", "Total"]):
    text(i, 3.12, h)
line(2.86, 0.8)
ax.add_patch(Rectangle((0.15, 0.78), 8.7, 0.82, color="#eeedf6", lw=0, zorder=0))
best = [max(t[i] for t in table) for i in (1, 2, 3)]
for t, y in zip(table, [2.62, 2.22, 1.82, 1.39, 0.99]):
    text(0, y, t[0])
    for i in (1, 2, 3):
        text(i, y, f"{t[i]:.1f}")
    for i in (4, 5):
        text(i, y, f"{t[i]:.1f} s")
line(1.6, 0.8)
line(0.74, 1.6)
ax.text(0.2, 0.42, "22 held-out scenes (7-Scenes, ScanNet++), after photometric TTO. Pose AUC and F1 in %.", fontsize=12, va="center")
ax.text(0.2, 0.16, "Time per scene on one RTX 5090, image loading excluded. Total = forward pass + TTO.", fontsize=12, va="center")
fig.savefig(os.path.join(ROOT, "results", "talk", "keyframe_table.png"), dpi=220, facecolor=BG)
