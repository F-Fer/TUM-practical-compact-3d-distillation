"""Recovery curve of the photometric TTO against the rotation error of its start (tto_init_error.py), one line per model, 22 dev scenes.

Usage: .venv/bin/python scripts/plot_tto_init_error.py   (reads results/solv3r/study/init_<model>.jsonl, writes results/figures/tto_init_error.png)
Left: pose AUC@3 after the TTO against the start perturbation; right: AUC@30. The dotted marks on the left axis are the models' own AUC at 0 degrees before the TTO.
Only models with all 22 dev scenes at every angle and seed are drawn (tum2 runs: DA3-S/B/L, DéjàView); the others (VGGT, π³, Solv3R: tum1 runs, 100-frame scenes
ran out of memory next to another job) are listed in the knowledge file on the common 13 scenes. The title gives the number of scenes.
"""

import json
import os
import statistics as st

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STUDY = os.path.join(ROOT, "results", "solv3r", "study")
OUT = os.path.join(ROOT, "results", "figures")
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
MODELS = [("DA3-SMALL", "DA3-S", "#eb6834"), ("DA3-BASE", "DA3-B", "#2a78d6"), ("DA3-LARGE-1.1", "DA3-L", "#7570b3"), ("dvlt", "DéjàView", "#3a9a5b"),
          ("solv3r_C16", "Solv3R (16 calls)", "#b8860b"), ("solv3r_C8", "Solv3R (8 calls)", "#8c6a1a"), ("VGGT-1B", "VGGT", "#52514e"), ("Pi3", "π³", "#c0392b")]
plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE, "text.color": INK, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID, "font.size": 10})


def load(model):
    p = os.path.join(STUDY, f"init_{model}.jsonl")
    if not os.path.exists(p):
        return None
    by = {}
    for r in map(json.loads, open(p)):
        by.setdefault(r["angle"], {}).setdefault((r["dataset"], r["scene"]), []).append(r)
    full = {s for s in by[0.0] if all(len(by[a].get(s, [])) == (1 if a == 0 else 2) for a in by)}
    return by, full


data = {k: load(k) for k, _, _ in MODELS}
data = {k: d for k, d in data.items() if d is not None and len(d[1]) == 22}
common = set.intersection(*[d[1] for d in data.values()])


def curves(model):
    if model not in data:
        return None
    by = data[model][0]
    out = {}
    for a, sc in sorted(by.items()):
        sc = {k: v for k, v in sc.items() if k in common}
        out[a] = {(stage, k): 100 * st.mean(st.mean(x[stage][k] for x in v) for v in sc.values()) for stage in ("init", "tto") for k in ("auc03", "auc30")}
    return out


fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharex=True)  # x axis linear in the angle
drawn = []
for key, label, color in MODELS:
    c = curves(key)
    if c is None:
        continue
    drawn.append(label)
    xs = sorted(c)
    for ax, k in zip(axes, ("auc03", "auc30")):
        ax.plot(xs, [c[a][("tto", k)] for a in xs], "o-", color=color, ms=5, label=label)
        ax.plot([0], [c[0.0][("init", k)]], "s", color=color, ms=6, mfc="none")
for ax, t in zip(axes, (f"Pose AUC@3 (%) after the TTO, {len(common)} dev scenes", "Pose AUC@30 (%) after the TTO")):
    ax.set_title(t, fontsize=10, color=INK)
    ax.set_xticks(xs, [f"{a:g}°" for a in xs])
    ax.set_xlim(-1.5, 41.5)
    ax.set_xlabel("rotation error added to every camera before the TTO")
    ax.set_ylim(0, 100)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
axes[0].legend(frameon=False, fontsize=8, loc="upper right")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "tto_init_error.png"), dpi=150)
print("wrote tto_init_error.png for", drawn)
