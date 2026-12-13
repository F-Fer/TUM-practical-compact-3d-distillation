"""Figure for DéjàView with fewer steps plus TTO (scripts/slurm_dvlt_tto.sh): quality against time per scene, one line per method (points labelled with K).

Usage: .venv/bin/python scripts/plot_dvlt_tto.py [--tto-dir DIR]
Reads <tto-dir>/dvlt_K<K>/<method>/metric_results/ (dvlt for K=12) and writes results/figures/dvlt_tto.png:
pose AUC@3 (mean over the five datasets) and recon F1 unposed (mean over HiRoom, 7-Scenes, ScanNet++), dev subset.
"""

import argparse
import json
import os
import statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KS = [3, 4, 6, 8, 12]
POSE_DS = ["hiroom", "7scenes", "scannetpp", "dtu64", "eth3d"]
RECON_DS = ["hiroom", "7scenes", "scannetpp"]
METHODS = [("init", "no TTO", "#52514e"), ("pho_it25", "photometric", "#2a78d6"), ("fmh_it25", "feature-metric (VGG)", "#7570b3")]
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"

plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
                     "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.edgecolor": GRID, "font.size": 10})


def score(tto_dir, k, method, datasets, suffix, key):
    model = "dvlt" if k == 12 else f"dvlt_K{k}"
    vals = []
    for d in datasets:
        p = os.path.join(tto_dir, model, method, "metric_results", f"{d}_{suffix}.json")
        if not os.path.exists(p):
            return np.nan
        s = json.load(open(p))
        s.pop("mean", None)
        vals.append(statistics.mean(v[key] for v in s.values()))
    return 100 * statistics.mean(vals)


def per_scene_time(tto_dir, eval_dir, k, method):
    """Mean seconds per dev scene: DéjàView forward pass plus the TTO steps it takes (the polishes after the BA add to the BA)."""
    model = "dvlt" if k == 12 else f"dvlt_K{k}"
    chain = {"init": ["init"], "pho_it25": ["pho_it25"], "fmh_it25": ["fmh_it25"]}[method]
    scenes, tto = set(), 0.0
    for d in POSE_DS:
        for m in chain:
            p = os.path.join(tto_dir, model, m, "metric_results", f"{d}_pba.json")
            if not os.path.exists(p):
                return np.nan
            s = json.load(open(p))
            s.pop("mean", None)
            scenes |= {(d, sc) for sc in s}
            tto += sum(v["opt_s"] for v in s.values())
    p = os.path.join(eval_dir, model, "timings.jsonl")
    fwd = [json.loads(line) for line in open(p)]
    fwd = [r["forward_s"] for r in fwd if not r["posed"] and any(f"{d}/{sc}/" in r["task"] for d, sc in scenes)]
    n = len(scenes)
    return (sum(fwd) + tto) / n if fwd else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", default=os.path.join(REPO_ROOT, "workspace", "evaluation"))
    ap.add_argument("--tto-dir", default=os.path.join(REPO_ROOT, "workspace", "tto_dvlt"))
    args = ap.parse_args()
    panels = [("Pose AUC@3 (%)", POSE_DS, "pba", "auc03"), ("Recon F1, unposed (%)", RECON_DS, "recon_unposed", "fscore")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, (title, ds, suffix, key) in zip(axes, panels):
        for m, label, color in METHODS:
            ts = np.array([per_scene_time(args.tto_dir, args.eval_dir, k, m) for k in KS])
            ys = np.array([score(args.tto_dir, k, m, ds, suffix, key) for k in KS])
            ok = ~np.isnan(ts) & ~np.isnan(ys)
            if not ok.any():
                continue
            ax.plot(ts[ok], ys[ok], color=color, lw=1.5, marker="o", ms=5, mec=SURFACE, mew=1.2, label=label)
            for t, y, k in zip(ts[ok], ys[ok], np.array(KS)[ok]):
                ax.annotate(str(k), (t, y), xytext=(5, 4), textcoords="offset points", fontsize=8, color=color)
        ax.set_xlim(0, 3)
        ax.set_ylim(0, 100)
        ax.set_xlabel("time per scene (s): forward pass + TTO, RTX 5090")
        ax.set_title(title, fontsize=10, color=INK)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.11, 1, 1))
    out = os.path.join(REPO_ROOT, "results", "figures", "dvlt_tto.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=150)
    print(out)


if __name__ == "__main__":
    main()
