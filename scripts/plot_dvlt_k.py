"""Figures for the DéjàView K sweep (run_bench.py --dvlt-steps, scripts/slurm_dvlt_k.sh).

Usage (from anywhere; K=12 is workspace/evaluation/dvlt, the others workspace/evaluation/dvlt_K<K>):
    .venv/bin/python scripts/plot_dvlt_k.py [--only quality cost] [--eval-dir DIR]

Writes to results/figures/:
    dvlt_k_quality.png   pose AUC@3 and recon F1 (unposed) against K, each the mean over all datasets that have it
    dvlt_k_cost.png      forward time per call and peak GPU memory against K
They only read metric_results/ and timings.jsonl, so --eval-dir can point at a synced copy of those. The point clouds
come from scripts/visualize.py (--models dvlt_K2 ... --color error).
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
OUT_DIR = os.path.join(REPO_ROOT, "results", "figures")
EVAL_DIR = os.path.join(REPO_ROOT, "workspace", "evaluation")
KS = [1, 2, 3, 4, 6, 8, 12]
BLUE, INK, MUTED, GRID, SURFACE = "#2a78d6", "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
POSE = {"hiroom": "HiRoom", "eth3d": "ETH3D", "dtu64": "DTU-64", "7scenes": "7-Scenes", "scannetpp": "ScanNet++"}
RECON = {"hiroom": "HiRoom", "eth3d": "ETH3D", "7scenes": "7-Scenes", "scannetpp": "ScanNet++"}

plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
                     "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.edgecolor": GRID, "font.size": 10})


def model_dir(k):
    return "dvlt" if k == 12 else f"dvlt_K{k}"  # run_bench.py adds the _K suffix only for K != 12


def mean_metric(model, fname, key, scale=1.0):
    p = os.path.join(EVAL_DIR, model, "metric_results", fname)
    if not os.path.exists(p):
        return np.nan
    d = json.load(open(p))
    d.pop("mean", None)
    v = [s[key] for s in d.values() if key in s]
    return scale * statistics.mean(v) if v else np.nan


def timings(model):
    p = os.path.join(EVAL_DIR, model, "timings.jsonl")
    return [json.loads(line) for line in open(p)] if os.path.exists(p) else []


def style(ax):
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_xticks(KS, [str(k) for k in KS])
    ax.set_xlim(0.5, 12.5)
    ax.set_xlabel("K (refinement steps)")


def line(ax, ys):
    ys = np.asarray(ys, float)
    ax.plot(KS, ys, color=BLUE, lw=2, marker="o", ms=6, mec=SURFACE, mew=1.5, zorder=3)
    if not np.isnan(ys[-1]):
        ax.axhline(ys[-1], color=MUTED, lw=1, ls="--", zorder=2)  # K=12, the checkpoint's default


def mean_over(model, datasets, suffix, key):
    """Mean over the datasets of each dataset's mean over scenes, in %; nan if a dataset has no result for this K."""
    v = [mean_metric(model, f"{d}_{suffix}.json", key, 100) for d in datasets]
    return np.nan if np.isnan(v).any() else statistics.mean(v)


def quality():
    panels = [("Pose AUC@3 (%), mean over " + ", ".join(POSE.values()), [mean_over(model_dir(k), POSE, "pose", "auc03") for k in KS]),
              ("Recon F1 unposed (%), mean over " + ", ".join(RECON.values()), [mean_over(model_dir(k), RECON, "recon_unposed", "fscore") for k in KS])]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, (title, ys) in zip(axes, panels):
        line(ax, ys)
        style(ax)
        ax.set_title(title, fontsize=9, color=INK)
        ax.set_ylim(0, 100)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "dvlt_k_quality.png"), dpi=150)


def cost():
    fwd, mem = [], []
    for k in KS:
        rows = timings(model_dir(k))
        fwd.append(statistics.mean(r["forward_s"] for r in rows) if rows else np.nan)
        mem.append(max(r["peak_mem_gib"] for r in rows) if rows else np.nan)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for ax, ys, title in zip(axes, (fwd, mem), ("Forward time per call (s, RTX 5090)", "Peak GPU memory (GiB)")):
        line(ax, ys)
        style(ax)
        ax.set_ylim(0, np.nanmax(ys) * 1.15)
        ax.set_title(title, fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "dvlt_k_cost.png"), dpi=150)


def main():
    global EVAL_DIR
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="+", choices=["quality", "cost"], default=["quality", "cost"])
    ap.add_argument("--eval-dir", default=EVAL_DIR)
    args = ap.parse_args()
    EVAL_DIR = os.path.abspath(args.eval_dir)
    os.makedirs(OUT_DIR, exist_ok=True)
    if "quality" in args.only:
        quality()
    if "cost" in args.only:
        cost()
    print(OUT_DIR)


if __name__ == "__main__":
    main()
