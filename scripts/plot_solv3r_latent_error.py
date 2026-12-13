"""Latent optimisation of the Solv3R state against the start and the photometric TTO (Solv3R C=8, tum1 runs): pose AUC@3 and recon F1, all dev scenes.

Usage: .venv/bin/python scripts/plot_solv3r_latent_error.py   (reads results/solv3r/evaluation/solv3r_C8 and results/solv3r/tto/solv3r_C8/{lat_vgg,pho_it25}; writes results/figures/solv3r_latent_error.png)
Pose: mean AUC@3 over the 22 dev scenes (start = the rays-fit prediction of the benchmark protocol), F1: mean over the 18 scenes of HiRoom, 7-Scenes, ScanNet++ and ETH3D.
"""

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, "results", "solv3r")
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE, "text.color": INK, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID, "font.size": 10})
ARMS = [("Solv3R, 8 calls", "#b8b6b0"), ("+ latent optimisation", "#7570b3"), ("+ photometric TTO", "#eb6834")]


def per_scene(path, files, key, scenes_of):
    out = {}
    for ds in scenes_of:
        j = json.load(open(os.path.join(path, "metric_results", files.format(ds))))
        out.update({f"{ds}/{k}": 100 * v[key] for k, v in j.items() if k != "mean"})
    return out


T = os.path.join(R, "tto", "solv3r_C8")
POSE = ("hiroom", "dtu64", "eth3d", "7scenes", "scannetpp")
RECON = ("hiroom", "eth3d", "7scenes", "scannetpp")
pose = [per_scene(os.path.join(T, "pho_it25"), "{}_pba.json", "auc03_init", POSE), per_scene(os.path.join(T, "lat_vgg"), "{}_pba.json", "auc03", POSE), per_scene(os.path.join(T, "pho_it25"), "{}_pba.json", "auc03", POSE)]
f1 = [per_scene(os.path.join(R, "evaluation", "solv3r_C8"), "{}_recon_unposed.json", "fscore", RECON), per_scene(os.path.join(T, "lat_vgg"), "{}_recon_unposed.json", "fscore", RECON), per_scene(os.path.join(T, "pho_it25"), "{}_recon_unposed.json", "fscore", RECON)]
assert all(len(d) == 22 for d in pose) and all(len(d) == 18 for d in f1)
fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.6))
for ax, title, data in zip(axes, ("Pose AUC@3 (%)", "Recon F1, unposed (%)"), (pose, f1)):
    keys = list(data[0])
    for i, ((label, color), d) in enumerate(zip(ARMS, data)):
        v = np.array([d[k] for k in keys])
        ax.bar(i, v.mean(), color=color, width=0.62)
        ax.text(i, v.mean() + 2, f"{v.mean():.1f}", ha="center", fontsize=10, color=INK)
    ax.set_xticks(range(3), [a for a, _ in ARMS], fontsize=9)
    ax.set_ylim(0, 105)
    ax.set_title(title, fontsize=10, color=INK)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(ROOT, "results", "figures", "solv3r_latent_error.png"), dpi=150)
print("wrote solv3r_latent_error.png")
