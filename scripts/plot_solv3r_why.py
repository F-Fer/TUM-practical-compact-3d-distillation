"""Figures of the latent-optimisation study (same style as plot_solv3r.py / plot_dvlt_tto.py).

Usage: .venv/bin/python scripts/plot_solv3r_why.py   (reads results/solv3r/{evaluation,tto,study}, writes results/figures/solv3r_latent_f1.png and solv3r_latent_why.png)
  solv3r_latent_f1   pose AUC@3 and recon F1 of C = 8 with latent optimisation, next to plain C = 8 / 16 and the photometric TTO (all dev scenes)
  solv3r_latent_why  why the latent optimiser stalls: TTO without its LM stage at more Adam iterations, and the TTO with one ingredient removed (10 HiRoom dev scenes)
"""

import json
import os
import statistics as st

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "solv3r")
OUT = os.path.join(os.path.dirname(ROOT), "figures")
DEV = {
    "hiroom": "20241230/828738/cam_sampled_08,20241230/828744/cam_sampled_04,20241230/828745/cam_sampled_05,20241230/828749/cam_sampled_12,20241230/828750/cam_sampled_08,20241230/828757/cam_sampled_06,20241230/828760/cam_sampled_04,20241230/828761/cam_sampled_11,20241230/828763/cam_sampled_12,20241230/828766/cam_sampled_10".split(","),
    "dtu64": "scan105,scan114,scan118,scan122".split(","),
    "eth3d": "courtyard,delivery_area,electro".split(","),
    "7scenes": "chess,fire".split(","),
    "scannetpp": "09c1414f1b,1ada7a0617,21d970d8de".split(","),
}
RECON_DS = ["hiroom", "eth3d", "7scenes", "scannetpp"]
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
BLUE, ORANGE, LIGHT = "#2a78d6", "#eb6834", "#a9a7a1"
plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE, "text.color": INK, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID, "font.size": 10})


def load(path):
    return json.load(open(path)) if os.path.exists(path) else None


def ds_mean(path, key, scenes):
    m = load(path)
    v = [m[s][key] for s in scenes if m and s in m]
    return 100 * st.mean(v) if m and len(v) == len(scenes) else None


def mean_ds(values):
    return st.mean(values) if all(v is not None for v in values) else None


def pose(tto_dir=None, c=8):
    if tto_dir is None:
        return mean_ds([ds_mean(f"{ROOT}/evaluation/solv3r_C{c}/metric_results/{d}_pose.json", "auc03", DEV[d]) for d in DEV])
    return mean_ds([ds_mean(f"{ROOT}/tto/solv3r_C8/{tto_dir}/metric_results/{d}_pba.json", "auc03", DEV[d]) for d in DEV])


def f1(tto_dir=None, c=8):
    if tto_dir is None:
        return mean_ds([ds_mean(f"{ROOT}/evaluation/solv3r_C{c}/metric_results/{d}_recon_unposed.json", "fscore", DEV[d]) for d in RECON_DS])
    return mean_ds([ds_mean(f"{ROOT}/tto/solv3r_C8/{tto_dir}/metric_results/{d}_recon_unposed.json", "fscore", DEV[d]) for d in RECON_DS])


def style(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def save(fig, name, rect=None):
    os.makedirs(OUT, exist_ok=True)
    fig.tight_layout(rect=rect)
    fig.savefig(f"{OUT}/{name}.png", dpi=150)
    plt.close(fig)
    print("wrote", f"{OUT}/{name}.png")


# 1. latent optimisation on both metrics
methods = [("C = 8", None, 8, MUTED), ("C = 16", None, 16, LIGHT), ("C = 8 +\nphotometric TTO", "pho_it25", 8, BLUE),
           ("C = 8 +\nlatent (VGG)", "lat_vgg", 8, ORANGE), ("C = 8 + TTO cams,\nlatent depth", "latdepth", 8, "#f2a77f")]
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
for ax, (title, fn) in zip(axes, (("Pose AUC@3 (%)", pose), ("Recon F1, unposed (%)", f1))):
    for i, (label, tto, c, color) in enumerate(methods):
        v = fn(tto, c)
        if v is None:
            ax.text(i, 2, "n/a", ha="center", fontsize=9, color=MUTED)
            continue
        ax.bar(i, v, 0.7, color=color, zorder=3)
        ax.text(i, v + 1.2, f"{v:.1f}", ha="center", fontsize=9, color=INK)
    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels([m[0] for m in methods], fontsize=8)
    ax.set_ylim(0, 100)
    ax.set_title(title, fontsize=10, color=INK)
    style(ax)
save(fig, "solv3r_latent_f1")

# 2. why the latent optimiser stalls (10 HiRoom dev scenes, C = 8 start)
def hiroom_auc(name):
    m = load(f"{ROOT}/tto/abl/{name}/hiroom_pba.json")
    return 100 * st.mean(m[s]["auc03"] for s in DEV["hiroom"]) if m and all(s in m for s in DEV["hiroom"]) else None


why_path = f"{ROOT}/study/why_hiroom.jsonl"
why = [json.loads(l) for l in open(why_path)] if os.path.exists(why_path) else []
latent = 100 * st.mean(r["stages"]["latent"]["auc03"] for r in why) if why else None
plain = 100 * st.mean(r["stages"]["base"]["auc03"] for r in why) if why else None
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [1, 1.25]})
ax = axes[0]
its = [(25, "nolm"), (100, "nolm_it100"), (400, "nolm_it400"), (1000, "nolm_it1000")]
pts = [(n, hiroom_auc(d)) for n, d in its if hiroom_auc(d) is not None]
ax.plot([p[0] for p in pts], [p[1] for p in pts], color=BLUE, lw=1.5, marker="o", ms=5, mec=SURFACE, mew=1.2)
for n, v in pts:
    ax.annotate(f"{v:.1f}", (n, v), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8, color=BLUE)
for y, label, color, ls in ((hiroom_auc("default"), "TTO with LM stage", BLUE, "--"), (latent, "latent optimisation", ORANGE, "--"), (plain, "C = 8, no optimisation", MUTED, ":")):
    if y is not None:
        ax.axhline(y, color=color, lw=1.2, ls=ls)
        ax.text(22, y + 0.9, f"{label} ({y:.1f})", ha="left", fontsize=8, color=color)
ax.set_xscale("log")
ax.set_xlim(20, 1300)
ax.set_xticks([25, 100, 400, 1000])
ax.set_xticklabels(["25", "100", "400", "1000"])
ax.set_ylim(40, 80)
ax.set_xlabel("Adam iterations per blur level (TTO without LM)")
ax.set_ylabel("AUC@3 (%), HiRoom dev scenes")
ax.set_title("TTO without LM: more first-order iterations", fontsize=10, color=INK)
style(ax)
ax = axes[1]
abl = [("default (T = 25, with LM)", "default"), ("no confidence mask", "conf0"), ("no geometric term", "w_geo0"), ("no brightness", "nobright"), ("no focal", "nofocal"),
       ("no depth prior", "w_prior0"), ("3 neighbours instead of 10", "top3"), ("no occlusion test", "noocc"), ("no depth grid", "grid0"), ("no LM", "nolm"), ("poses only", "poseonly")]
rows = [(label, hiroom_auc(d)) for label, d in abl]
rows = [r for r in rows if r[1] is not None]
for i, (label, v) in enumerate(rows):
    ax.barh(i, v, 0.7, color=BLUE if i == 0 else "#8fb4e8", zorder=3)
    ax.text(v + 0.8, i, f"{v:.1f}", va="center", fontsize=8, color=INK)
if latent is not None:
    ax.axvline(latent, color=ORANGE, lw=1.2, ls="--")
    ax.text(latent + 0.6, -0.95, f"latent optimisation ({latent:.1f})", fontsize=8, color=ORANGE, va="bottom")
ax.set_yticks(range(len(rows)))
ax.set_yticklabels([r[0] for r in rows], fontsize=8)
ax.set_ylim(len(rows) - 0.4, -1.2)
ax.set_xlim(0, 90)
ax.set_xlabel("AUC@3 (%), HiRoom dev scenes")
ax.set_title("TTO with one ingredient removed", fontsize=10, color=INK)
style(ax, "x")
save(fig, "solv3r_latent_why")
