"""Figures and summary table of the Solv3R study (calls C, photometric / feature-metric TTO, latent TTO) on the dev scenes.

Usage: .venv/bin/python scripts/plot_solv3r.py   (reads results/solv3r/{evaluation,tto,dvlt_dev.json}, writes results/figures/solv3r_*.png and results/solv3r/summary.md)
Same style as plot_dvlt_tto.py and plot_dvlt_k.py (two panels: pose AUC@3 and recon F1, method colours, C written at each point).

results/solv3r is a copy of tum1's workspace/evaluation and workspace/tto metric files (see knowledge/ideas/solv3r.md). Pose AUC@3 is the mean of the
five dataset means over the 22 dev scenes; F1 (recon_unposed) the mean over HiRoom, ETH3D, 7-Scenes and ScanNet++ (18 scenes). Times are the RTX 3080 of tum1.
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
RECON_DS = ["hiroom", "eth3d", "7scenes", "scannetpp"]  # the four F1 datasets of the DA3 benchmark (DTU is scored by Chamfer, not run here)
LAT_DS = ["hiroom", "dtu64", "eth3d"]
CS = [16, 8, 4, 3, 2]

METHODS = [("init", "no TTO", "#52514e"), ("pho_it25", "photometric", "#2a78d6"), ("fmh_it25", "feature-metric (VGG)", "#7570b3")]
ORANGE = "#eb6834"
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
                     "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.edgecolor": GRID, "font.size": 10})


def load(path):
    return json.load(open(path)) if os.path.exists(path) else None


def ds_mean(path, key, scenes):
    m = load(path)
    if m is None:
        return None
    v = [m[s][key] for s in scenes if s in m]
    return 100 * st.mean(v) if len(v) == len(scenes) else None


def mean_ds(values):
    return st.mean(values) if values and all(v is not None for v in values) else None


def auc_init(c, datasets=DEV):
    return mean_ds([ds_mean(f"{ROOT}/evaluation/solv3r_C{c}/metric_results/{d}_pose.json", "auc03", DEV[d]) for d in datasets])


def auc_tto(c, fam, datasets=DEV):
    return mean_ds([ds_mean(f"{ROOT}/tto/solv3r_C{c}/{fam}/metric_results/{d}_pba.json", "auc03", DEV[d]) for d in datasets])


def f1_init(c):
    return mean_ds([ds_mean(f"{ROOT}/evaluation/solv3r_C{c}/metric_results/{d}_recon_unposed.json", "fscore", DEV[d]) for d in RECON_DS])


def f1_tto(c, fam):
    return mean_ds([ds_mean(f"{ROOT}/tto/solv3r_C{c}/{fam}/metric_results/{d}_recon_unposed.json", "fscore", DEV[d]) for d in RECON_DS])


DTU49 = ["scan1", "scan10", "scan11", "scan110"]  # the first four scenes of the 49-view DTU set, scored by Chamfer distance (mm, lower is better)


def chamfer(c, root):
    """Mean Chamfer ('overall') over the four DTU-49 dev scenes; None if one is missing (the scoring fails when the cloud has no point in the observation volume)."""
    m = load(f"{ROOT}/{root.format(c=c)}/metric_results/dtu_recon_unposed.json")
    if m is None or any(s not in m for s in DTU49):
        return None
    return st.mean(m[s]["overall"] for s in DTU49)


def fwd_s(c):
    last = {}
    for line in open(f"{ROOT}/evaluation/solv3r_C{c}/timings.jsonl"):
        r = json.loads(line)
        parts = r["task"].split("/")
        d, s, mode = parts[0], "/".join(parts[1:-1]), parts[-1]
        if mode == "unposed" and d in DEV and s in DEV[d]:
            last[r["task"]] = r["forward_s"]
    return st.mean(last.values())


def opt_s(c, fam):
    vals = []
    for d in DEV:
        m = load(f"{ROOT}/tto/solv3r_C{c}/{fam}/metric_results/{d}_pba.json")
        if m:
            vals += [m[s]["opt_s"] for s in DEV[d] if s in m]
    return st.mean(vals) if vals else None


def style(ax):
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def save(fig, name, rect=None):
    os.makedirs(OUT, exist_ok=True)
    fig.tight_layout(rect=rect)
    fig.savefig(f"{OUT}/{name}.png", dpi=150)
    plt.close(fig)
    print("wrote", f"{OUT}/{name}.png")


def value(c, method, recon):
    if method == "init":
        return f1_init(c) if recon else auc_init(c)
    return f1_tto(c, method) if recon else auc_tto(c, method)


def seconds(c, method):
    return fwd_s(c) + (opt_s(c, method) if method != "init" else 0.0)


# 1. quality against time per scene, one line per method, points labelled with C (as plot_dvlt_tto.py)
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
for ax, (title, recon) in zip(axes, (("Pose AUC@3 (%)", False), ("Recon F1, unposed (%)", True))):
    for m, label, color in METHODS:
        pts = [(seconds(c, m), value(c, m, recon), c) for c in CS]
        pts = [p for p in pts if p[1] is not None]
        if not pts:
            continue
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=color, lw=1.5, marker="o", ms=5, mec=SURFACE, mew=1.2, label=label)
        for t, y, c in pts:
            ax.annotate(str(c), (t, y), xytext=(5, 4), textcoords="offset points", fontsize=8, color=color)
    ax.set_xlim(0, 6.5)
    ax.set_ylim(0, 100)
    ax.set_xlabel("time per scene (s): forward pass + TTO, RTX 3080")
    ax.set_title(title, fontsize=10, color=INK)
    style(ax)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=9)
save(fig, "solv3r_tto", rect=(0, 0.11, 1, 1))

# 2. quality against the number of calls (as plot_dvlt_k.py); DéjàView on the same dev scenes in the pose panel
dv = load(f"{ROOT}/dvlt_dev.json") or {}
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
for ax, (title, recon) in zip(axes, (("Pose AUC@3 (%)", False), ("Recon F1, unposed (%)", True))):
    pts = [(c, value(c, "init", recon)) for c in sorted(CS)]
    pts = [p for p in pts if p[1] is not None]
    if dv:  # F1 only where all 18 scenes are scored (DéjàView K = 1 and 2 have no complete recon run)
        dk = [(k, dv[n]["f1" if recon else "auc03"]) for k, n in ((1, "dvlt_K1"), (2, "dvlt_K2"), (3, "dvlt_K3"), (4, "dvlt_K4"), (6, "dvlt_K6"), (8, "dvlt_K8"), (12, "dvlt")) if n in dv and dv[n].get("f1" if recon else "auc03") is not None]
        ax.plot([k for k, _ in dk], [v for _, v in dk], color=MUTED, lw=1.5, ls="--", marker="o", ms=5, mec=SURFACE, mew=1.2, label="DéjàView (K steps)", zorder=2)
    ax.plot([p[0] for p in pts], [p[1] for p in pts], color="#2a78d6", lw=2, marker="o", ms=6, mec=SURFACE, mew=1.5, label="Solv3R (C calls)", zorder=3)
    ax.set_xticks([1, 2, 3, 4, 6, 8, 12, 16])
    ax.set_xlim(0.5, 16.5)
    ax.set_ylim(0, 100)
    ax.set_xlabel("C (solver calls) / K (refinement steps)")
    ax.set_title(title, fontsize=9, color=INK)
    style(ax)
axes[0].legend(loc="upper left", frameon=False, fontsize=9)
save(fig, "solv3r_c_quality")

# 3. the latent TTO against no TTO and photometric TTO (HiRoom, DTU-64, ETH3D dev scenes)
fig, ax = plt.subplots(figsize=(7, 4.2))
groups = [("no TTO", "#52514e", lambda c: auc_init(c, LAT_DS)), ("latent TTO, lr 3e-4", ORANGE, lambda c: auc_tto(c, "lat_it25_lr3e-4", LAT_DS)),
          ("photometric", "#2a78d6", lambda c: auc_tto(c, "pho_it25", LAT_DS))]
w = 0.26
for i, (label, color, fn) in enumerate(groups):
    xs = [j + (i - 1) * w for j in range(2)]
    vals = [fn(c) for c in (4, 8)]
    ax.bar(xs, vals, w * 0.9, color=color, label=label, zorder=3)
    for x, v in zip(xs, vals):
        ax.text(x, v + 1.5, f"{v:.0f}", ha="center", fontsize=8, color=color)
ax.set_xticks([0, 1], ["C = 4", "C = 8"])
ax.set_ylim(0, 100)
ax.set_title("Pose AUC@3 (%), mean over HiRoom, DTU-64, ETH3D", fontsize=9, color=INK)
style(ax)
fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False, fontsize=9)
save(fig, "solv3r_latent", rect=(0, 0.11, 1, 1))

rows = [dict(c=c, fwd=fwd_s(c), auc=auc_init(c), auc_pho=auc_tto(c, "pho_it25"), auc_fmh=auc_tto(c, "fmh_it25"), opt_pho=opt_s(c, "pho_it25"),
             opt_fmh=opt_s(c, "fmh_it25"), f1=f1_init(c), f1_pho=f1_tto(c, "pho_it25"), f1_fmh=f1_tto(c, "fmh_it25")) for c in CS]

# summary table
def f(v, d=1):
    return "n/a" if v is None else f"{v:.{d}f}"


with open(f"{ROOT}/summary.md", "w") as fh:
    fh.write("| C | forward s/scene | AUC@3 | + photometric (TTO s) | + feature-metric (TTO s) | F1 | F1 + photometric | F1 + feature-metric |\n|---|---|---|---|---|---|---|---|\n")
    for r in rows:
        fh.write(f"| {r['c']} | {r['fwd']:.2f} | {f(r['auc'])} | {f(r['auc_pho'])} ({f(r['opt_pho'], 2)}) | {f(r['auc_fmh'])} ({f(r['opt_fmh'], 2)}) | {f(r['f1'])} | {f(r['f1_pho'])} | {f(r['f1_fmh'])} |\n")
with open(f"{ROOT}/summary.md", "a") as fh:
    fh.write("\nDTU-49 Chamfer distance (mm, lower is better), mean over scan1, scan10, scan11, scan110:\n\n| C | Solv3R | + photometric | + feature-metric |\n|---|---|---|---|\n")
    for c in CS:
        cells = [chamfer(c, r) for r in ("evaluation/solv3r_C{c}", "tto/solv3r_C{c}/pho_it25", "tto/solv3r_C{c}/fmh_it25")]
        fh.write(f"| {c} | " + " | ".join("failed (no point in the observation volume)" if v is None else f"{v:.2f}" for v in cells) + " |\n")
    n_pose = sum(len(v) for v in DEV.values())
    n_f1 = sum(len(DEV[d]) for d in RECON_DS)
    fh.write(f"\nPose: {n_pose} dev scenes ({', '.join(f'{d} {len(v)}' for d, v in DEV.items())}). F1: {n_f1} scenes ({', '.join(RECON_DS)}); "
             "n/a = some of these scenes is not scored. DTU-49 Chamfer: 4 scenes, table above.\n")
print(open(f"{ROOT}/summary.md").read())
