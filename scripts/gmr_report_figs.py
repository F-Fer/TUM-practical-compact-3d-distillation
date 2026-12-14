"""Figures of the GMR analysis report (when GMR works and fails, per benchmark), from scripts/gmr_analysis.py's
results/gmr/analysis/{scenes.json,pairs.npz} and the camera-model ablation runs. Numpy + matplotlib only.

    PLOT_FONTS=<dir with .ttf> .venv/bin/python scripts/gmr_report_figs.py [out dir, default results/gmr/analysis/figs]

Writes scene_scatter.png (per scene: DéjàView alone -> GMR base / precise AUC@3), basin.png (per pair: error of the
feed-forward start vs after GMR base), f1_scatter.png, sevenscenes.png (translation-direction error vs pair baseline),
camera_model.png (GMR base without lens model / k2 only / k2 + principal point, per set).
knowledge: guided-match-refinement.
"""
import glob
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
A = os.path.join(REPO, "results", "gmr", "analysis")
SETS = ["hiroom", "7scenes", "scannetpp", "dtu64", "eth3d"]
NAMES = {"hiroom": "HiRoom", "7scenes": "7-Scenes", "scannetpp": "ScanNet++", "dtu64": "DTU-64", "eth3d": "ETH3D"}
INK, MUTED, GRID = "#101418", "#5b6470", "#e3e6ea"
ALONE, BASE, PREC, ACC = "#9aa0a8", "#5b3fa6", "#d1495b", "#ffd84a"


def style():
    for d in filter(None, os.environ.get("PLOT_FONTS", "").split(":")):
        for f in glob.glob(os.path.join(d, "*.ttf")):
            font_manager.fontManager.addfont(f)
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arimo", "Liberation Sans", "DejaVu Sans"],
                         "font.size": 11, "axes.edgecolor": "#b8bec6", "axes.labelcolor": MUTED, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlecolor": INK,
                         "savefig.dpi": 150, "savefig.bbox": "tight"})


def clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def scene_scatter(S, out):
    fig, axes = plt.subplots(1, 5, figsize=(16, 3.6), sharey=True)
    for ax, ds in zip(axes, SETS):
        for sc, v in S[ds].items():
            M = v["methods"]
            x, b, p = (100 * M[m]["auc03"] for m in ("DéjàView alone", "GMR base", "GMR precise"))
            ax.plot([x, x], [b, p], color="#c9ccd2", lw=1, zorder=1)
            ax.scatter(x, p, s=26, facecolor="white", edgecolor=PREC, lw=1.2, zorder=2)
            ax.scatter(x, b, s=24, color=BASE, zorder=3)
        ax.plot([0, 100], [0, 100], color=MUTED, lw=0.8, ls=":")
        ax.set_xlim(-3, 103)
        ax.set_ylim(-3, 103)
        ax.set_title(f"{NAMES[ds]} ({len(S[ds])})")
        ax.set_xlabel("DéjàView alone, AUC@3")
        clean(ax)
    axes[0].set_ylabel("after GMR, AUC@3")
    h = [plt.Line2D([], [], ls="", marker="o", color=BASE, label="GMR base"),
         plt.Line2D([], [], ls="", marker="o", mfc="white", mec=PREC, label="GMR precise (same scene, linked)")]
    axes[-1].legend(handles=h, loc="lower right", frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(out)


def basin(S, Z, out):
    fig, axes = plt.subplots(1, 5, figsize=(16, 3.5), sharey=True)
    bins = np.logspace(np.log10(0.02), np.log10(90), 46)
    for ax, ds in zip(axes, SETS):
        e0 = np.concatenate([Z[f"{ds}|{sc}|DéjàView alone"] for sc in S[ds]])
        e1 = np.concatenate([Z[f"{ds}|{sc}|GMR base"] for sc in S[ds]])
        e0, e1 = np.clip(e0, 0.021, 89), np.clip(e1, 0.021, 89)
        H, _, _ = np.histogram2d(e0, e1, bins=[bins, bins])
        ax.pcolormesh(bins, bins, np.log1p(H.T), cmap="Purples", rasterized=True)
        ax.plot([0.02, 90], [0.02, 90], color=MUTED, lw=0.8, ls=":")
        for t in (1, 3):
            ax.axhline(t, color=PREC if t == 3 else "#e89aa4", lw=0.8)
        ax.set_xscale("log")
        ax.set_yscale("log")
        fixed = ((e0 >= 3) & (e1 < 3)).sum() / max((e0 >= 3).sum(), 1)
        broke = ((e0 < 3) & (e1 >= 3)).sum() / max((e0 < 3).sum(), 1)
        ax.set_title(f"{NAMES[ds]}: {100 * fixed:.0f} % of pairs ≥ 3° fixed", fontsize=10.5)
        ax.text(0.03, 0.97, f"{100 * (e0 < 3).mean():.0f} % → {100 * (e1 < 3).mean():.0f} % of pairs < 3°\n"
                f"{100 * broke:.1f} % of pairs < 3° pushed out", transform=ax.transAxes, va="top", fontsize=8.5,
                color=INK)
        ax.set_xlabel("pair error, DéjàView alone (°)")
    axes[0].set_ylabel("pair error after GMR base (°)")
    fig.tight_layout()
    fig.savefig(out)


def f1_scatter(S, out):
    sets = ["hiroom", "7scenes", "scannetpp", "eth3d"]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.5), sharey=True)
    for ax, ds in zip(axes, sets):
        xs, ys = [], []
        for v in S[ds].values():
            M = v["methods"]
            a, b = M["DéjàView alone"].get("f1"), M["GMR base"].get("f1")
            if a is not None and b is not None:
                xs.append(100 * a)
                ys.append(100 * b)
        ax.scatter(xs, ys, s=24, color=BASE)
        ax.plot([0, 100], [0, 100], color=MUTED, lw=0.8, ls=":")
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 100)
        ax.set_title(f"{NAMES[ds]}: {np.mean(xs):.1f} → {np.mean(ys):.1f}")
        ax.set_xlabel("DéjàView alone, F1")
        clean(ax)
    axes[0].set_ylabel("GMR base, F1")
    fig.tight_layout()
    fig.savefig(out)


def seven_scenes(out):
    sys.path.insert(0, os.path.join(REPO, "scripts"))
    import gmr_analysis as ga

    W = ga.W
    edges = np.array([0, 0.15, 0.3, 0.5, 0.75, 1, 1.5, 2, 3, 10])
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    for ds, col in [("7scenes", PREC), ("scannetpp", BASE), ("hiroom", ALONE)]:
        for run, ls, lab in [("evaluation/dvlt", "--", "alone"), ("tto/dvlt/gmrv_all/k_m384", "-", "GMR base")]:
            R, T, B = [], [], []
            for sc in ga.load(f"{W}/tto/dvlt/gmrv_all/k_m384/metric_results/{ds}_pba.json"):
                gte = np.load(f"{W}/evaluation/dvlt/model_results/{ds}/{sc}/unposed/exports/gt_meta.npz",
                              allow_pickle=True)["extrinsics"]
                ext = np.load(f"{W}/{run}/model_results/{ds}/{sc}/unposed/exports/mini_npz/results.npz")["extrinsics"]
                r, t, rg = ga.pair_errors(ext, gte)
                b = np.linalg.norm(rg[:, :3, 3], axis=1)
                R.append(r)
                T.append(t)
                B.append(b / np.median(b))
            r, t, b = map(np.concatenate, (R, T, B))
            idx = np.digitize(b, edges) - 1
            xm = [np.median(b[idx == k]) for k in range(len(edges) - 1) if (idx == k).sum() > 30]
            tm = [np.median(t[idx == k]) for k in range(len(edges) - 1) if (idx == k).sum() > 30]
            rm = [np.median(r[idx == k]) for k in range(len(edges) - 1) if (idx == k).sum() > 30]
            axes[0].plot(xm, tm, ls, color=col, lw=1.8, marker="o", ms=3.5, label=f"{NAMES[ds]}, {lab}")
            axes[1].plot(xm, rm, ls, color=col, lw=1.8, marker="o", ms=3.5)
    for ax, ttl in zip(axes, ["translation-direction error", "rotation error"]):
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("pair baseline / median baseline of the scene")
        ax.set_ylabel(f"median {ttl} (°)")
        ax.set_title(f"{ttl.capitalize()} by pair baseline")
        ax.axhline(3, color="#e89aa4", lw=0.8)
        clean(ax)
    axes[0].legend(frameon=False, fontsize=8.5, ncol=1, loc="upper right")
    fig.tight_layout()
    fig.savefig(out)


def camera_model(out):
    runs = [("no lens model", "m384_nok", "#c6bce3"), ("k r² + k2 r⁴", "m384_k2", "#8f7cc6"),
            ("+ principal point (base)", "k_m384", BASE)]
    G = os.path.join(REPO, "workspace", "tto", "dvlt", "gmrv_all")
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.6), sharey=False)
    for ax, key, ttl in [(axes[0], "auc03", "AUC@3"), (axes[1], "auc01", "AUC@1")]:
        for k, (lab, run, col) in enumerate(runs):
            vals = []
            for ds in SETS:
                d = json.load(open(f"{G}/{run}/metric_results/{ds}_pba.json"))
                vals.append(100 * d["mean"][key])
            x = np.arange(len(SETS)) + (k - 1) * 0.26
            bars = ax.bar(x, vals, 0.25, color=col, label=lab)
            for bx, v in zip(x, vals):
                ax.text(bx, v + 1, f"{v:.0f}", ha="center", va="bottom", fontsize=7.5, color=INK)
        ax.set_xticks(np.arange(len(SETS)), [NAMES[d] for d in SETS])
        ax.set_title(f"GMR base, DéjàView: {ttl} by lens model")
        ax.set_ylim(0, 108)
        clean(ax)
        ax.grid(axis="x", visible=False)
    axes[0].legend(frameon=False, fontsize=8.5, loc="lower left")
    fig.tight_layout()
    fig.savefig(out)


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(A, "figs")
    os.makedirs(out, exist_ok=True)
    style()
    S = json.load(open(os.path.join(A, "scenes.json")))
    Z = np.load(os.path.join(A, "pairs.npz"))
    scene_scatter(S, os.path.join(out, "scene_scatter.png"))
    basin(S, Z, os.path.join(out, "basin.png"))
    f1_scatter(S, os.path.join(out, "f1_scatter.png"))
    seven_scenes(os.path.join(out, "sevenscenes.png"))
    camera_model(os.path.join(out, "camera_model.png"))
    print("figures in", out)


if __name__ == "__main__":
    main()
