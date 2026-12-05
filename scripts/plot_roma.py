"""RoMa v2 + BA at its four settings vs GMR vs the feed-forward model alone, against total time per scene.

    .venv/bin/python scripts/plot_roma.py [out dir, default results/gmr]

Runs: workspace/tto/<model>/roma/<setting>_q8 (scripts/gmr_jobs/roma_settings.sh, F1 from roma_f1.sh) and
workspace/tto/<model>/gmr/a_d3_w2[_pd] (gmr_jobs/w2_all.sh), all 81 pose scenes; recon F1 on HiRoom, 7-Scenes,
ScanNet++ and ETH3D (recon_unposed). A run is drawn only when it covers every scene. Writes roma_compute.png and
roma_compute.md (the numbers of the figure). knowledge: fast-sparse-ba, guided-match-refinement.
"""

import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
POSE = ["hiroom", "7scenes", "scannetpp", "dtu64", "eth3d"]
RECON = ["hiroom", "7scenes", "scannetpp", "eth3d"]
SETTINGS = ["turbo", "fast", "base", "precise"]
# name, colour (as in the other plots: DA3-SMALL slot 1 of plot_compute.py, DéjàView of plot_da3_res.py), forward time
# per scene on the RTX 5090 (full-benchmark medians: SMALL knowledge/evaluation.md; DéjàView K = 12, dejaview-speed)
MODELS = {"DA3-SMALL": ("DA3-SMALL", "#2a78d6", 0.37), "dvlt": ("DéjàView", "#eda100", 0.96)}
# DA3-SMALL's own recon F1 (results/da3_bench/DA3-SMALL/comparison.md, tum1): no recon JSONs on tum2
FF_F1 = {"DA3-SMALL": {"hiroom": 18.47, "7scenes": 38.99, "scannetpp": 32.89, "eth3d": 38.98}}
INK, MUTED, GRID, SURFACE, AXIS = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb", "#a8a7a1"


def load(path):
    if not os.path.exists(path):
        return None
    d = json.load(open(path))
    d.pop("mean", None)
    return {k: v for k, v in d.items() if isinstance(v, dict)}


def n_scenes(model):
    return {d: len(load(f"{REPO}/workspace/evaluation/{model}/metric_results/{d}_pose.json") or {}) for d in POSE}


def pose_run(run, need):
    """Per-dataset means of a TTO run's pose metrics, its feed-forward start (_init) and mean TTO time; None unless
    complete."""
    per = {d: load(f"{run}/metric_results/{d}_pba.json") for d in POSE}
    if any(per[d] is None or len(per[d]) != need[d] for d in POSE):
        return None
    out = {k: {d: 100 * np.mean([v[k] for v in per[d].values()]) for d in POSE}
           for k in ("auc03", "auc30", "auc03_init", "auc30_init")}
    out["tto_s"] = np.mean([v["opt_s"] for d in POSE for v in per[d].values()])
    return out


def f1_of(run, need):
    per = {d: load(f"{run}/metric_results/{d}_recon_unposed.json") for d in RECON}
    if any(per[d] is None or len(per[d]) != need[d] for d in RECON):
        return None
    return {d: 100 * np.mean([v["fscore"] for v in per[d].values()]) for d in RECON}


def mean(d):
    return float(np.mean(list(d.values()))) if d else float("nan")


def collect():
    rows = []  # (model, method, label, total_s, tto_s, auc03 per set, auc30 per set, f1 per set)
    for m, (_, _, fwd) in MODELS.items():
        need = n_scenes(m)
        ff_f1 = f1_of(f"{REPO}/workspace/evaluation/{m}", need) or FF_F1.get(m)
        ff = None
        for s in SETTINGS:
            run = f"{REPO}/workspace/tto/{m}/roma/{s}_q8"
            p = pose_run(run, need)
            if p is None:
                continue
            if ff is None:
                ff = (m, "feed-forward", "alone", fwd, 0.0, p["auc03_init"], p["auc30_init"], ff_f1)
                rows.append(ff)
            rows.append((m, "RoMa + BA", s, fwd + p["tto_s"], p["tto_s"], p["auc03"], p["auc30"], f1_of(run, need)))
        g = pose_run(f"{REPO}/workspace/tto/{m}/gmr/a_d3_w2", need)
        if g is not None:
            rows.append((m, "GMR", "W2", fwd + g["tto_s"], g["tto_s"], g["auc03"], g["auc30"],
                         f1_of(f"{REPO}/workspace/tto/{m}/gmr/a_d3_w2", need)))
            pd = pose_run(f"{REPO}/workspace/tto/{m}/gmr/a_d3_w2_pd", need)
            f1 = f1_of(f"{REPO}/workspace/tto/{m}/gmr/a_d3_w2_pd", need)
            if pd is not None and f1 is not None:  # depth-only PBA at the end: poses unchanged
                t = g["tto_s"] + pd["tto_s"]
                rows.append((m, "GMR", "W2 + depth PBA", fwd + t, t, g["auc03"], g["auc30"], f1))
    return rows


def table(rows, path):
    fmt = lambda x: "–" if x is None or x != x else f"{x:.1f}"  # noqa: E731
    lines = ["# RoMa v2 + BA settings vs GMR, all 81 pose scenes (RTX 5090)", "",
             "Total time = feed-forward forward pass + TTO per scene (mean); AUC over 5 sets (HiRoom, 7-Scenes, "
             "ScanNet++, DTU-64, ETH3D), recon F1 (unposed) over 4 (no DTU). Per-set AUC@3 in the last columns.", "",
             "| model | method | setting | total s | TTO s | AUC@3 | AUC@30 | F1 | " + " | ".join(POSE) + " |",
             "|---|---|---|---|---|---|---|---|" + "---|" * len(POSE)]
    for m, meth, lab, tot, tto, a3, a30, f1 in rows:
        lines.append(f"| {MODELS[m][0]} | {meth} | {lab} | {tot:.2f} | {tto:.2f} | {fmt(mean(a3))} | {fmt(mean(a30))} | "
                     f"{fmt(mean(f1) if f1 else None)} | " + " | ".join(fmt(a3[d]) for d in POSE) + " |")
    open(path, "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


def figure(rows, path):
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.4), facecolor=SURFACE)
    panels = [("Pose AUC@3 (%), 81 scenes", 5), ("Pose AUC@30 (%), 81 scenes", 6), ("Recon F1 (%, unposed), 4 sets", 7)]
    for ax, (title, k) in zip(axes, panels):
        ax.set_facecolor(SURFACE)
        for m, (name, col, _) in MODELS.items():
            mine = [r for r in rows if r[0] == m and (r[k] if k == 7 else True)]
            val = lambda r: mean(r[k])  # noqa: E731
            ff = [r for r in mine if r[1] == "feed-forward"]
            roma = [r for r in mine if r[1] == "RoMa + BA"]
            gmr = [r for r in mine if r[1] == "GMR" and (k == 7 or r[2] == "W2")]
            for r in ff:
                ax.plot(r[3], val(r), "o", ms=8, mfc=SURFACE, mec=col, mew=2, zorder=3)
                ax.annotate("alone", (r[3], val(r)), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8, color=MUTED)
            if roma:
                ax.plot([r[3] for r in roma], [val(r) for r in roma], "-o", color=col, lw=2, ms=7, mec=SURFACE, mew=1.5, zorder=3)
                if m == "dvlt":  # the settings sit at the same times on both lines: label the upper one only
                    for r in roma:
                        off, ha = {"turbo": ((-3, 7), "right"), "fast": ((0, -15), "center"), "base": ((3, 7), "left")}.get(r[2], ((0, 7), "center"))
                        ax.annotate(r[2], (r[3], val(r)), textcoords="offset points", xytext=off, ha=ha, fontsize=8, color=MUTED)
            for r in gmr:  # labels to the left, where the plot is empty; W2 below, + depth PBA above (F1 panel)
                ax.plot(r[3], val(r), "D", color=col, ms=8, mec=SURFACE, mew=1.5, zorder=4)
                dy = -3 if k != 7 else (-11 if r[2] == "W2" else 4)
                ax.annotate("GMR " + r[2], (r[3], val(r)), textcoords="offset points", xytext=(-8, dy), ha="right", fontsize=8, color=MUTED)
        ax.set_xscale("log")
        ax.set_xlim(0.3, 300)
        ax.margins(y=0.1)
        ax.set_xticks([0.5, 1, 2, 5, 10, 20, 50, 100, 200])
        ax.set_xticklabels(["0.5", "1", "2", "5", "10", "20", "50", "100", "200"])
        ax.set_title(title, fontsize=11, color=INK, loc="left")
        ax.set_xlabel("forward + TTO time per scene (s), RTX 5090", fontsize=9, color=MUTED)
        ax.grid(color=GRID, lw=0.8)
        ax.tick_params(colors=MUTED, labelsize=8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(AXIS)
    handles = [plt.Line2D([], [], color=c, lw=2, marker="o", mec=SURFACE, label=n) for n, c, _ in MODELS.values()]
    handles += [plt.Line2D([], [], color=AXIS, lw=2, marker="o", mec=SURFACE, label="RoMa v2 + BA (setting)"),
                plt.Line2D([], [], color=AXIS, lw=0, marker="D", mec=SURFACE, label="GMR"),
                plt.Line2D([], [], color=AXIS, lw=0, marker="o", mfc=SURFACE, mew=2, label="feed-forward alone")]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=9, labelcolor=INK)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    print(f"wrote {path}")


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else f"{REPO}/results/gmr"
    os.makedirs(out, exist_ok=True)
    rows = collect()
    table(rows, f"{out}/roma_compute.md")
    figure(rows, f"{out}/roma_compute.png")


if __name__ == "__main__":
    main()
