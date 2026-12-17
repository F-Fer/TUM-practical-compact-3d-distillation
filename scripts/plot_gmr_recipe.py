"""Before / after the one-recipe revision of the GMR versions (2026-12-13): AUC@3, AUC@1 and recon F1 against TTO time
per scene for DéjàView and DA3-SMALL, all 81 pose scenes (F1: 4 sets). AUC = mean over the seeds that exist (0-2), F1 and
time from seed 0. Reads only metric JSONs (login node is fine).

    PLOT_FONTS=<dir with Arimo .ttf> .venv/bin/python scripts/plot_gmr_recipe.py [out dir, default results/gmr]

Writes gmr_recipe_before_after.{png,md}. knowledge: guided-match-refinement ("Answer after the one recipe").
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gmr_analysis as ga  # noqa: E402
import gmr_report_figs as rf  # noqa: E402
from gmr_report_figs import MUTED, clean, plt  # noqa: E402

POSE = ["hiroom", "7scenes", "scannetpp", "dtu64", "eth3d"]
RECON = ["hiroom", "7scenes", "scannetpp", "eth3d"]
VERS = ["turbo", "fast", "base", "precise"]
BEFORE_C, AFTER_C = "#9aa0a8", "#5b3fa6"
# model -> version -> (runs whose pose AUC is averaged (seeds), run for F1 and time)
S = lambda r: [r, r + "_s1", r + "_s2"]  # noqa: E731
RUNS = {
    "dvlt": {
        "before": {"turbo": (["k_e2s3_288"], "k_e2s3_288"), "fast": (["k_m288"], "k_m288"),
                   "base": (S("k_m384"), "k_m384"), "precise": (S("k_w2"), "k_w2")},
        # one-round versions: the depth grid leaves the pose unchanged, so the seeds of the pose runs count
        "after": {"turbo": (["r_turbo"], "r_turbo"), "fast": (["r_fast"], "r_fast"),
                  "base": (S("k_m384"), "s_dg8"), "precise": (["r_precise", "s_b1big_s1", "s_b1big_s2"], "r_precise")},
    },
    "DA3-SMALL": {
        "before": {"turbo": (["v_wide288_e2"], "v_wide288_e2"), "fast": (["v_wide288"], "v_wide288"),
                   "base": (S("v_lite384"), "v_lite384"), "precise": (S("k_w2"), "k_w2")},
        "after": {"turbo": (["r_turbo_wide"], "r_turbo_wide"), "fast": (["r_fast_wide"], "r_fast_wide"),
                  "base": (S("r_base_wide"), "r_base_wide"), "precise": (S("r_precise_wide"), "r_precise_wide")},
        "one round, precise budget": {"precise": (S("r_p1w"), "r_p1w")},
    },
}
NAMES = {"dvlt": "DéjàView", "DA3-SMALL": "DA3-SMALL"}


def run_dir(m, r):
    return os.path.join(ga.W, "tto", m, "gmrv_all", r)


def pose(m, r):
    """Mean AUC@3, AUC@1 over the five sets and mean TTO time per scene (81 scenes), or None."""
    a3, a1, ts = [], [], []
    for ds in POSE:
        d = ga.load(os.path.join(run_dir(m, r), "metric_results", f"{ds}_pba.json"))
        if not d:
            return None
        a3.append(100 * np.mean([v["auc03"] for v in d.values()]))
        a1.append(100 * np.mean([v["auc01"] for v in d.values()]))
        ts += [v["opt_s"] for v in d.values()]
    return np.mean(a3), np.mean(a1), float(np.mean(ts))


def f1(m, r):
    out = []
    for ds in RECON:
        p = os.path.join(run_dir(m, r), "metric_results", f"{ds}_recon_unposed.json")
        if not os.path.exists(p):
            return None
        out.append(100 * json.load(open(p))["mean"]["fscore"])
    return float(np.mean(out))


def collect():
    T = {}
    for m, groups in RUNS.items():
        for g, vs in groups.items():
            for v, (seeds, main) in vs.items():
                ps = [x for x in (pose(m, r) for r in seeds) if x]
                p0 = pose(m, main)
                if not ps or not p0:
                    continue
                T[m, g, v] = {"auc03": np.mean([x[0] for x in ps]), "auc03_sd": np.std([x[0] for x in ps], ddof=1) if len(ps) > 1 else np.nan,
                              "auc01": np.mean([x[1] for x in ps]), "time": p0[2], "f1": f1(m, main), "seeds": len(ps)}
    return T


def plot(T, out):
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.4))
    for i, m in enumerate(RUNS):
        for j, (k, lab) in enumerate([("auc03", "AUC@3"), ("auc01", "AUC@1"), ("f1", "recon F1")]):
            ax = axes[i, j]
            for g, col in [("before", BEFORE_C), ("after", AFTER_C)]:
                pts = [(T[m, g, v]["time"], T[m, g, v][k], v) for v in VERS if (m, g, v) in T and T[m, g, v][k] is not None]
                if not pts:
                    continue
                x, y, names = zip(*pts)
                ax.plot(x, y, "-o", color=col, lw=1.8, ms=6, label=f"{g}", zorder=3 if g == "after" else 2)
                if g == "after" or not any((m, "after", v) in T for v in names):
                    for xx, yy, n in pts:
                        ax.annotate(n, (xx, yy), xytext=(-7, 3), textcoords="offset points", ha="right", va="bottom", fontsize=8,
                                    color=col)
            for v in VERS:  # arrows where a version moved
                b, a = T.get((m, "before", v)), T.get((m, "after", v))
                if b and a and b[k] is not None and a[k] is not None and (abs(b["time"] - a["time"]) > 0.3 or abs(b[k] - a[k]) > 0.3):
                    ax.annotate("", (a["time"], a[k]), (b["time"], b[k]),
                                arrowprops=dict(arrowstyle="->", color=AFTER_C, lw=1, alpha=0.6, shrinkA=4, shrinkB=4))
            for g, vs in RUNS[m].items():
                if g in ("before", "after"):
                    continue
                for v in vs:
                    e = T.get((m, g, v))
                    if e and e[k] is not None:
                        ax.scatter([e["time"]], [e[k]], s=40, facecolor="white", edgecolor=AFTER_C, lw=1.4, zorder=4,
                                   label=g)
            ax.set_xscale("log")
            ax.set_xticks([0.5, 1, 2, 4, 8], ["0.5", "1", "2", "4", "8"])
            ax.xaxis.set_minor_formatter(plt.NullFormatter())
            ax.set_xlim(0.5, 12)
            ax.set_xlabel("TTO time per scene (s, RTX 5090)")
            ax.set_title(f"{NAMES[m]}: {lab}")
            clean(ax)
        axes[i, 0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(out + ".png")


def table(T, out):
    lines = ["| model | version | before: AUC@3 / AUC@1 / F1 / s | after: AUC@3 / AUC@1 / F1 / s |", "|---|---|---|---|"]
    fmt = lambda e: "–" if not e else (f"{e['auc03']:.1f}" + (f" ± {e['auc03_sd']:.1f}" if e["seeds"] > 1 else "") +  # noqa: E731
                                       f" / {e['auc01']:.1f} / " + (f"{e['f1']:.1f}" if e["f1"] is not None else "–") + f" / {e['time']:.2f}")
    for m in RUNS:
        for v in VERS:
            lines.append(f"| {NAMES[m]} | {v} | {fmt(T.get((m, 'before', v)))} | {fmt(T.get((m, 'after', v)))} |")
        for g, vs in RUNS[m].items():
            if g not in ("before", "after"):
                for v in vs:
                    lines.append(f"| {NAMES[m]} | {g} | | {fmt(T.get((m, g, v)))} |")
    open(out + ".md", "w").write("\n".join(lines) + "\n\nAUC: mean over the seeds run (± sd when 3); F1 and time: seed 0.\n")
    print("\n".join(lines))


def main():
    out = os.path.join(sys.argv[1] if len(sys.argv) > 1 else os.path.join(rf.REPO, "results", "gmr"), "gmr_recipe_before_after")
    rf.style()
    T = collect()
    table(T, out)
    plot(T, out)


if __name__ == "__main__":
    main()
