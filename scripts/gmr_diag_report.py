"""Why does GMR precise lose to base on HiRoom? Seed noise and per-match diagnosis (DéjàView, all 81 pose scenes).

    PLOT_FONTS=<dir with .ttf> .venv/bin/python scripts/gmr_diag_report.py [out dir, default results/gmr/analysis]

Reads the seed runs workspace/tto/dvlt/gmrv_all/{k_m384,k_w2}{,_s1,_s2} (seed 0 has no suffix) and the diagnosis
workspace/tto/dvlt/gmr_diag/{base,precise}/diag (scripts/gmr_diag.py, seed 0). Writes figs/seeds.png,
figs/match_errors.png, figs/rounds.png, figs/stages.png and diag_stats.json. Loads every diag npz: run it in a CPU Slurm job, not on
the login node. knowledge: guided-match-refinement ("precise vs base").
"""
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gmr_analysis as ga  # noqa: E402
import gmr_report_figs as rf  # noqa: E402
from gmr_report_figs import BASE, GRID, MUTED, NAMES, PREC, SETS, clean, plt  # noqa: E402

G = os.path.join(ga.W, "tto", "dvlt", "gmrv_all")
D = os.path.join(ga.W, "tto", "dvlt", "gmr_diag")
RUNS = {"base": ["k_m384", "k_m384_s1", "k_m384_s2"], "precise": ["k_w2", "k_w2_s1", "k_w2_s2"]}
BAD = 8.0  # px: a match this far from the true correspondence is an outlier


def load_seeds():
    T = {}  # (version, seed, ds) -> {scene: (auc03, auc01)}
    for v, rs in RUNS.items():
        for s, r in enumerate(rs):
            for ds in SETS:
                d = ga.load(f"{G}/{r}/metric_results/{ds}_pba.json")
                T[v, s, ds] = {sc: (100 * x["auc03"], 100 * x["auc01"]) for sc, x in d.items()}
    return T


def seeds_fig(T, out):
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8), gridspec_kw={"width_ratios": [1, 1, 1.2]})
    summary = {}
    for ax, k, ttl in [(axes[0], 0, "AUC@3"), (axes[1], 1, "AUC@1")]:
        for j, ds in enumerate(SETS + ["mean"]):
            for off, v, col in [(-0.15, "base", BASE), (0.15, "precise", PREC)]:
                ms = []
                for s in range(3):
                    per = [np.mean([x[k] for x in T[v, s, d].values()]) for d in SETS]
                    ms.append(float(np.mean(per)) if ds == "mean" else per[SETS.index(ds)])
                summary[f"{ttl}|{ds}|{v}"] = ms
                ax.scatter([j + off] * 3, ms, s=20, color=col, zorder=3, label=v if j == 0 else None)
                ax.plot([j + off - 0.09, j + off + 0.09], [np.mean(ms)] * 2, color=col, lw=2.2)
        ax.set_xticks(range(6), [NAMES.get(d, "mean") for d in SETS + ["mean"]], fontsize=9)
        ax.set_title(f"{ttl}, three point-sampling seeds")
        clean(ax)
    axes[0].legend(frameon=False, fontsize=9, loc="center left")
    ax = axes[2]  # HiRoom per scene: seed-averaged precise - base, with the per-seed range
    sc = sorted(T["base", 0, "hiroom"])
    b = np.array([[T["base", s, "hiroom"][x][0] for s in range(3)] for x in sc])
    p = np.array([[T["precise", s, "hiroom"][x][0] for s in range(3)] for x in sc])
    d = p.mean(1) - b.mean(1)
    o = np.argsort(d)
    lo, hi = (p.min(1) - b.max(1))[o], (p.max(1) - b.min(1))[o]
    ax.vlines(np.arange(len(sc)), lo, hi, color="#c9ccd2", lw=3)
    ax.scatter(np.arange(len(sc)), d[o], s=22, color=np.where(d[o] < 0, PREC, BASE), zorder=3)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_xticks([])
    ax.set_xlabel("HiRoom scenes, sorted")
    ax.set_ylabel("precise − base, AUC@3")
    ax.set_title(f"HiRoom per scene: mean {d.mean():+.1f}")
    clean(ax)
    fig.tight_layout()
    fig.savefig(out)
    worse = [sc[i] for i in np.argsort(d) if d[i] < -5]
    return summary, worse, dict(zip(sc, d.round(2).tolist()))


def ext_of(R, t):
    return np.concatenate([R, t[..., None]], -1)


def auc1(e):
    """AUC@1 on 0.1° bins, as the benchmark scores it (ga.auc uses 1° bins)."""
    h, _ = np.histogram(e, bins=np.linspace(0, 1, 11))
    return float(np.mean(np.cumsum(h / len(e))))


def stage_auc(z, one=False):
    """AUC@3 (or AUC@1) of the cameras at every stored stage (0 = feed-forward, last = final)."""
    gte = z["gt_ext"]
    out = []
    for R, t in zip(z["R_rounds"], z["t_rounds"]):
        r, tt, _ = ga.pair_errors(ext_of(R, t), gte)
        e = np.maximum(r, tt)
        out.append(100 * (auc1(e) if one else ga.auc(e, 3)))
    return out


def stages(out):
    """Camera AUC after each stage, base (one round) vs precise (two rounds), every set: is round 1 the problem?"""
    res = {}
    fig, axes = plt.subplots(2, len(SETS), figsize=(16, 5.6), sharex=True)
    for j, ds in enumerate(SETS):
        for i, one in enumerate([False, True]):
            ax = axes[i, j]
            ms = {}
            for v in ("base", "precise"):
                S = []
                for f in scene_files(v, ds).values():
                    with np.load(f) as z:
                        S.append(stage_auc({k: z[k] for k in ("gt_ext", "R_rounds", "t_rounds")}, one))
                ms[v] = np.mean(S, 0)
                res[f"{ds}|{v}|{'AUC@1' if one else 'AUC@3'}"] = ms[v].tolist()
            for v, col in [("base", BASE), ("precise", PREC)]:
                m, other = ms[v], ms["precise" if v == "base" else "base"]
                x = [0, 2] if len(m) == 2 else [0, 1, 2]  # base has one round: feed-forward -> final
                ax.plot(x, m, "-o", color=col, ms=4, lw=1.6, label=v)
                up = m[-1] > other[-1] or (m[-1] == other[-1] and v == "precise")
                ax.annotate(f"{m[-1]:.1f}", (2, m[-1]), xytext=(6, 3 if up else -10),
                            textcoords="offset points", fontsize=8, color=col)
            if not one:
                ax.set_title(NAMES[ds])
            ax.set_xticks([0, 1, 2], ["feed-\nforward", "round 1", "final"], fontsize=8)
            ax.set_xlim(-0.2, 2.6)
            clean(ax)
        axes[0, j].set_ylim(0, 102)
        axes[1, j].set_ylim(0, 102)
    axes[0, 0].set_ylabel("AUC@3")
    axes[1, 0].set_ylabel("AUC@1")
    axes[0, 0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(out)
    return res


def match_stats(z, rnd):
    m = (z["obs_round"] == rnd) & np.isfinite(z["obs_e1"])
    if not m.any():
        return None
    ok, e0, e1 = z["obs_gt_ok"][m].astype(bool), z["obs_e0"][m], z["obs_e1"][m]
    return dict(n=int(m.sum()), invisible=float(1 - ok.mean()), e0_med=float(np.median(e0[ok])),
                e1_med=float(np.median(e1[ok])), lt1=float((e1[ok] < 1).mean()),
                bad=float(((e1 > BAD) | ~ok).mean()), bad_vis=float((e1[ok] > BAD).mean()))


def scene_files(v, ds):
    root = f"{D}/{v}/diag/{ds}/"
    return {f[len(root):-4]: f for f in glob.glob(root + "**/*.npz", recursive=True)}


def diag(worse, out_err, out_rounds):
    stats = {}
    sets = ["hiroom", "7scenes", "scannetpp", "eth3d"]  # DTU has no GT depth
    stages = {"base": ("round 1",), "precise": ("round 1 (240×320)", "round 2 (384×512)")}
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.5), sharey=True)
    bins = np.logspace(-1.5, 2.3, 60)
    for ax, ds in zip(axes, sets):
        for v, rnd, col, ls in [("base", 0, BASE, "-"), ("precise", 0, "#e89aa4", "--"), ("precise", 1, PREC, "-")]:
            e1s, per = [], []
            for sc, f in scene_files(v, ds).items():
                z = np.load(f)
                if "obs_e1" not in z:
                    continue
                s = match_stats(z, rnd)
                if s:
                    per.append(s)
                    m = (z["obs_round"] == rnd) & z["obs_gt_ok"].astype(bool)
                    e1s.append(z["obs_e1"][m])
            if not e1s:
                continue
            e1 = np.concatenate(e1s)
            lab = f"{v} {stages[v][rnd]}"
            stats[f"{ds}|{lab}"] = {k: float(np.mean([p[k] for p in per])) for k in per[0]}
            h, _ = np.histogram(np.clip(e1, bins[0], bins[-1]), bins)
            ax.plot(np.sqrt(bins[1:] * bins[:-1]), h / h.sum(), ls, color=col, lw=1.6, label=lab)
        ax.set_xscale("log")
        ax.axvline(1, color=GRID, lw=1)
        ax.set_title(NAMES[ds])
        ax.set_xlabel("kept match − true correspondence (px)")
        clean(ax)
    axes[0].set_ylabel("fraction of kept matches")
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out_err)

    # HiRoom: camera quality after each stage, and match quality, for the scenes precise loses vs the rest
    hb, hp = scene_files("base", "hiroom"), scene_files("precise", "hiroom")
    rows = []
    for sc in sorted(hp):
        zb, zp = np.load(hb[sc]), np.load(hp[sc])
        ab, ap = stage_auc(zb), stage_auc(zp)
        mb, mp1, mp2 = match_stats(zb, 0), match_stats(zp, 0), match_stats(zp, 1)
        rows.append(dict(scene=sc, worse=sc in worse, ff=ab[0], base=ab[-1], prec_r1=ap[1], prec=ap[-1],
                         base_bad=mb["bad"], p1_bad=mp1["bad"], p2_bad=mp2["bad"], base_e1=mb["e1_med"],
                         p1_e1=mp1["e1_med"], p2_e1=mp2["e1_med"], base_e0=mb["e0_med"], p2_e0=mp2["e0_med"],
                         base_inv=mb["invisible"], p2_inv=mp2["invisible"], frames=int(len(zb["gt_ext"]))))
    stats["hiroom_scenes"] = rows
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    ax = axes[0]
    for k, r in enumerate(sorted(rows, key=lambda r: r["prec"] - r["base"])):
        col = PREC if r["worse"] else "#c9ccd2"
        ax.plot([0, 1, 2], [r["ff"], r["prec_r1"], r["prec"]], color=col, lw=1.4 if r["worse"] else 0.8,
                marker="o", ms=3, zorder=3 if r["worse"] else 1)
        ax.scatter([2.25], [r["base"]], color=BASE if r["worse"] else "#d9d4ea", s=14, zorder=3)
    ax.set_xticks([0, 1, 2, 2.25], ["feed-forward", "precise\nround 1", "precise\nfinal", "base"], fontsize=9)
    ax.set_ylabel("AUC@3 of the scene")
    ax.set_title("HiRoom: where precise loses (red: −5 or worse vs base)")
    clean(ax)
    ax = axes[1]
    for r in rows:
        ax.scatter(100 * r["base_bad"], 100 * r["p2_bad"], s=26, color=PREC if r["worse"] else "#9aa0a8")
    lim = max(100 * max(max(r["base_bad"], r["p2_bad"]) for r in rows), 5) * 1.1
    ax.plot([0, lim], [0, lim], ":", color=MUTED, lw=0.8)
    ax.set_xlabel(f"base: kept matches > {BAD:.0f} px off or not visible (%)")
    ax.set_ylabel("precise round 2: same (%)")
    ax.set_title("Outlier matches per HiRoom scene")
    clean(ax)
    fig.tight_layout()
    fig.savefig(out_rounds)
    return stats


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(rf.REPO, "results", "gmr", "analysis")
    os.makedirs(os.path.join(out, "figs"), exist_ok=True)
    rf.style()
    T = load_seeds()
    summary, worse, dscene = seeds_fig(T, os.path.join(out, "figs", "seeds.png"))
    stats = diag(worse, os.path.join(out, "figs", "match_errors.png"), os.path.join(out, "figs", "rounds.png"))
    stats.update(seeds=summary, hiroom_worse=worse, hiroom_delta=dscene,
                 stages=stages(os.path.join(out, "figs", "stages.png")))
    json.dump(stats, open(os.path.join(out, "diag_stats.json"), "w"), indent=1)
    for k, v in summary.items():
        print(f"seeds {k:28s}", " ".join(f"{m:5.1f}" for m in v), f"  mean {np.mean(v):5.1f} sd {np.std(v, ddof=1):.2f}")
    for k, v in stats.items():
        if "|" in k and isinstance(v, dict):
            print(f"match {k:40s}", "  ".join(f"{a} {b:.3f}" for a, b in v.items()))
    for k, v in stats["stages"].items():
        print(f"stage {k:28s}", " ".join(f"{m:5.1f}" for m in v))
    print("HiRoom scenes (AUC@3 ff / base / precise r1 / precise; outliers base / p r1 / p r2; e1 med; e0 med):")
    for r in sorted(stats["hiroom_scenes"], key=lambda r: r["prec"] - r["base"]):
        print(f"  {'*' if r['worse'] else ' '} {r['scene'][-22:]:22s} {r['frames']:2d}fr  {r['ff']:5.1f} {r['base']:5.1f}"
              f" {r['prec_r1']:5.1f} {r['prec']:5.1f} | {100 * r['base_bad']:4.1f} {100 * r['p1_bad']:4.1f}"
              f" {100 * r['p2_bad']:4.1f} % | e1 {r['base_e1']:.2f} {r['p1_e1']:.2f} {r['p2_e1']:.2f}"
              f" | e0 {r['base_e0']:.2f} {r['p2_e0']:.2f}")


if __name__ == "__main__":
    main()
