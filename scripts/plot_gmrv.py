"""GMR versions on the development set: pose accuracy against TTO time per scene, every run of
workspace/tto/<model>/gmrv (scripts/gmr_jobs/dev_batch.sh) that covers all scenes of the dev sets.

    .venv/bin/python scripts/plot_gmrv.py [model, default dvlt] [out dir, default results/gmr] [--runs a,b,...]

Time = mean TTO seconds per scene (opt_s); a run started from another run's predictions (source.txt, e.g. B' before
GMR) adds that run's time scene by scene. Panels: AUC@3 averaged over the dev sets (DTU saturates near 100 after BA),
AUC@1 (0.1-degree bins: the precision) and AUC@30. RoMa v2 + BA runs (sba lines) are drawn as their own markers.
Writes dev_versions_<model>.png and .md. knowledge/ideas/guided-match-refinement.md.
"""

import glob
import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SETS = ["dev_dtu", "dev_12scenes", "dev_eth3d"]
INK, MUTED, GRID, SURFACE, AXIS = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb", "#a8a7a1"
FAST, ACC, REF, ROMA = "#2a78d6", "#c2410c", "#52514e", "#7c3aed"


def scene_metrics(run):
    out = {}
    for ds in SETS:
        p = os.path.join(run, "metric_results", f"{ds}_pba.json")
        if os.path.exists(p):
            d = json.load(open(p))
            d.pop("mean", None)
            out[ds] = {k: v for k, v in d.items() if isinstance(v, dict)}
    return out


def n_scenes(model):
    """Scenes per dev set: those with a feed-forward prediction."""
    root = f"{REPO}/workspace/evaluation_dev/{model}/model_results"
    return {ds: len([p for p, _, _ in os.walk(os.path.join(root, ds)) if os.path.basename(p) == "unposed"]) for ds in SETS}


def summarise(run, need, cache):
    if run in cache:
        return cache[run]
    m = scene_metrics(run)
    res = None
    if all(ds in m and len(m[ds]) == need[ds] and need[ds] for ds in SETS):
        src = open(os.path.join(run, "source.txt")).read().strip() if os.path.exists(os.path.join(run, "source.txt")) else ""
        prev = None
        if src and "gmrv" in src:
            prev = scene_metrics(os.path.join(REPO, src))
        t = []
        for ds in SETS:
            for sc, v in m[ds].items():
                t.append(v["opt_s"] + (prev[ds][sc]["opt_s"] if prev else 0.0))
        per = lambda k: {ds: 100 * np.mean([v.get(k, np.nan) for v in m[ds].values()]) for ds in SETS}  # noqa: E731
        res = {"t": float(np.mean(t)), "a3": per("auc03"), "a1": per("auc01"), "a30": per("auc30"),
               "a3_init": per("auc03_init"), "src": os.path.basename(src) if prev else "",
               "mem": float(np.max([v.get("peak_mem_gib", np.nan) for ds in SETS for v in m[ds].values()]))}
    cache[run] = res
    return res


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    model = args[0] if args else "dvlt"
    out = args[1] if len(args) > 1 else f"{REPO}/results/gmr"
    only = next((a.split("=", 1)[1].split(",") for a in sys.argv[1:] if a.startswith("--runs=")), None)
    need = n_scenes(model)
    runs = sorted(glob.glob(f"{REPO}/workspace/tto/{model}/gmrv/*/"))
    cache, rows = {}, []
    for r in runs:
        name = os.path.basename(r.rstrip("/"))
        if only and name not in only:
            continue
        s = summarise(r.rstrip("/"), need, cache)
        if s is None or os.path.exists(os.path.join(r, "pba_config.json")) and not os.path.exists(os.path.join(r, "gmr_config.json")):
            continue  # incomplete, or a PBA pre-alignment (shown through the runs that start from it)
        s["name"] = name
        s["kind"] = "roma" if os.path.exists(os.path.join(r, "sba_config.json")) else ("fast" if name.startswith("f_") else "acc" if name.startswith("a_") else "ref")
        rows.append(s)
    if not rows:
        sys.exit("no complete run")
    rows.sort(key=lambda s: s["t"])
    mean = lambda d: float(np.mean(list(d.values())))  # noqa: E731
    lines = [f"# GMR versions on the dev set ({model}; {', '.join(f'{d} {need[d]}' for d in SETS)} scenes)", "",
             "TTO s per scene (a run from a pre-alignment includes its time); AUC@3 / AUC@1 / AUC@30 means over the 3 dev sets; "
             "per-set AUC@3 and AUC@1 for DTU (AUC@3 saturates there).", "",
             "| run | from | TTO s | AUC@3 | AUC@1 | AUC@30 | DTU @3 | DTU @1 | 12-Scenes @3 | ETH3D @3 | peak GiB |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in rows:
        lines.append(f"| {s['name']} | {s['src']} | {s['t']:.2f} | {mean(s['a3']):.1f} | {mean(s['a1']):.1f} | {mean(s['a30']):.1f} | "
                     f"{s['a3']['dev_dtu']:.1f} | {s['a1']['dev_dtu']:.1f} | {s['a3']['dev_12scenes']:.1f} | {s['a3']['dev_eth3d']:.1f} | {s['mem']:.1f} |")
    s0 = rows[0]
    lines += ["", f"Feed-forward start: AUC@3 {mean(s0['a3_init']):.1f} (DTU {s0['a3_init']['dev_dtu']:.1f}, 12-Scenes "
              f"{s0['a3_init']['dev_12scenes']:.1f}, ETH3D {s0['a3_init']['dev_eth3d']:.1f})."]
    os.makedirs(out, exist_ok=True)
    open(f"{out}/dev_versions_{model}.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))

    plt.rcParams.update({"font.family": "DejaVu Sans"})
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.4), facecolor=SURFACE)
    col = {"fast": FAST, "acc": ACC, "ref": REF, "roma": ROMA}
    for ax, (key, title) in zip(axes, [("a3", "Pose AUC@3 (%), dev mean"), ("a1", "Pose AUC@1 (%), dev mean"), ("a30", "Pose AUC@30 (%), dev mean")]):
        ax.set_facecolor(SURFACE)
        ax.axhline(mean(s0[key + "_init"]) if key == "a3" else np.nan, color=AXIS, lw=1, ls="--")
        for s in rows:
            ax.plot(s["t"], mean(s[key]), "s" if s["kind"] == "roma" else "o", color=col[s["kind"]], ms=7, mec=SURFACE, mew=1.2, zorder=3)
            ax.annotate(s["name"], (s["t"], mean(s[key])), textcoords="offset points", xytext=(5, 3), fontsize=7, color=MUTED)
        ax.set_xscale("log")
        ax.set_title(title, fontsize=11, color=INK, loc="left")
        ax.set_xlabel("TTO time per scene (s), RTX 5090", fontsize=9, color=MUTED)
        ax.grid(color=GRID, lw=0.8)
        ax.tick_params(colors=MUTED, labelsize=8)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(AXIS)
    handles = [plt.Line2D([], [], color=c, lw=0, marker=mk, mec=SURFACE, ms=7, label=lab) for lab, c, mk in
               [("fast direction (f_)", FAST, "o"), ("accurate direction (a_)", ACC, "o"), ("reference / presets", REF, "o"), ("RoMa v2 + BA", ROMA, "s")]]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=9, labelcolor=INK)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(f"{out}/dev_versions_{model}.png", dpi=150, facecolor=SURFACE)
    print(f"wrote {out}/dev_versions_{model}.png")


if __name__ == "__main__":
    main()
