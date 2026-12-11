"""RoMa v2 + BA at its four settings vs GMR vs the feed-forward model alone, against total time per scene.

    .venv/bin/python scripts/plot_roma.py [out dir, default results/gmr]

Runs: workspace/tto/<model>/roma/<setting>_q8 (scripts/gmr_jobs/roma_settings.sh, F1 from roma_f1.sh) and
<setting>_q8k (the same RoMa tracks, BA with the camera model k r^2 + k2 r^4 and a free principal point,
gmr_jobs/roma_k.sh); the GMR versions turbo / fast / base / precise (gmr_ba.py PRESETS, chosen on the dev set,
workspace/tto/<model>/gmrv_all/<run>, per model: DéjàView gmr_jobs/versions_k.sh, DA3-SMALL
versions_v2.sh; the other family in the table only) and precise + depth-only PBA (_pd); the first GMR
reference W2 without the camera model (workspace/tto/<model>/gmr/a_d3_w2[_pd], gmr_jobs/w2_all.sh) in the table
only once the versions exist. All 81 pose scenes; recon F1 on HiRoom, 7-Scenes, ScanNet++ and ETH3D (recon_unposed).
COLMAP from scratch (scripts/colmap_sfm.py, workspace/tto/colmap/<mapper>[_pp]; no model, the same values next to both,
its time = SIFT + matching + mapping): the default incremental and global mapper in the figure, the variants that refine
the principal point in the table.
Time per scene, mean over the 81 scenes, image loading excluded for every method: the model's forward pass of that scene
(timings.jsonl of its benchmark run) + TTO (opt_s, timed after the images are loaded); COLMAP's and GLUEMAP's wall times
include decoding the images, so the decoding time measured with their readers (scripts/time_image_loading.py,
workspace/tto/image_loading/{colmap,pil}.json) is subtracted per scene.
A run is drawn only when it covers every scene; the figure shows the camera-model RoMa runs when all four are there. Writes roma_compute.png and roma_compute.md (the numbers of the figure).
GLUEMAP (scripts/gluemap_run.py, workspace/tto/gluemap/<pi3|dvlt|da3-small>): triangles once a run covers every scene.
Glob3R (scripts/glob3r_run.py, workspace/tto/glob3r/<run>): a plus once a run covers every scene, with its recon F1
(slurm_glob3r_f1.sh) in the third panel when all four sets are scored.
knowledge: fast-sparse-ba, guided-match-refinement, colmap-baseline, gluemap-baseline, glob3r-baseline.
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
# the GMR versions (all with radial=2 refine_pp=1): name -> run in workspace/tto/<model>/gmrv_all, chosen per model on
# its dev results (2026-12-06): DéjàView the one-round family (gmr_jobs/versions_k.sh), DA3-SMALL the wide family
# (versions_v2.sh: refiner 4 at 1/4 resolution first, which SMALL's larger errors need and which costs DéjàView
# HiRoom / ScanNet++ precision). The other family is in the table only.
FAM_K = [("turbo", "k_e2s3_288"), ("fast", "k_m288"), ("base", "k_m384"), ("precise", "k_w2")]
FAM_W = [("turbo", "v_wide288_e2"), ("fast", "v_wide288"), ("base", "v_lite384"), ("precise", "k_w2")]
VERSIONS = {"dvlt": (FAM_K, FAM_W[:3], "GMR (wide family)"), "DA3-SMALL": (FAM_W, FAM_K[:3], "GMR (one-round family)")}
# table only: a precise without W2's wide round (two rounds 288 -> 384, dev = W2 at 9.2 vs 11 s; benchmark = W2 too)
EXTRA = {"dvlt": [("precise, no wide round", "k_n2_288")], "DA3-SMALL": []}
# name, colour (as in the other plots: DA3-SMALL slot 1 of plot_compute.py, DéjàView of plot_da3_res.py); the forward
# time per scene comes from forward_s()
MODELS = {"DA3-SMALL": ("DA3-SMALL", "#2a78d6"), "dvlt": ("DéjàView", "#eda100")}
LOADING = f"{REPO}/workspace/tto/image_loading"  # scripts/time_image_loading.py: <reader>.json
# DA3-SMALL's own recon F1 (results/da3_bench/DA3-SMALL/comparison.md, tum1): no recon JSONs on tum2
FF_F1 = {"DA3-SMALL": {"hiroom": 18.47, "7scenes": 38.99, "scannetpp": 32.89, "eth3d": 38.98}}
# COLMAP (scripts/colmap_sfm.py): label, run dir in workspace/tto/colmap, drawn in the figure
COLMAP = [("incremental", "incremental", True), ("global", "global", True),
          ("incremental, pp refined", "incremental_pp", False), ("global, pp refined", "global_pp", False)]
COLMAP_COL = "#52514e"  # neutral: a reference without a feed-forward model
# GLUEMAP (scripts/gluemap_run.py, workspace/tto/gluemap/<run>): label, run, model key (colour; None: its own Pi3,
# neutral like COLMAP). Its time is the whole pipeline per scene (retrieval, pair check, backbone on the local stars,
# tracking, global SfM and BA), the backbone's forward passes included.
GLUEMAP = [("Pi3 (its default)", "pi3", None), ("DéjàView", "dvlt", "dvlt"), ("DA3-SMALL", "da3-small", "DA3-SMALL")]
# Glob3R (scripts/glob3r_run.py, workspace/tto/glob3r/<run>): label, run, model key (None: its own Pi3X, neutral). Its time
# is the whole pipeline per scene (Pi3X windows + matching head, retrieval, rotation averaging, global positioning, BA)
# without model / image loading.
GLOB3R = [("Pi3X (its default)", "default", None)]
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


def colmap_run(run, need, load_s=None):
    """Per-dataset means of a COLMAP run (colmap_score.py), registration rate per set and mean time; None unless complete.
    load_s ({ds: {scene: s}}, from loading()): the image decoding inside the run's wall time, subtracted per scene."""
    per = {d: load(f"{run}/metric_results/{d}_pba.json") for d in POSE}
    if any(per[d] is None or len(per[d]) != need[d] for d in POSE):
        return None
    out = {k: {d: 100 * np.mean([v[k] for v in per[d].values()]) for d in POSE} for k in ("auc03", "auc30", "reg_rate")}
    out["tto_s"] = np.mean([v["opt_s"] - (load_s[d][sc] if load_s else 0.0) for d in POSE for sc, v in per[d].items()])
    return out


def forward_s(model):
    """Mean forward time per pose scene on the RTX 5090: the unposed calls of the 81 pose scenes in the model's benchmark
    run (run_bench.py's timings.jsonl: the synced forward pass, image loading and preprocessing excluded; DéjàView K = 12).
    The mean, as for the TTO times: the 100-frame scenes take 2-3x the median (DéjàView 1.27 s vs 0.96 s). The process's
    first call carries its warm-up (DéjàView +0.7 s on one scene, < 0.01 s on the mean)."""
    rows = [json.loads(line) for line in open(f"{REPO}/workspace/evaluation/{model}/timings.jsonl")]
    f = [r["forward_s"] for r in rows if not r["posed"] and r["task"].split("/")[0] in POSE]
    assert len(f) == sum(n_scenes(model).values()), (model, len(f))
    return float(np.mean(f))


def loading(reader, need):
    """Decoding time per scene with a pipeline's reader ({ds: {scene: s}}), for every scene of need."""
    path = f"{LOADING}/{reader}.json"
    if not os.path.exists(path):
        raise SystemExit(f"{path} is missing: sbatch scripts/slurm_image_loading.sh")
    d = json.load(open(path))["datasets"]
    assert all(len(d[ds]) == need[ds] for ds in POSE), path
    return {ds: {sc: v["load_s"] for sc, v in d[ds].items()} for ds in POSE}


def name(m):
    return MODELS[m][0] if m in MODELS else "Pi3" if m == "gluemap_pi3" else "Pi3X" if m == "glob3r_pi3x" else "–"


def f1_of(run, need):
    per = {d: load(f"{run}/metric_results/{d}_recon_unposed.json") for d in RECON}
    if any(per[d] is None or len(per[d]) != need[d] for d in RECON):
        return None
    return {d: 100 * np.mean([v["fscore"] for v in per[d].values()]) for d in RECON}


def mean(d):
    return float(np.mean(list(d.values()))) if d else float("nan")


NOTES = []  # footnotes for the table
TIMES = {}  # mean forward time per model and mean decoding time per reader, for the table's header


def collect():
    rows = []  # (model, method, label, total_s, tto_s, auc03 per set, auc30 per set, f1 per set)
    for m in MODELS:
        need = n_scenes(m)
        fwd = TIMES[m] = forward_s(m)
        ff_f1 = f1_of(f"{REPO}/workspace/evaluation/{m}", need) or FF_F1.get(m)
        ff = None
        for suf, meth in (("q8", "RoMa + BA (1 radial)"), ("q8k", "RoMa + BA")):
            for s in SETTINGS:
                run = f"{REPO}/workspace/tto/{m}/roma/{s}_{suf}"
                p = pose_run(run, need)
                if p is None:
                    continue
                if ff is None:
                    ff = (m, "feed-forward", "alone", fwd, 0.0, p["auc03_init"], p["auc30_init"], ff_f1)
                    rows.append(ff)
                f1 = f1_of(run, need)
                if f1 is None and suf == "q8k":  # the camera-model BA diverged on a scene whose ETH3D fusion can't be
                    f1 = f1_of(f"{REPO}/workspace/tto/{m}/roma/{s}_q8", need)  # scored (OOM): the same tracks' q8 F1
                    if f1 is not None:
                        NOTES.append(f"{MODELS[m][0]} RoMa + BA {s}: F1 of the `{s}_q8` run (one radial coefficient); "
                                     f"the `_q8k` BA diverged on ETH3D office (depths up to 23 km) and its fusion was "
                                     f"killed at 56 GB RAM.")
                rows.append((m, meth, s, fwd + p["tto_s"], p["tto_s"], p["auc03"], p["auc30"], f1))

        def gmr_rows(run, meth, lab):
            g = pose_run(run, need)
            if g is None:
                return
            rows.append((m, meth, lab, fwd + g["tto_s"], g["tto_s"], g["auc03"], g["auc30"], f1_of(run, need)))
            pd = pose_run(run + "_pd", need)
            f1 = f1_of(run + "_pd", need)
            if pd is not None and f1 is not None:  # depth-only PBA at the end: poses unchanged
                t = g["tto_s"] + pd["tto_s"]
                rows.append((m, meth, lab + " + depth PBA", fwd + t, t, g["auc03"], g["auc30"], f1))

        gmr_rows(f"{REPO}/workspace/tto/{m}/gmr/a_d3_w2", "GMR (1 radial)", "W2")
        chosen, other, other_name = VERSIONS[m]
        for lab, run in other:
            gmr_rows(f"{REPO}/workspace/tto/{m}/gmrv_all/{run}", other_name, lab)
        for lab, run in chosen:
            gmr_rows(f"{REPO}/workspace/tto/{m}/gmrv_all/{run}", "GMR", lab)
        for lab, run in EXTRA[m]:
            gmr_rows(f"{REPO}/workspace/tto/{m}/gmrv_all/{run}", "GMR (alternative)", lab)
    need = n_scenes("dvlt")  # the same 81 scenes for every model
    load_colmap, load_pil = loading("colmap", need), loading("pil", need)
    for r, ld in (("colmap", load_colmap), ("pil", load_pil)):
        TIMES[r] = float(np.mean([s for d in ld.values() for s in d.values()]))
    if os.path.exists(f"{LOADING}/cv2.json"):  # GMR's reader (sba_fast.load_images), for reference only
        TIMES["cv2"] = float(np.mean([s for d in loading("cv2", need).values() for s in d.values()]))
    for lab, d, _ in COLMAP:
        c = colmap_run(f"{REPO}/workspace/tto/colmap/{d}", need, load_colmap)
        if c is None:
            continue
        rows.append(("colmap", "COLMAP", lab, c["tto_s"], c["tto_s"], c["auc03"], c["auc30"], None))
        NOTES.append(f"COLMAP {lab}: frames registered (%) " + ", ".join(f"{k} {v:.1f}" for k, v in c["reg_rate"].items())
                     + "; a pair with an unregistered frame counts as a failure.")
    for lab, d, m in GLUEMAP:
        c = colmap_run(f"{REPO}/workspace/tto/gluemap/{d}", need, load_pil)  # same scorer and format as COLMAP
        if c is None:
            continue
        rows.append((m or "gluemap_pi3", "GLUEMAP", "", c["tto_s"], c["tto_s"], c["auc03"], c["auc30"], None))
        NOTES.append(f"GLUEMAP with {lab}: frames registered (%) " + ", ".join(f"{k} {v:.1f}" for k, v in c["reg_rate"].items())
                     + "; time = the whole pipeline with the backbone's forward passes, one decoding of the images "
                     "subtracted.")
    for lab, d, m in GLOB3R:
        run = f"{REPO}/workspace/tto/glob3r/{d}"
        c = colmap_run(run, need)  # same scorer and format as COLMAP
        if c is None:
            continue
        f1 = f1_of(run, need)  # None unless every scene of the four sets is scored (a failed scene has no depth)
        rows.append((m or "glob3r_pi3x", "Glob3R", "", c["tto_s"], c["tto_s"], c["auc03"], c["auc30"], f1))
        NOTES.append(f"Glob3R with {lab}: frames registered (%) " + ", ".join(f"{k} {v:.1f}" for k, v in c["reg_rate"].items())
                     + "; time = the whole pipeline without model and image loading.")
    return rows


def table(rows, path):
    fmt = lambda x: "–" if x is None or x != x else f"{x:.1f}"  # noqa: E731
    lines = ["# RoMa v2 + BA settings vs GMR, all 81 pose scenes (RTX 5090)", "",
             "\"(1 radial)\": the BA's first camera model (one radial coefficient, principal point fixed); the others "
             "refine k r^2 + k2 r^4 and the shared principal point (radial=2 refine_pp=1).", "",
             "GMR: the versions chosen per model on its dev results (DéjàView: one round of refiners 4@2, 4, 2; "
             "DA3-SMALL: the wide family, refiner 4 at 1/4 resolution first; precise = W2 for both); the other "
             "family is listed under its own name.", "",
             "Total time = the model's forward pass + TTO per scene, mean over the 81 scenes (forward: each scene's time "
             f"in the benchmark run, mean {TIMES['dvlt']:.2f} s for DéjàView, {TIMES['DA3-SMALL']:.2f} s for DA3-SMALL). "
             "Image loading is excluded for every method: GMR, RoMa + BA, the forward passes and Glob3R are timed after "
             "the images are loaded; from COLMAP's and GLUEMAP's wall times the decoding of the scene's images, timed "
             f"with their readers (scripts/time_image_loading.py), is subtracted per scene: mean {TIMES['colmap']:.2f} s "
             f"(COLMAP's grey reader) and {TIMES['pil']:.2f} s (PIL, GLUEMAP's)"
             + (f"; GMR's reader (cv2) takes {TIMES['cv2']:.2f} s" if "cv2" in TIMES else "") + ". "
             "AUC over 5 sets (HiRoom, 7-Scenes, ScanNet++, DTU-64, ETH3D), recon F1 (unposed) over 4 (no DTU). Per-set "
             "AUC@3 in the last columns.", "",
             "COLMAP 4.2 from scratch (no model): SIFT and exhaustive matching on the GPU, mapping on 16 CPU cores, one "
             "shared RADIAL camera per scene, otherwise COLMAP's defaults (principal point fixed; \"pp refined\": "
             "refined in the mappers' BA); time = SIFT + matching + mapping without the image decoding (its reader runs "
             "alongside the GPU SIFT, so this is a lower bound).", "",
             "GLUEMAP (CVPR 2026, global SfM on a feed-forward model; its defaults, SIMPLE_PINHOLE camera, except a RADIAL "
             "camera on ETH3D's raw fisheye DSLR images, as for COLMAP; SIMPLE_PINHOLE gave Pi3 15.0 AUC@3 there): with its "
             "own backbone Pi3 and with DéjàView / DA3-SMALL in its place (the same start as GMR); time = its whole "
             "pipeline per scene (retrieval, Doppelgangers++ pair check, the backbone on local stars + VGGSfM "
             "tracking, global SfM, BA) without one decoding of the images (its stages decode them more than once).", "",
             "Glob3R (NeurIPS 2026; frozen Pi3X + its trained dense matching head, keyframe tracks, rotation averaging, "
             "global positioning, BA with one shared SIMPLE_RADIAL camera): its released unordered configuration on every "
             "set; time = its whole pipeline per scene without model and image loading; F1 from its per-frame depth "
             "(the Pi3X point map's z, rescaled per camera to the final BA, as its dense export).", "",
             "| model | method | setting | total s | TTO s | AUC@3 | AUC@30 | F1 | " + " | ".join(POSE) + " |",
             "|---|---|---|---|---|---|---|---|" + "---|" * len(POSE)]
    for m, meth, lab, tot, tto, a3, a30, f1 in rows:
        lines.append(f"| {name(m)} | {meth} | {lab} | {tot:.2f} | {tto:.2f} | {fmt(mean(a3))} | {fmt(mean(a30))} | "
                     f"{fmt(mean(f1) if f1 else None)} | " + " | ".join(fmt(a3[d]) for d in POSE) + " |")
    lines += [""] + [f"- {n}" for n in NOTES]
    open(path, "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


def unstack(fig, labels, gap=10):
    """Moves the GLUEMAP labels of a panel apart after the layout: bottom-up by their point, each at least gap pt above
    the one below (the backbones' points can nearly coincide, e.g. at AUC@30)."""
    fig.canvas.draw()
    for ax in {t[0] for t in labels}:
        prev = None
        for _, a, x, y in sorted((t for t in labels if t[0] is ax), key=lambda t: t[3]):
            py = ax.transData.transform((x, y))[1] * 72 / fig.dpi  # the point, in pt
            ly = py - 3 if prev is None else max(py - 3, prev + gap)
            a.set_position((8, ly - py))  # xytext, offset pt
            prev = ly


def figure(rows, path):
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.4), facecolor=SURFACE)
    labels = []  # GLUEMAP labels (axis, annotation, x, y), moved apart by unstack
    panels = [("Pose AUC@3 (%), 81 scenes", 5), ("Pose AUC@30 (%), 81 scenes", 6), ("Recon F1 (%, unposed), 4 sets", 7)]
    for ax, (title, k) in zip(axes, panels):
        ax.set_facecolor(SURFACE)
        for m, (_, col) in MODELS.items():
            mine = [r for r in rows if r[0] == m and (r[k] if k == 7 else True)]
            val = lambda r: mean(r[k])  # noqa: E731
            ff = [r for r in mine if r[1] == "feed-forward"]
            roma = [r for r in mine if r[1] == "RoMa + BA"]
            if len(roma) < len(SETTINGS):
                roma = [r for r in mine if r[1] == "RoMa + BA (1 radial)"]
            vers = [r for r in mine if r[1] == "GMR" and "depth PBA" not in r[2]]
            vers_pd = []  # precise + depth-only PBA: table only (PBA ignores the BA's k / k2: DéjàView F1 73.1 -> 72.0)
            gmr = [] if vers else [r for r in mine if r[1] == "GMR (1 radial)" and (k == 7 or r[2] == "W2")]
            for r in ff:
                ax.plot(r[3], val(r), "o", ms=8, mfc=SURFACE, mec=col, mew=2, zorder=3)
                ax.annotate("alone", (r[3], val(r)), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8, color=MUTED)
            if roma:
                ax.plot([r[3] for r in roma], [val(r) for r in roma], "-o", color=col, lw=2, ms=7, mec=SURFACE, mew=1.5, zorder=3)
                if m == "dvlt":  # the settings sit at the same times on both lines: label the upper one only, below it
                    for r in roma:  # (above it are the GMR versions)
                        ax.annotate(r[2], (r[3], val(r)), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8, color=MUTED)
            if vers:  # the GMR versions: a dashed line of diamonds; names on the DéjàView line (same times on both)
                ax.plot([r[3] for r in vers], [val(r) for r in vers], "--D", color=col, lw=1.5, ms=8, mec=SURFACE, mew=1.5, zorder=4)
                if m == "dvlt":  # turbo to the left (fast sits close to it), the others above
                    for r in vers:
                        off, ha = ((-8, -3), "right") if r[2] == "turbo" else ((0, 8), "center")
                        ax.annotate(r[2], (r[3], val(r)), textcoords="offset points", xytext=off, ha=ha, fontsize=8, color=INK)
                elif k == 5:  # DA3-SMALL's versions are another family: named too, below right (AUC@3 panel only)
                    for r in vers:
                        ax.annotate(r[2], (r[3], val(r)), textcoords="offset points", xytext=(6, -12), ha="left", fontsize=8, color=INK)
            for r in vers_pd:  # precise + depth-only PBA (F1 panel): an open diamond
                ax.plot(r[3], val(r), "D", ms=8, mfc=SURFACE, mec=col, mew=2, zorder=4)
                ax.annotate("+ depth PBA", (r[3], val(r)), textcoords="offset points", xytext=(8, -3), ha="left", fontsize=8, color=MUTED)
            for r in gmr:  # labels to the left, where the plot is empty; W2 below, + depth PBA above (F1 panel)
                ax.plot(r[3], val(r), "D", color=col, ms=8, mec=SURFACE, mew=1.5, zorder=4)
                dy = -3 if k != 7 else (-11 if r[2] == "W2" else 4)
                ax.annotate("GMR " + r[2], (r[3], val(r)), textcoords="offset points", xytext=(-8, dy), ha="right", fontsize=8, color=MUTED)
        ax.set_xscale("log")
        far = any(r[1] == "GLUEMAP" for r in rows)  # GLUEMAP takes minutes per scene
        ticks = [0.5, 1, 2, 5, 10, 20, 50, 100, 200] + ([500, 1000] if far else [])
        ax.set_xlim(0.3, 8000 if far else 300)  # GLUEMAP's labels go right of its triangles (left of them: RoMa, COLMAP)
        ax.margins(y=0.1)
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{t:g}" for t in ticks])
        ax.set_title(title, fontsize=11, color=INK, loc="left")
        ax.set_xlabel("time per scene (s): forward + TTO, image loading excluded, RTX 5090", fontsize=9, color=MUTED)
        ax.grid(color=GRID, lw=0.8)
        ax.tick_params(colors=MUTED, labelsize=8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(AXIS)
        for r in rows:  # COLMAP (no F1): grey squares, the defaults only (pp refined: within 0.2 AUC, table only)
            if r[0] != "colmap" or k == 7 or not dict((lab, f) for lab, _, f in COLMAP)[r[2]]:
                continue
            ax.plot(r[3], mean(r[k]), "s", color=COLMAP_COL, ms=8, mec=SURFACE, mew=1.5, zorder=5)
            # AUC@3: incremental sits on DA3-SMALL's RoMa base, whose line runs on to the right: labels to the left
            off, ha = ((8, -3), "left") if k != 5 else (((-8, -13) if r[2] == "incremental" else (-8, -3)), "right")
            ax.annotate("COLMAP " + r[2], (r[3], mean(r[k])), textcoords="offset points", xytext=off, ha=ha, fontsize=8,
                        color=INK)
        for r in rows:  # GLUEMAP (no F1): triangles, in the backbone's colour (its own Pi3: neutral)
            if r[1] != "GLUEMAP" or k == 7:
                continue
            col = MODELS[r[0]][1] if r[0] in MODELS else COLMAP_COL
            ax.plot(r[3], mean(r[k]), "^", color=col, ms=9, mec=SURFACE, mew=1.5, zorder=5)
            a = ax.annotate("GLUEMAP + " + name(r[0]), (r[3], mean(r[k])), textcoords="offset points", xytext=(8, -3),
                            ha="left", fontsize=8, color=INK)
            labels.append((ax, a, r[3], mean(r[k])))
        for r in rows:  # Glob3R: a plus (its own Pi3X: neutral); F1 too when scored
            if r[1] != "Glob3R" or (k == 7 and not r[7]):
                continue
            col = MODELS[r[0]][1] if r[0] in MODELS else COLMAP_COL
            ax.plot(r[3], mean(r[k]), "P", color=col, ms=10, mec=SURFACE, mew=1.5, zorder=5)
            left = k == 6  # at AUC@30 its point sits under the RoMa setting labels: label on its left
            ax.annotate("Glob3R + " + name(r[0]), (r[3], mean(r[k])), textcoords="offset points",
                        xytext=(-8, -3) if left else (8, 4), ha="right" if left else "left", fontsize=8, color=INK)
    handles = [plt.Line2D([], [], color=c, lw=2, marker="o", mec=SURFACE, label=n) for n, c in MODELS.values()]
    handles += [plt.Line2D([], [], color=AXIS, lw=2, marker="o", mec=SURFACE, label="RoMa v2 + BA (setting)"),
                plt.Line2D([], [], color=AXIS, lw=1.5, ls="--", marker="D", mec=SURFACE, label="GMR (version)"),
                plt.Line2D([], [], color=AXIS, lw=0, marker="o", mfc=SURFACE, mew=2, label="feed-forward alone"),
                plt.Line2D([], [], color=COLMAP_COL, lw=0, marker="s", mec=SURFACE, ms=8, label="COLMAP (no model)")]
    if any(r[1] == "GLUEMAP" for r in rows):
        handles.append(plt.Line2D([], [], color=AXIS, lw=0, marker="^", mec=SURFACE, ms=9, label="GLUEMAP (backbone)"))
    if any(r[1] == "Glob3R" for r in rows):
        handles.append(plt.Line2D([], [], color=AXIS, lw=0, marker="P", mec=SURFACE, ms=10, label="Glob3R (backbone)"))
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, fontsize=9, labelcolor=INK)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    unstack(fig, labels)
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
