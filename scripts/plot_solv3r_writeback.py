"""Figures of the write-back / weight-space / acceleration study (same style as plot_solv3r_interleave.py and plot_dvlt_tto.py; 10 HiRoom dev scenes, C = 8 start).

Usage: .venv/bin/python scripts/plot_solv3r_writeback.py
  (reads results/solv3r/{evaluation,tto,study}, writes results/figures/solv3r_where.png, solv3r_writeback.png, solv3r_loop.png)
  solv3r_where      where to optimise: pose AUC@3 and HiRoom recon F1 of the state (Adam, LM), explicit parameters, LoRA on the block and the output-space TTO
  solv3r_writeback  the TTO solution fitted into x0 / z at several call counts, pose AUC@3 against the number of calls after the write-back
  solv3r_loop       TTO in the loop with that write-back (oracle fit): plain calls, plain + TTO, state after the write-back, final TTO; pose (3 configs) and F1 (z, 2 + 4 calls)
F1 is HiRoom only (10 scenes) and only where a prediction was scored; a missing bar is drawn as 'n/a'. All bars use the camera-head decode of the state (tto/solv3r_c8cam is the 8-call state and
its photometric TTO under that protocol), not the rays fit of run_bench.py, so the F1 of the start is 49.5 here, not the 55.9 of results/solv3r/evaluation.
"""

import json
import os
import statistics as st

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results", "solv3r")
STUDY = os.path.join(RES, "study")
OUT = os.path.join(ROOT, "results", "figures")
HIROOM = ("20241230/828738/cam_sampled_08,20241230/828744/cam_sampled_04,20241230/828745/cam_sampled_05,20241230/828749/cam_sampled_12,20241230/828750/cam_sampled_08,"
          "20241230/828757/cam_sampled_06,20241230/828760/cam_sampled_04,20241230/828761/cam_sampled_11,20241230/828763/cam_sampled_12,20241230/828766/cam_sampled_10").split(",")
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
ORANGE, BLUE, PURPLE, GREEN = "#eb6834", "#2a78d6", "#7570b3", "#3a9a5b"
plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE, "text.color": INK, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID, "font.size": 10})


def rows(fname):
    r = [json.loads(l) for l in open(os.path.join(STUDY, fname))]
    assert len(r) == 10, (fname, len(r))  # all 10 HiRoom dev scenes or nothing
    return r


def auc(fname, key):
    r = rows(fname)
    return [100 * x["stages"][key]["auc03"] for x in r]


def f1(path):
    p = os.path.join(RES, path)
    if not os.path.exists(p):
        return None
    m = json.load(open(p))
    v = [100 * m[s]["fscore"] for s in HIROOM if s in m]
    return v if len(v) == 10 else None


def style(ax):
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def bars(ax, items, ylim, ylabel_pos=7):
    for k, (label, vals, color) in enumerate(items):
        if vals is None:
            ax.text(k, 2, "n/a", ha="center", fontsize=8, color=MUTED)
            continue
        ax.bar(k, st.mean(vals), color=color, width=0.62)
        ax.plot([k] * len(vals), vals, "o", color=INK, ms=2.2, alpha=0.35)
        ax.annotate(f"{st.mean(vals):.1f}", (k, st.mean(vals)), xytext=(0, ylabel_pos), textcoords="offset points", ha="center", fontsize=8, color=INK)
    ax.set_xticks(range(len(items)), [i[0] for i in items], fontsize=8)
    ax.set_ylim(*ylim)
    style(ax)


# ---------------------------------------------------------------- where to optimise
why = "why_hiroom.jsonl"
pose = [("start\n(C = 8)", auc(why, "base"), MUTED), ("state\nAdam", auc(why, "latent"), BLUE), ("state\nLM", auc("lm_cam.jsonl", "lm"), BLUE),
        ("explicit\nparams", auc(why, "exp_pose_k_s_g"), PURPLE), ("LoRA\n(block)", auc("lora_F1_W2.jsonl", "adapted") if os.path.exists(os.path.join(STUDY, "lora_F1_W2.jsonl")) else auc("lora_W2_all.jsonl", "adapted"), GREEN),
        ("output-space\nTTO", auc("il_F1_c8cam.jsonl", "plain_tto"), ORANGE)]
rec = [("start\n(C = 8)", f1("tto/solv3r_c8cam/plain/metric_results/hiroom_recon_unposed.json"), MUTED), ("state\nAdam", f1("tto/solv3r_C8/lat_vgg/metric_results/hiroom_recon_unposed.json"), BLUE),
       ("state\nLM", None, BLUE), ("explicit\nparams", None, PURPLE), ("LoRA\n(block)", f1("tto/solv3r_lora_W2/adapted/metric_results/hiroom_recon_unposed.json"), GREEN),
       ("output-space\nTTO", f1("tto/solv3r_c8cam/plain_tto/metric_results/hiroom_recon_unposed.json"), ORANGE)]
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
bars(axes[0], pose, (0, 100))
axes[0].set_title("Pose AUC@3 (%), 10 HiRoom dev scenes", fontsize=10, color=INK)
bars(axes[1], rec, (0, 100))
axes[1].set_title("Recon F1, unposed (%), HiRoom", fontsize=10, color=INK)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "solv3r_where.png"), dpi=150)

# ---------------------------------------------------------------- write-back persistence
def curve(fname, keys):
    return [st.mean(auc(fname, k)) for k in keys]


plain_x, plain_y = [2, 4, 8], curve("x0_A_x0.jsonl", ["plain+2", "plain+4", "plain+8"])
fit_x = [2, 4, 6, 8, 10, 14]
runs = [("x0, all tokens", "x0_A_x0.jsonl", ["fit@2", "fit@4", "fit@6", "fit@6+2", "fit@6+4", "fit@6+8"], ORANGE),
        ("z, all tokens", "x0_B_z.jsonl", ["fit@2", "fit@4", "fit@6", "fit@6+2", "fit@6+4", "fit@6+8"], BLUE),
        ("z, all tokens, 300 steps", "x0_K1_z_s300.jsonl", ["fit@2", "fit@4", "fit@6", "fit@6+2", "fit@6+4", "fit@6+8"], GREEN)]
fig, ax = plt.subplots(figsize=(6.4, 4.6))
ax.axhline(st.mean(auc("x0_A_x0.jsonl", "tto")), color=MUTED, ls="--", lw=1)
ax.text(14.2, st.mean(auc("x0_A_x0.jsonl", "tto")) + 1, "output-space TTO", ha="right", fontsize=8, color=MUTED)
ax.plot([0] + plain_x, [st.mean(auc("x0_A_x0.jsonl", "base"))] + plain_y, "o-", color=MUTED, ms=5, label="plain calls")
for label, f, keys, color in runs:
    ax.plot(fit_x, curve(f, keys), "o-", color=color, ms=5, label=label)
ax.axvspan(6.2, 14.5, color=GRID, alpha=0.35, lw=0)
ax.text(10.4, 5, "calls beyond the fitted horizons", ha="center", fontsize=8, color=MUTED)
ax.set_xlabel("calls after the write-back")
ax.set_ylabel("pose AUC@3 (%)")
ax.set_xlim(-0.3, 14.5)
ax.set_ylim(0, 100)
ax.legend(frameon=False, fontsize=8, loc="lower right", bbox_to_anchor=(1, 0.08))
style(ax)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "solv3r_writeback.png"), dpi=150)

# ---------------------------------------------------------------- TTO in the loop
cfgs = [("z, 8 + 4 calls\n(fit at 2, 4)", "il_J1_z.jsonl"), ("x0, 8 + 4 calls\n(fit at 2, 4)", "il_J2_x0ps5.jsonl"), ("z, 8 + 8 calls\n(fit at 4, 8)", "il_J3_z8.jsonl")]
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [1.6, 1]})
ax = axes[0]
series = (("plain calls", "plain", MUTED, -0.27), ("plain calls + TTO", "plain_tto", BLUE, -0.09), ("state after write-back + calls", "r0_after", PURPLE, 0.09), ("final TTO", "final_tto", ORANGE, 0.27))
for k, (label, f) in enumerate(cfgs):
    for name, key, color, dx in series:
        v = auc(f, key)
        ax.plot([k + dx] * len(v), v, "o", color=color, ms=2.2, alpha=0.3)
        ax.plot([k + dx], [st.mean(v)], "o", color=color, ms=7, mec=SURFACE, mew=1.2, label=name if k == 0 else None)
        ax.annotate(f"{st.mean(v):.1f}", (k + dx, st.mean(v)), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8, color=color)
ax.set_xticks(range(len(cfgs)), [c[0] for c in cfgs], fontsize=8)
ax.set_xlim(-0.6, len(cfgs) - 0.4)
ax.set_ylim(0, 105)
ax.set_title("Pose AUC@3 (%), 10 HiRoom dev scenes", fontsize=10, color=INK)
style(ax)
ax = axes[1]
base_dir = "tto/solv3r_il_J1"
f1s = [("plain calls", f1(f"{base_dir}/plain/metric_results/hiroom_recon_unposed.json"), MUTED), ("plain\n+ TTO", f1(f"{base_dir}/plain_tto/metric_results/hiroom_recon_unposed.json"), BLUE),
       ("after\nwrite-back", f1(f"{base_dir}/r0_after/metric_results/hiroom_recon_unposed.json"), PURPLE), ("final\nTTO", f1(f"{base_dir}/final_tto/metric_results/hiroom_recon_unposed.json"), ORANGE)]
bars(ax, f1s, (0, 100))
ax.set_title("Recon F1 (%), HiRoom, z write-back (8 + 4 calls)", fontsize=10, color=INK)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=9)
fig.tight_layout(rect=(0, 0.1, 1, 1))
fig.savefig(os.path.join(OUT, "solv3r_loop.png"), dpi=150)
print("wrote solv3r_where.png, solv3r_writeback.png, solv3r_loop.png")
