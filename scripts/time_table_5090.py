"""Forward time, TTO time and pose of Solv3R (slurm_time_solv3r_dvlt.sh, workspace/time5090) and DéjàView (the earlier 5090 runs) on the 22 dev scenes.

Usage: python3 scripts/time_table_5090.py <out.json>   (run in the repo root on tum2)
Per model: mean forward_s of the unposed pose-run rows of the dev scenes, mean opt_s and decode_s of the photometric TTO (T = 25), pose AUC@3 / AUC@30 of the start and after the TTO.
"""

import glob
import json
import os
import statistics as st
import sys

SC = set("20241230/828738/cam_sampled_08,20241230/828744/cam_sampled_04,20241230/828745/cam_sampled_05,20241230/828749/cam_sampled_12,20241230/828750/cam_sampled_08,20241230/828757/cam_sampled_06,20241230/828760/cam_sampled_04,20241230/828761/cam_sampled_11,20241230/828763/cam_sampled_12,20241230/828766/cam_sampled_10,chess,fire,09c1414f1b,1ada7a0617,21d970d8de,scan105,scan114,scan118,scan122,courtyard,delivery_area,electro".split(","))


def forward(ev):
    by = {}
    for l in open(os.path.join(ev, "timings.jsonl")):
        r = json.loads(l)
        ds, rest = r["task"].split("/", 1)
        if not r["posed"] and ds != "dtu" and rest.rsplit("/", 1)[0] in SC:
            by[r["task"]] = r
    return by


def tto(d):
    out = {}  # DTU rows dropped below
    for f in glob.glob(os.path.join(d, "metric_results", "*_pba.json")):
        ds = os.path.basename(f).split("_pba")[0]
        out.update({f"{ds}/{k}": v for k, v in json.load(open(f)).items() if k != "mean" and k in SC})
    return out


runs = {f"Solv3R C={c}": (f"workspace/time5090/solv3r_C{c}", f"workspace/time5090/solv3r_C{c}_tto") for c in (2, 3, 4, 8, 16, 32, 64, 100)}
runs.update({f"DéjàView K={k}": (f"workspace/evaluation/dvlt{'' if k == 12 else f'_K{k}'}", f"workspace/tto/dvlt{'' if k == 12 else f'_K{k}'}/pho_it25") for k in (3, 4, 6, 8, 12)})
res = {}
for name, (ev, tt) in runs.items():
    if not os.path.exists(os.path.join(ev, "timings.jsonl")):
        continue
    f, t = forward(ev), tto(tt)
    if len(f) != 22 or len(t) != 22:
        print(name, "incomplete", len(f), len(t))
        continue
    m = lambda key, d=t: st.mean(v[key] for v in d.values())
    res[name] = {"forward_s": st.mean(r["forward_s"] for r in f.values()), "opt_s": m("opt_s"), "decode_s": m("decode_s"), "peak_gib": max(r["peak_mem_gib"] for r in f.values()),
                 "auc03_start": 100 * m("auc03_init"), "auc03": 100 * m("auc03"), "auc30_start": 100 * m("auc30_init"), "auc30": 100 * m("auc30")}
    print(name, {k: round(v, 2) for k, v in res[name].items()})
json.dump(res, open(sys.argv[1], "w"), indent=1)
