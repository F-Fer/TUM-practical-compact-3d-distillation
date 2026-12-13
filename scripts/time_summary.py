"""Forward + TTO time per scene of the models of slurm_time_solv3r_dvlt.sh (same node), mean over the 22 dev scenes.

Usage: .venv/bin/python scripts/time_summary.py [workspace/time5090]
Forward time: mean `forward_s` (and `inference_s`) of the unposed rows of <model>/timings.jsonl; TTO time: opt_s + decode_s of the per-scene pose JSONs of <model>_tto; AUC@3 after the TTO.
"""

import glob
import json
import os
import statistics as st
import sys

root = sys.argv[1] if len(sys.argv) > 1 else "workspace/time5090"
for d in sorted(glob.glob(os.path.join(root, "*_tto"))):
    name = os.path.basename(d)[:-4]
    scenes = {}
    for f in glob.glob(os.path.join(d, "metric_results", "*_pba.json")):
        scenes.update({f"{os.path.basename(f)}:{k}": v for k, v in json.load(open(f)).items() if k != "mean"})
    t = os.path.join(root, name, "timings.jsonl")
    fw = [json.loads(l) for l in open(t)] if os.path.exists(t) else []
    fw = [r for r in fw if not r["posed"]]
    print(f"{name}: {len(scenes)} scenes TTO, {len(fw)} forward timings")
    if fw:
        print(f"  forward_s {st.mean(r['forward_s'] for r in fw):.2f}, inference_s {st.mean(r['inference_s'] for r in fw):.2f}, peak {max(r['peak_mem_gib'] for r in fw):.2f} GiB")
    if scenes:
        print(f"  TTO opt_s {st.mean(v['opt_s'] for v in scenes.values()):.2f} s, decode_s {st.mean(v['decode_s'] for v in scenes.values()):.2f} s, AUC@3 {100 * st.mean(v['auc03'] for v in scenes.values()):.1f} (start {100 * st.mean(v['auc03_init'] for v in scenes.values()):.1f})")
