"""Summarise sparse-BA (sba_fast.py / run_tto_ba.py) and PBA runs: AUC@3 per dataset, mean over the sets, median time per
stage. Columns: the 5 benchmark sets, or the 3 dev sets if any run has them (scripts/dev_datasets.py); then the mean
AUC@3, its start, the means of AUC@1 (0.1-degree bins, runs from 2026-12-05 on) and AUC@30, scenes, mean TTO s, median
stage times and the peak GPU memory (GiB).

    .venv/bin/python scripts/sba_sum.py <run dir> [<run dir> ...]
"""
import glob
import json
import os
import sys

import numpy as np

SETS = ["hiroom", "7scenes", "scannetpp", "dtu64", "eth3d"]
DEV_SETS = ["dev_dtu", "dev_eth3d", "dev_12scenes"]  # the development set of scripts/dev_datasets.py (2026-12-05)


def load(run):
    out = {}
    for ds in SETS + DEV_SETS:
        for name in (f"{ds}_ba.json", f"{ds}_pba.json"):
            p = os.path.join(run, "metric_results", name)
            if os.path.exists(p):
                d = json.load(open(p))
                d.pop("mean", None)
                out[ds] = d
                break
    return out


def main():
    runs = [r for a in sys.argv[1:] for r in sorted(glob.glob(a))]
    loaded = [(r, load(r)) for r in runs]
    sets = DEV_SETS if any(d in DEV_SETS for _, m in loaded for d in m) else SETS  # columns: dev set or benchmark
    print(f"{'run':44s} " + " ".join(f"{d.replace('dev_', '')[:6]:>6s}" for d in sets) + "   mean  init  @1    @30   n   opt_s  feat  match track   ba  mem")
    for r, m in loaded:
        m = {d: v for d, v in m.items() if d in sets}
        if not m:
            continue
        per = {d: 100 * np.mean([v["auc03"] for v in m[d].values()]) for d in m}
        init = {d: 100 * np.mean([v.get("auc03_init", np.nan) for v in m[d].values()]) for d in m}
        allv = [v for d in m for v in m[d].values()]
        med = lambda k: np.median([v.get(k, np.nan) for v in allv])  # noqa: E731
        mean = np.mean(list(per.values())) if len(per) == len(sets) else np.nan
        im = np.mean(list(init.values())) if len(init) == len(sets) else np.nan
        setmean = lambda k: np.mean([100 * np.mean([v.get(k, np.nan) for v in m[d].values()]) for d in m]) if len(m) == len(sets) else np.nan  # noqa: E731
        print(f"{os.path.basename(r.rstrip('/'))[:44]:44s} " + " ".join(f"{per.get(d, np.nan):6.1f}" for d in sets) +
              f" {mean:6.1f} {im:5.1f} {setmean('auc01'):5.1f} {setmean('auc30'):5.1f} {len(allv):3d} {np.mean([v.get('opt_s', np.nan) for v in allv]):6.2f} {med('feat_s'):5.2f} {med('match_s'):5.2f} {med('track_s'):5.2f} {med('ba_s'):5.2f} {np.max([v.get('peak_mem_gib', np.nan) for v in allv]):4.1f}")


if __name__ == "__main__":
    main()
