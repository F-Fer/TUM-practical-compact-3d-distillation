"""Per-scene mean depth confidence of the start prediction (dev scenes), for the routing study (scripts/route_sim.py).

Usage: python3 scripts/route_conf_stats.py <evaluation dir> <out.json> <model> [model ...]   (CPU only, reads mini_npz/results.npz of the pose runs)
"""

import json
import os
import sys

import numpy as np

DEV = {"hiroom": 10, "7scenes": 2, "scannetpp": 3, "dtu64": 4, "eth3d": 3}
ev, out_path, models = sys.argv[1], sys.argv[2], sys.argv[3:]
out = {}
for m in models:
    for ds, n in DEV.items():
        root = os.path.join(ev, m, "model_results", ds)
        for s in sorted(os.path.dirname(p) for p, _, _ in os.walk(root) if os.path.basename(p) == "unposed")[:n]:
            c = np.load(os.path.join(s, "unposed", "exports", "mini_npz", "results.npz"))["conf"].astype(np.float64)
            out[f"{m}|{ds}|{os.path.relpath(s, root)}"] = {"mean": float(c.mean()), "median": float(np.median(c))}
json.dump(out, open(out_path, "w"))
print(len(out))
