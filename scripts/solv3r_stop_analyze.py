"""Early stopping of Solv3R from the log of solv3r_stop_log.py: signal rules and a learned head, thresholds fitted on the 59 non-dev scenes, reported on the 22 dev scenes.

Usage: .venv/bin/python scripts/solv3r_stop_analyze.py [results/solv3r/study/stop_log.jsonl]  -> prints the table, writes results/solv3r/study/stop_rules.json
Rules (stop after the first call k >= KMIN whose signal is below tau; at most 100 calls): `state` = relative state change of the call, `camrot` = largest change (degrees) of a camera rotation
relative to view 0 between the decodes after calls k - 1 and k, `head` = ridge regression on the pooled state features (PCA) and the signals at k that predicts the remaining rotation error
err_k - err_100 (degrees), checked at the logged calls KS only. tau is the loosest one whose mean AUC@3 on the non-dev scenes stays within 1 point of the AUC@3 of 100 calls (tolerance TOL).
Cost = mean number of calls; the camera rule adds one camera decode (0.010 s, a call takes 0.073 s) per call, counted as 0.14 calls.
"""

import json
import os
import sys

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "results", "solv3r", "study", "stop_log.jsonl")
R = [json.loads(l) for l in open(path)]
KMIN, TOL, N = 4, 0.01, 100
KS = [2, 3, 4, 6, 8, 10, 12, 16, 20, 24, 32, 48, 64, 100]
CAM_COST = 0.14
arr = lambda r, k: np.array([np.nan if v is None else v for v in r[k]], float)
dev, tr = [r for r in R if r["dev"]], [r for r in R if not r["dev"]]
assert len(dev) == 22 and len(tr) == 59, (len(dev), len(tr))


def evaluate(rows, stops):
    """stops: stop call (1-based) per scene -> mean AUC@3, AUC@30, mean calls."""
    a3 = [100 * r["auc03"][s - 1] for r, s in zip(rows, stops)]
    a30 = [100 * r["auc30"][s - 1] for r, s in zip(rows, stops)]
    return float(np.mean(a3)), float(np.mean(a30)), float(np.mean(stops))


def first_below(sig, tau):
    idx = np.where(sig[KMIN - 1:] < tau)[0]
    return int(idx[0]) + KMIN if len(idx) else N


def rule_stops(rows, key, tau):
    return [first_below(arr(r, key), tau) for r in rows]


fixed = {c: evaluate(dev, [c] * len(dev)) for c in (4, 8, 16, 24, 32, 48, 64, 100)}
target = evaluate(tr, [N] * len(tr))[0]
out = {"fixed_dev": fixed, "rules": {}}
print(f"dev, fixed calls (AUC@3 / AUC@30 / calls): " + "  ".join(f"C={c}: {v[0]:.1f}/{v[1]:.1f}" for c, v in fixed.items()))
oracle = []
for r in dev:  # per scene the smallest call within 3 points of the scene's best
    a = 100 * np.array(r["auc03"])
    oracle.append(int(np.argmax(a[3:] >= a[3:].max() - 3)) + 4)
print("ideal per-scene stop on dev (within 3 points of the scene's best, not realisable): AUC@3 %.1f / AUC@30 %.1f at %.1f calls" % evaluate(dev, oracle))
out["oracle_dev"] = evaluate(dev, oracle)

for key, name, taus in (("res", "state", np.geomspace(1e-4, 0.2, 60)), ("cam_rot_max", "camrot", np.geomspace(0.01, 5, 60))):
    curve_tr = [(t, *evaluate(tr, rule_stops(tr, key, t))) for t in taus]
    ok = [c for c in curve_tr if c[1] >= target - 100 * TOL]  # AUC@3 within TOL (fraction -> points) of 100 calls
    tau = max(c[0] for c in ok) if ok else taus[0]
    extra = CAM_COST if key == "cam_rot_max" else 0.0
    a3, a30, calls = evaluate(dev, rule_stops(dev, key, tau))
    out["rules"][name] = {"tau": tau, "dev": [a3, a30, calls * (1 + extra)], "curve_dev": [(t, *evaluate(dev, rule_stops(dev, key, t))) for t in taus]}
    print(f"{name:7s} tau {tau:.4g} (tuned on 59 non-dev, 100 calls = {target:.1f} AUC@3 there): dev AUC@3 {a3:.1f} AUC@30 {a30:.1f}, calls {calls:.1f} (cost {calls * (1 + extra):.1f})")

# ---------------------------------------------------------------- learned head
def feats(r, k):
    f = r["feats"][str(k)]
    return np.array(f[0] + f[1] + [np.log(r["res"][k - 1] + 1e-9), np.log((r["cam_rot_max"][k - 1] or 1e-3) + 1e-9), np.log((r["cam_f"][k - 1] or 1e-6) + 1e-9), np.log(k)], float)


def dataset(rows):
    X, y, g, kk = [], [], [], []
    for i, r in enumerate(rows):
        for k in KS:
            X.append(feats(r, k)); y.append(r["err"][k - 1] - r["err"][N - 1]); g.append(i); kk.append(k)
    return np.array(X), np.array(y), np.array(g), np.array(kk)


def fit(X, y, ncomp=24, alpha=10.0):
    d = 1536
    pca = PCA(ncomp).fit(X[:, :d]) if ncomp else None
    mu = X[:, d:].mean(0), X[:, d:].std(0) + 1e-9
    f = lambda Z: np.hstack(([pca.transform(Z[:, :d])] if ncomp else []) + [(Z[:, d:] - mu[0]) / mu[1]])
    zs = f(X); s = zs.std(0) + 1e-9
    m = Ridge(alpha=alpha).fit(zs / s, y)
    return lambda Z: m.predict(f(Z) / s)


def head_stops(rows, predict, delta):
    X, _, g, kk = dataset(rows)
    p = predict(X)
    stops = []
    for i in range(len(rows)):
        sel = [(k, v) for k, v, gi in zip(kk, p, g) if gi == i and k >= KMIN]
        stops.append(next((k for k, v in sel if v < delta), N))
    return stops


VARIANTS = [("head", "deg", 24), ("head_log", "log", 24), ("head_sig", "log", 0)]
tf = {"deg": lambda y: y, "log": lambda y: np.log1p(np.maximum(y, 0) / 0.1)}
Xtr, ytr0, gtr, _ = dataset(tr)
Xd, yd0, _, _ = dataset(dev)
for vname, kind, ncomp in VARIANTS:
    ytr, yd = tf[kind](ytr0), tf[kind](yd0)
    oof = np.zeros(len(ytr))
    for a, b in GroupKFold(5).split(Xtr, ytr, gtr):  # out-of-fold predictions on the non-dev scenes to tune delta
        oof[b] = fit(Xtr[a], ytr[a], ncomp)(Xtr[b])
    deltas = np.linspace(0.02, 3.0, 60) if kind == "deg" else np.linspace(0.02, 3.5, 60)

    def stops_from(pred, g, n, delta):
        kk = np.tile(KS, n); out_ = []
        for i in range(n):
            sel = [(k, v) for k, v, gi in zip(kk, pred, g) if gi == i and k >= KMIN]
            out_.append(next((k for k, v in sel if v < delta), N))
        return out_

    curve_tr = [(d, *evaluate(tr, stops_from(oof, gtr, len(tr), d))) for d in deltas]
    ok = [c for c in curve_tr if c[1] >= target - 100 * TOL]
    delta = max(c[0] for c in ok) if ok else deltas[0]
    predict = fit(Xtr, ytr, ncomp)
    pd_, gd = predict(Xd), np.repeat(np.arange(len(dev)), len(KS))
    a3, a30, calls = evaluate(dev, stops_from(pd_, gd, len(dev), delta))
    out["rules"][vname] = {"delta": delta, "dev": [a3, a30, calls], "curve_dev": [(d, *evaluate(dev, stops_from(pd_, gd, len(dev), d))) for d in deltas]}
    r2 = 1 - ((pd_ - yd) ** 2).sum() / ((yd - yd.mean()) ** 2).sum()
    print(f"{vname:8s} delta {delta:.2f} (tuned on out-of-fold non-dev): dev AUC@3 {a3:.1f} AUC@30 {a30:.1f}, calls {calls:.1f}; R2 on dev {r2:.2f}")
json.dump(out, open(os.path.join(ROOT, "results", "solv3r", "study", "stop_rules.json"), "w"), indent=1)
