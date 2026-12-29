"""Honest skill test: hold out whole weeks (all cameras), compare against baselines."""
import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from sunset.model import FEATURES, add_physics, make_model, old_bot

L = pd.read_csv("data/labels.csv")
q = L.groupby("cam").peak.agg(["std", "size"])
bad = set(q[(q["std"] < .35) | (q["size"] < 20)].index)  # blown-out or mostly missing
L = L[~L.cam.isin(bad)]
D = L
for k in ("hrrr", "air", "goes"):
    D = D.merge(pd.read_csv(f"data/features_{k}.csv"), on=["cam", "date"])
D = add_physics(D).dropna(subset=["cloud_cover_low_0", "sat_cloud_0"]).reset_index(drop=True)
day = pd.to_datetime(D.date)
week = ((day - day.min()).dt.days // 7).values
P = {"old bot formula": old_bot(D).values}
cam_mean = np.zeros(len(D))
for w in np.unique(week):
    te = week == w
    # a 2-day buffer stops one storm straddling the train/test boundary
    gap = np.array([min(abs((d - e).days) for e in day[te].unique()) for d in day])
    tr = gap > 2
    mu = D[tr].groupby("cam").peak.mean()
    base_tr, base_te = D.cam[tr].map(mu), D.cam[te].map(mu).fillna(mu.mean())
    cam_mean[te] = base_te
    for name, f in FEATURES.items():
        m = make_model().fit(D.loc[tr, f].fillna(-1), D.peak[tr] - base_tr)
        P.setdefault(name, np.zeros(len(D)))[te] = m.predict(D.loc[te, f].fillna(-1)) + base_te
P["camera average"] = cam_mean

y = D.peak.values
ya = y - D.groupby("cam").peak.transform("mean").values
great = ya >= np.quantile(ya, .8)
dates, inv = np.unique(D.date, return_inverse=True)
idx = [np.flatnonzero(inv == i) for i in range(len(dates))]
rng = np.random.default_rng(0)
boots = [np.concatenate([idx[i] for i in rng.integers(0, len(dates), len(dates))]) for _ in range(300)]
print(f"{len(D)} evenings, {D.cam.nunique()} cameras, {len(dates)} dates; dropped cameras: {sorted(bad)}")
out = {}
for name in ("camera average", "old bot formula", "point", "forecast", "satellite", "all"):
    p = P[name]
    pa = p - (cam_mean if name != "old bot formula" else 0)
    if name == "camera average":
        r = {"mae": abs(p - y).mean()}
    else:
        def rr(i):
            return np.corrcoef(pa[i], ya[i])[0, 1]
        ci = np.percentile([rr(b) for b in boots], [2.5, 97.5])
        r = {"mae": abs(p - y).mean(), "r": rr(slice(None)), "r_lo": ci[0], "r_hi": ci[1],
             "rho": spearmanr(pa, ya)[0], "auc_top20": roc_auc_score(great, pa)}
    out[name] = {k: round(float(v), 3) for k, v in r.items()}
    print(f"{name:16s}", out[name])
json.dump(out, open("data/results.json", "w"), indent=1)
D.assign(week=week, **{f"pred_{k}": v for k, v in P.items()})[
    ["cam", "date", "week", "peak", "peak_offset"] + [f"pred_{k}" for k in P]].round(3).to_csv("data/cv_predictions.csv", index=False)
