"""Honest skill test: hold out whole weeks (all cameras), compare against baselines.

Judged twice: against webcam scores for every evening, and directly against human ratings.
"""
import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from sunset.model import FEATURES, add_physics, make_model, old_bot

D = pd.read_csv("data/evening_scores.csv")
for k in ("hrrr", "air", "goes"):
    D = D.merge(pd.read_csv(f"data/features_{k}.csv"), on=["cam", "date"])
D = D[D.cam != "ihvy-w-mobo-c"]  # sky always blown out
D = add_physics(D).dropna(subset=["cloud_cover_low_0", "sat_cloud_0"]).reset_index(drop=True)
H = pd.read_csv("data/hpwren_ratings.csv").dropna(subset=["rating"]).groupby(["cam", "date"]).rating.mean()
D["human"] = H.reindex(pd.MultiIndex.from_frame(D[["cam", "date"]])).values

day = pd.to_datetime(D.date)
dn = (day - day.min()).dt.days.values
week = dn // 7
P = {"always average": np.zeros(len(D)), "old bot formula": old_bot(D).values}
for w in np.unique(week):
    te = week == w
    lo, hi = dn[te].min(), dn[te].max()
    tr = (dn < lo - 2) | (dn > hi + 2)  # 2-day buffer: one storm must not straddle the boundary
    P["always average"][te] = D.score[tr].mean()
    for name, f in FEATURES.items():
        P.setdefault(name, np.zeros(len(D)))[te] = make_model().fit(D.loc[tr, f].fillna(-1), D.score[tr]).predict(D.loc[te, f].fillna(-1))

dates, inv = np.unique(D.date, return_inverse=True)
idx = [np.flatnonzero(inv == i) for i in range(len(dates))]
rng = np.random.default_rng(0)
boots = [np.concatenate([idx[i] for i in rng.integers(0, len(dates), len(dates))]) for _ in range(400)]


def judge(p, y, name):
    ok = np.isfinite(y)
    out = {"n": int(ok.sum()), "mae": abs(p - y)[ok].mean()}
    if name != "always average":
        def r(i):
            i = i[ok[i]]
            return np.corrcoef(p[i], y[i])[0, 1]
        lo, hi = np.percentile([r(b) for b in boots], [2.5, 97.5])
        out |= {"r": r(np.arange(len(y))), "r_lo": lo, "r_hi": hi, "rho": spearmanr(p[ok], y[ok])[0],
                "auc_good": roc_auc_score(y[ok] >= 5, p[ok]), "auc_bad": roc_auc_score(y[ok] < 2.5, -p[ok])}
    return {k: round(float(v), 3) for k, v in out.items()}


res = {}
print(f"{len(D)} evenings, {D.cam.nunique()} cameras, {len(dates)} dates, {len(np.unique(week))} held-out weeks")
for target in ("score", "human"):
    print(f"--- judged against {'webcam scores' if target == 'score' else 'human ratings'}")
    res[target] = {}
    for name, p in P.items():
        res[target][name] = judge(p, D[target].values, name)
        print(f"{name:16s}", res[target][name])
b = {k: np.array([np.corrcoef(P[k][i], D.score.values[i])[0, 1] for i in boots]) for k in ("point", "forecast", "satellite", "all")}
for k in ("forecast", "satellite", "all"):
    d = b[k] - b["point"]
    res[f"{k}_minus_point"] = [round(float(x), 3) for x in (d.mean(), *np.percentile(d, [2.5, 97.5]))]
    print(f"{k} minus point, r gain with 95% interval:", res[f"{k}_minus_point"])
json.dump(res, open("data/results.json", "w"), indent=1)
D.assign(week=week, **{f"pred_{k}": v for k, v in P.items()})[
    ["cam", "date", "week", "score", "human"] + [f"pred_{k}" for k in P]].round(3).to_csv("data/cv_predictions.csv", index=False)
