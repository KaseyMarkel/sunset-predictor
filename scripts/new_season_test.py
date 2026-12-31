"""Did a year of La Jolla evenings help? Every score is for a held-out week, judged only by human ratings.

For each held-out week the photo rater is refitted without that week's ratings, so nothing about it leaks into the labels.
"""
import json

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from sunset.model import FEATURES, add_physics, make_model
from sunset.rater import blend, evenings, ratings

NEW = "2026-09-29"  # first date of the original autumn data
keep, X = evenings()
D = pd.DataFrame({"cam": keep.get_level_values(0), "date": keep.get_level_values(1), "pos": range(len(keep))})
for k in ("hrrr", "air", "goes"):
    D = D.merge(pd.read_csv(f"data/features_{k}.csv"), on=["cam", "date"])
D = add_physics(D[D.cam != "ihvy-w-mobo-c"]).dropna(subset=["cloud_cover_low_0", "sat_cloud_0"]).reset_index(drop=True)
R = ratings()
R = R[R.index.isin(keep)]
at, y, rd = keep.get_indexer(R.index), R.values, pd.to_datetime(R.index.get_level_values(1))
D["human"] = R.reindex(pd.MultiIndex.from_frame(D[["cam", "date"]])).values
D["new"] = D.date < NEW
day = pd.to_datetime(D.date)
week = ((day - pd.Timestamp("2026-01-01")).dt.days // 7).values
F = FEATURES["all"]
A = D[F].fillna(-1).values
per_date = D.groupby("date").cam.transform("size").values


def one(w):
    te = np.flatnonzero((week == w) & D.human.notna().values)
    lo, hi = day[te].min() - pd.Timedelta(days=2), day[te].max() + pd.Timedelta(days=2)
    far = ((day < lo) | (day > hi)).values
    known = (rd < lo) | (rd > hi)
    known_old = known & (rd >= NEW)
    out = {"i": te}
    lab_old = blend(X, at[known_old], y[known_old])[D.pos.values]
    lab = blend(X, at[known], y[known])[D.pos.values]
    out["photo rater, autumn ratings"], out["photo rater, all ratings"] = lab_old[te], lab[te]
    o = far & ~D.new.values
    out["autumn only (live bot)"] = make_model().fit(A[o], lab_old[o]).predict(A[te])
    out["all evenings, equal"] = make_model().fit(A[far], lab[far]).predict(A[te])
    out["all evenings, dates equal"] = make_model().fit(A[far], lab[far], sample_weight=1 / per_date[far]).predict(A[te])
    # Use the person's own rating as the label where there is one, and count it as ten evenings
    own = far & D.human.notna().values
    gold, wt = np.where(own, D.human.values, lab), np.where(own, 10., 1.)
    out["all evenings, own ratings x10"] = make_model().fit(A[far], gold[far], sample_weight=wt[far]).predict(A[te])
    return out


P = Parallel(2)(delayed(one)(w) for w in np.unique(week[D.human.notna()]))
S = D[["cam", "date", "human", "new"]].copy()
for n in P[0]:
    if n != "i":
        S[n] = np.nan
        for p in P:
            S.loc[p["i"], n] = p[n]
S = S.dropna(subset=["human"]).reset_index(drop=True)
S.round(3).to_csv("data/new_season_predictions.csv", index=False)
rng = np.random.default_rng(0)
res = {}
for name, G in (("new months", S[S.new]), ("autumn", S[~S.new])):
    G = G.reset_index(drop=True)
    ix = list(G.groupby("date").indices.values())
    B = [np.concatenate([ix[i] for i in rng.integers(0, len(ix), len(ix))]) for _ in range(2000)]
    h, base = G.human.values, G["autumn only (live bot)"].values
    print(f"--- {name}: {len(G)} rated evenings, always guessing the average is off by {abs(h - h.mean()).mean():.2f}")
    for n in S.columns[4:]:
        p = G[n].values
        r = lambda q, b: np.corrcoef(q[b], h[b])[0, 1]  # noqa: E731
        bs = [r(p, b) for b in B]
        gain = np.percentile([r(p, b) - r(base, b) for b in B], [2.5, 97.5])
        gm = np.percentile([(abs(base - h) - abs(p - h))[b].mean() for b in B], [2.5, 97.5])
        o = dict(r=r(p, slice(None)), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5), mae=abs(p - h).mean(), bias=(p - h).mean(),
                 r_gain_lo=gain[0], r_gain_hi=gain[1], mae_cut_lo=gm[0], mae_cut_hi=gm[1])
        res[f"{name} | {n}"] = {k: round(float(v), 3) for k, v in o.items()}
        print(f"{n:30s}", res[f"{name} | {n}"])
json.dump(res, open("data/new_season_test.json", "w"), indent=1)
