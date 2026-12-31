"""Compare evening-level photo raters by date-grouped CV on human ratings, then label every evening."""
import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import GroupKFold

from sunset.rater import PICK, blend, evenings, model, ratings

# The bot's model uses the autumn only: adding the 2026 La Jolla evenings did not help (scripts/new_season_test.py)
keep, X = evenings("2026-09-29")
R = ratings("hpwren_ratings.csv")
R = R[R.index.isin(keep)]
at = keep.get_indexer(R.index)
y = R.values
groups = R.index.get_level_values(1)


def cv(x, kind):
    p = np.zeros(len(y))
    for tr, te in GroupKFold(10).split(x, y, groups):
        p[te] = model(kind).fit(x[tr], y[tr]).predict(x[te])
    return p


def report(name, p):
    out = dict(r=np.corrcoef(p, y)[0, 1], rho=spearmanr(p, y)[0], mae=abs(p - y).mean())
    print(f"{name:36s}" + "  ".join(f"{k}={v:.2f}" for k, v in out.items()))
    return out


P = {}
for name, x in X.items():
    kinds = ("ridge", "trees") if "colour" in name else ("ridge",)
    for k in kinds:
        P[name, k] = cv(x[at], k)
        report(f"{name} [{k}]", P[name, k])
both = np.mean([P[p] for p in PICK], axis=0)
res = report("blend: CLIP rel + colour rel", both)
res |= {"n": len(y), "dates": len(set(groups))}
json.dump({k: round(float(v), 3) for k, v in res.items()}, open("data/labeller_cv.json", "w"))
full = blend(X, at, y)
L = pd.DataFrame({"cam": keep.get_level_values(0), "date": keep.get_level_values(1), "score": full.round(3)})
L.to_csv("data/evening_scores.csv", index=False)
pd.DataFrame({"cam": R.index.get_level_values(0), "date": groups, "rating": y, "cv_score": both.round(3)}).to_csv("data/labeller_cv.csv", index=False)
print(len(L), "evenings labelled; score quantiles", np.quantile(full, [.05, .25, .5, .75, .95]).round(2))
