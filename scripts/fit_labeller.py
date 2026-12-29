"""Choose an evening-level scorer by date-grouped CV on human ratings, then label every evening."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

F = pd.concat([pd.DataFrame(json.loads(p.read_text())) for p in sorted(Path("data/raw/hpwren").glob("*/*.json"))])
Z = np.load("data/raw/frames.npz")
pos = {n: i for i, n in enumerate(Z["names"])}
F = F[F.file.isin(pos)].reset_index(drop=True)
ix = F.file.map(pos).values
E, C = Z["E"][ix], Z["C"][ix]
bw = C[:, -1] < .03
print("black-and-white frames:", bw.sum(), "of", len(F))
F["bw"] = bw
E, C, F = E[~bw], C[~bw], F[~bw].reset_index(drop=True)

ev = F.groupby(["cam", "date"], sort=True)
n = ev.size()
keep = n[n >= 4].index
key = pd.MultiIndex.from_frame(F[["cam", "date"]])


def evening(M, how):
    g = pd.DataFrame(M).groupby([F.cam.values, F.date.values])
    return getattr(g, how)().loc[keep].values


def rel(M):
    """Departure from the camera's typical view: cancels lens, exposure and foreground."""
    d = pd.DataFrame(M)
    g = d.groupby(keep.get_level_values(0))
    return (d - g.transform("median")).values


Em, Es = evening(E, "mean"), evening(E, "std")
Cm, Cx = evening(C, "mean"), evening(C, "max")
col = np.hstack([Cm, Cx])
X = {"colour": col, "colour, camera-relative": np.hstack([col, rel(col)]),
     "CLIP": Em, "CLIP, camera-relative": rel(Em),
     "CLIP rel + spread": np.hstack([rel(Em), rel(Es)])}
R = pd.read_csv("data/hpwren_ratings.csv").dropna(subset=["rating"]).groupby(["cam", "date"]).rating.mean()
R = R[R.index.isin(keep)]
at = keep.get_indexer(R.index)
y = R.values
groups = R.index.get_level_values(1)


def model(kind):
    if kind == "ridge":
        return make_pipeline(StandardScaler(), RidgeCV(np.logspace(1, 5, 13)))
    return ExtraTreesRegressor(300, min_samples_leaf=3, max_features=.3, n_jobs=6, random_state=0)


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
if Path("data/labels.csv").exists():
    old = pd.read_csv("data/labels.csv").set_index(["cam", "date"]).peak
    m = R.index.isin(old.index)
    print(f"first scorer (Berkeley-trained): r={np.corrcoef(old.loc[R.index[m]], y[m])[0,1]:.2f} on {m.sum()} rated evenings")
for name, x in X.items():
    kinds = ("ridge", "trees") if "colour" in name else ("ridge",)
    for k in kinds:
        P[name, k] = cv(x[at], k)
        report(f"{name} [{k}]", P[name, k])
pick = [("CLIP rel + spread", "ridge"), ("colour, camera-relative", "trees")]
blend = np.mean([P[p] for p in pick], axis=0)
res = report("blend: CLIP rel + colour rel", blend)
res |= {"n": len(y), "dates": len(set(groups))}
json.dump({k: round(float(v), 3) for k, v in res.items()}, open("data/labeller_cv.json", "w"))
full = np.mean([model(k).fit(X[nm][at], y).predict(X[nm]) for nm, k in pick], axis=0)
L = pd.DataFrame({"cam": keep.get_level_values(0), "date": keep.get_level_values(1), "score": full.round(3)})
L.to_csv("data/evening_scores.csv", index=False)
pd.DataFrame({"cam": R.index.get_level_values(0), "date": groups, "rating": y, "cv_score": blend.round(3)}).to_csv("data/labeller_cv.csv", index=False)
print(len(L), "evenings labelled; score quantiles", np.quantile(full, [.05, .25, .5, .75, .95]).round(2))
