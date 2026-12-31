"""Photo rater: turns one evening's webcam frames into a 1-10 score, taught by human ratings."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PICK = [("CLIP rel + spread", "ridge"), ("colour, camera-relative", "trees")]  # the blend used for labels


def ratings(pattern="hpwren_ratings*.csv") -> pd.Series:
    """Human ratings by (cam, date); repeats are averaged."""
    R = pd.concat([pd.read_csv(p) for p in sorted(Path("data").glob(pattern))])
    return R.dropna(subset=["rating"]).groupby(["cam", "date"]).rating.mean()


def evenings(since=""):
    """(index of usable evenings from that date on, {name: feature matrix}) from the frame embeddings."""
    F = pd.concat([pd.DataFrame(json.loads(p.read_text())) for p in sorted(Path("data/raw/hpwren").glob("*/*.json"))])
    Z = np.load("data/raw/frames.npz")
    pos = {n: i for i, n in enumerate(Z["names"])}
    F = F[F.file.isin(pos) & (F.date >= since)].reset_index(drop=True)
    ix = F.file.map(pos).values
    E, C = Z["E"][ix], Z["C"][ix]
    bw = C[:, -1] < .03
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
    return keep, X


def model(kind):
    if kind == "ridge":
        return make_pipeline(StandardScaler(), RidgeCV(np.logspace(1, 5, 13)))
    return ExtraTreesRegressor(300, min_samples_leaf=3, max_features=.3, n_jobs=6, random_state=0)


def blend(X, at, y):
    """Scores for every evening from a rater taught only the evenings at positions `at`."""
    return np.mean([model(k).fit(X[n][at], y).predict(X[n]) for n, k in PICK], axis=0)
