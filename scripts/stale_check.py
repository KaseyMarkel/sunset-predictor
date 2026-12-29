"""Pessimistic bound: train as usual, but forecast each held-out week from day-old HRRR clouds."""
import datetime as dt
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from sunset import weather
from sunset.geometry import ray_points
from sunset.harvest import sunset_utc
from sunset.model import FEATURES, add_physics, make_model

URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
OUT = Path("data/features_hrrr_dayold.csv")
VARS = tuple(f"{v}_previous_day1" for v in weather.CLOUD_VARS)
D = pd.read_csv("data/cv_predictions.csv")
cams = {c["cam"]: c for c in json.load(open("data/cameras.json"))}
days = sorted(dt.date.fromisoformat(x) for x in D.date.unique())


def one(cam):
    c, rows = cams[cam], []
    for i in range(0, len(days), 15):
        b = days[i:i + 15]
        pts = ray_points(c["lat"], c["lon"], sunset_utc(c["lat"], c["lon"], b[len(b) // 2]))
        fr = weather.fetch(URL, [p[1:] for p in pts], b[0], b[-1] + dt.timedelta(days=1), VARS, models="gfs_hrrr")
        for d in b:
            ss, row = sunset_utc(c["lat"], c["lon"], d), {"cam": cam, "date": d.isoformat()}
            for (km, *_), f in zip(pts, fr):
                v = weather.at(f, ss)
                row |= {f"{k}_{km}": v[f"{k}_previous_day1"] for k in weather.CLOUD_VARS}
            rows.append(row)
    return rows


if not OUT.exists():
    with ThreadPoolExecutor(4) as ex:
        pd.DataFrame(sum(ex.map(one, sorted(D.cam.unique())), [])).to_csv(OUT, index=False)
S = pd.read_csv(OUT)
fresh = D[["cam", "date", "week", "score", "human"]]
for k in ("hrrr", "air", "goes"):
    fresh = fresh.merge(pd.read_csv(f"data/features_{k}.csv"), on=["cam", "date"])
cl = [c for c in S if c.startswith("cloud_")]
stale = fresh.drop(columns=cl).merge(S, on=["cam", "date"], how="left")
have = stale[cl].notna().all(axis=1).values
fresh, stale = add_physics(fresh), add_physics(stale)
dn = (pd.to_datetime(fresh.date) - pd.Timestamp(days[0])).dt.days.values
P = {k: np.full(len(fresh), np.nan) for k in ("fresh", "day-old forecast only", "day-old + satellite")}
for w in fresh.week.unique():
    te = fresh.week.values == w
    tr = (dn < dn[te].min() - 2) | (dn > dn[te].max() + 2)
    for f, names in (("all", ("fresh", "day-old + satellite")), ("forecast", (None, "day-old forecast only"))):
        m = make_model().fit(fresh.loc[tr, FEATURES[f]].fillna(-1), fresh.score[tr])
        for nm, X in zip(names, (fresh, stale)):
            if nm:
                P[nm][te] = m.predict(X.loc[te, FEATURES[f]].fillna(-1))
out = {"share_available": round(float(have.mean()), 3)}
h = have & fresh.human.notna().values
for k, p in P.items():
    out[k] = {"r_score": round(np.corrcoef(p[have], fresh.score[have])[0, 1], 3), "r_human": round(np.corrcoef(p[h], fresh.human[h])[0, 1], 3), "n_human": int(h.sum())}
print(json.dumps(out, indent=1))
json.dump(out, open("data/stale_check.json", "w"), indent=1)
