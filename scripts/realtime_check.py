"""Replay test: judge the model using only the HRRR run the bot could really have had.

Uses NOAA's archive of the run started 3 h before the sunset hour (published well before the
bot's message an hour ahead). Training inputs stay as they are; only held-out inputs change.
Needs `eccodes`. Clouds, humidity and visibility are replaced; rain, wind and aerosols are not.
"""
import datetime as dt
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import eccodes
import numpy as np
import pandas as pd
import requests
from scipy.spatial import cKDTree

from sunset.geometry import ray_points
from sunset.harvest import sunset_utc
from sunset.model import FEATURES, add_physics, make_model

OUT = Path("data/features_hrrr_realtime.csv")
WANT = {":LCDC:low cloud layer:": "cloud_cover_low", ":MCDC:middle cloud layer:": "cloud_cover_mid",
        ":HCDC:high cloud layer:": "cloud_cover_high", ":RH:2 m above ground:": "relative_humidity_2m",
        ":VIS:surface:": "visibility"}
P = pd.read_csv("data/cv_predictions.csv")
names = set(P.cam)
cams = [c for c in json.load(open("data/cameras.json")) if c["cam"] in names]


def fields(run, fh, tree=[None]):
    u = f"https://noaa-hrrr-bdp-pds.s3.amazonaws.com/hrrr.{run:%Y%m%d}/conus/hrrr.t{run:%H}z.wrfsfcf{fh:02d}.grib2"
    idx = requests.get(u + ".idx", timeout=30)
    idx.raise_for_status()
    ls = idx.text.splitlines()
    out = {}
    for i, l in enumerate(ls):
        for k, v in WANT.items():
            if k in l:
                a, b = int(l.split(":")[1]), int(ls[i + 1].split(":")[1]) - 1
                r = requests.get(u, headers={"Range": f"bytes={a}-{b}"}, timeout=60)
                r.raise_for_status()
                g = eccodes.codes_new_from_message(r.content)
                if tree[0] is None:
                    tree[0] = cKDTree(xyz(eccodes.codes_get_array(g, "latitudes"), eccodes.codes_get_array(g, "longitudes")))
                out[v] = eccodes.codes_get_values(g)
                eccodes.codes_release(g)
    assert len(out) == len(WANT), f"missing fields in {u}"
    return out, tree[0]


def xyz(la, lo):
    la, lo = np.radians(la), np.radians(lo)
    return np.c_[np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)]


def one(d):
    day = dt.date.fromisoformat(d)
    ss = {c["cam"]: sunset_utc(c["lat"], c["lon"], day) for c in cams}
    run = min(ss.values()).replace(minute=0, second=0, microsecond=0) - dt.timedelta(hours=3)
    last = int((max(ss.values()) - run).total_seconds() // 3600) + 1
    try:
        got = {h: fields(run, h) for h in range(3, last + 1)}
    except (requests.RequestException, AssertionError) as e:
        print(d, "skipped:", str(e)[:90], flush=True)
        return []
    rows = []
    for c in cams:
        t = (ss[c["cam"]] - run).total_seconds() / 3600
        h, w = int(t), t - int(t)
        pts = ray_points(c["lat"], c["lon"], ss[c["cam"]])
        ix = got[h][1].query(xyz(np.array([p[1] for p in pts]), np.array([p[2] for p in pts])))[1]
        row = {"cam": c["cam"], "date": d}
        for v in WANT.values():
            x = got[h][0][v][ix] * (1 - w) + got[h + 1][0][v][ix] * w
            row |= {f"{v}_{p[0]}": q for p, q in zip(pts, x)} if v.startswith("cloud") else {v: x[0]}
        rows.append(row)
    return rows


if __name__ == "__main__":
    if not OUT.exists():
        dates = sorted(P.date.unique())
        rows = one(dates[0])
        with ThreadPoolExecutor(6) as ex:
            rows += sum(ex.map(one, dates[1:]), [])
        pd.DataFrame(rows).to_csv(OUT, index=False, float_format="%.4g")
    S = pd.read_csv(OUT)
    A = P[["cam", "date", "week", "score", "human"]]
    for k in ("hrrr", "air", "goes"):
        A = A.merge(pd.read_csv(f"data/features_{k}.csv"), on=["cam", "date"])
    cl = [c for c in S if c not in ("cam", "date")]
    B = A.drop(columns=cl).merge(S, on=["cam", "date"], how="left")
    have = B[cl].notna().all(axis=1).values
    print("sanity, archived vs real-time high cloud overhead: r =", round(np.corrcoef(A.cloud_cover_high_0[have], B.cloud_cover_high_0[have])[0, 1], 2))
    A, B = add_physics(A), add_physics(B)
    dn = (pd.to_datetime(A.date) - pd.to_datetime(A.date).min()).dt.days.values
    p = {"archived inputs": np.zeros(len(A)), "real-time inputs": np.zeros(len(A))}
    f = FEATURES["all"]
    for w in A.week.unique():
        te = A.week.values == w
        tr = (dn < dn[te].min() - 2) | (dn > dn[te].max() + 2)
        m = make_model().fit(A.loc[tr, f].fillna(-1), A.score[tr])
        for k, X in (("archived inputs", A), ("real-time inputs", B)):
            p[k][te] = m.predict(X.loc[te, f].fillna(-1))
    h = have & A.human.notna().values
    g = [np.flatnonzero((A.date.values == d) & h) for d in np.unique(A.date[h])]
    rng = np.random.default_rng(0)
    bs = [np.concatenate([g[i] for i in rng.integers(0, len(g), len(g))]) for _ in range(1000)]
    res = {"evenings": int(have.sum()), "rated": int(h.sum())}
    for k, x in p.items():
        q = [np.corrcoef(x[i], A.human.values[i])[0, 1] for i in bs]
        res[k] = {"r_human": round(np.corrcoef(x[h], A.human[h])[0, 1], 3), "interval": np.percentile(q, [2.5, 97.5]).round(3).tolist(),
                  "r_score": round(np.corrcoef(x[have], A.score[have])[0, 1], 3)}
    print(json.dumps(res, indent=1))
    json.dump(res, open("data/realtime_check.json", "w"), indent=1)
