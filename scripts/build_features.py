"""Raw predictors for every camera-day: python scripts/build_features.py {hrrr|air|goes}"""
import datetime as dt
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from sunset import goes, weather
from sunset.geometry import ray_points
from sunset.harvest import sunset_utc

LEAD = dt.timedelta(minutes=75)  # satellite data must exist this long before sunset
cams = json.load(open("data/cameras.json"))
today = dt.datetime.now(ZoneInfo("America/Los_Angeles")).date()
days = [today - dt.timedelta(days=k) for k in range(91, 1, -1)]


def hrrr(cam):
    # The ray swings with the season, so fetch per half-month block with its mid-block azimuth.
    rows = []
    for i in range(0, len(days), 15):
        block = days[i:i + 15]
        pts = ray_points(cam["lat"], cam["lon"], sunset_utc(cam["lat"], cam["lon"], block[len(block) // 2]))
        fr = weather.fetch(weather.FORECAST, [p[1:] for p in pts], block[0], block[-1] + dt.timedelta(days=1),
                           weather.CLOUD_VARS + weather.LOCAL_VARS, models="gfs_hrrr")
        for d in block:
            ss = sunset_utc(cam["lat"], cam["lon"], d)
            row = {"cam": cam["cam"], "date": d}
            for (km, *_), f in zip(pts, fr):
                v = weather.at(f, ss)
                row |= {f"{k}_{km}": v[k] for k in weather.CLOUD_VARS}
                if km == 0:
                    row |= {k: v[k] for k in weather.LOCAL_VARS}
            rows.append(row)
    return rows


def air(cam):
    f = weather.fetch(weather.AIR, [(cam["lat"], cam["lon"])], days[0], days[-1] + dt.timedelta(days=1), weather.AIR_VARS)[0]
    return [{"cam": cam["cam"], "date": d, **weather.at(f, sunset_utc(cam["lat"], cam["lon"], d))} for d in days]


def sat(d):
    # one scan per day, taken before the earliest camera's cut-off
    ss = {c["cam"]: sunset_utc(c["lat"], c["lon"], d) for c in cams}
    cut = min(ss.values()) - LEAD
    grids = {}
    for p in goes.PRODUCTS:
        k = goes.latest_key(p, cut)
        if k:
            grids[p] = goes.load(p, k)
    rows = []
    for c in cams:
        row = {"cam": c["cam"], "date": d}
        for km, la, lo in ray_points(c["lat"], c["lon"], ss[c["cam"]]):
            if "ACHAC" in grids:
                w = goes.window(grids["ACHAC"], la, lo) / 1000
                row[f"sat_top_{km}"] = np.nanmean(w) if np.isfinite(w).any() else 0.0
            if "ACTPC" in grids:  # 0 clear, 1 water, 2 supercooled, 3 mixed, 4 ice
                w = goes.window(grids["ACTPC"], la, lo)
                w = w[np.isfinite(w)]
                row[f"sat_cloud_{km}"] = np.mean((w >= 1) & (w <= 4)) if w.size else np.nan
                row[f"sat_ice_{km}"] = np.mean(w == 4) if w.size else np.nan
            if "CODC" in grids:
                w = goes.window(grids["CODC"], la, lo)
                row[f"sat_cod_{km}"] = np.nanmean(np.log1p(w)) if np.isfinite(w).any() else 0.0
        rows.append(row)
    return rows


kind = sys.argv[1]
fn, items, workers = {"hrrr": (hrrr, cams, 3), "air": (air, cams, 3), "goes": (sat, days, 6)}[kind]
rows = []
with ThreadPoolExecutor(workers) as ex:
    for i, r in enumerate(ex.map(fn, items), 1):
        rows += r
        if i % 10 == 0:
            print(kind, i, "/", len(items), flush=True)
df = pd.DataFrame(rows)
df.to_csv(f"data/features_{kind}.csv", index=False, float_format="%.4g")
print("DONE", kind, df.shape, "NaN share", round(df.isna().mean().mean(), 3), flush=True)
