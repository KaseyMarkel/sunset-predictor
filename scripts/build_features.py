"""Raw predictors for every camera-day: python scripts/build_features.py {hrrr|air|goes}"""
import datetime as dt
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from zoneinfo import ZoneInfo

import pandas as pd

from sunset import features, weather
from sunset.geometry import ray_points
from sunset.harvest import sunset_utc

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
            row = {"cam": cam["cam"], "date": d, **features.forecast_row(pts, fr, ss)}
            rows.append(row)
    return rows


def air(cam):
    f = weather.fetch(weather.AIR, [(cam["lat"], cam["lon"])], days[0], days[-1] + dt.timedelta(days=1), weather.AIR_VARS)[0]
    return [{"cam": cam["cam"], "date": d, **weather.at(f, sunset_utc(cam["lat"], cam["lon"], d))} for d in days]


def sat(d):
    # one scan per day, taken before the earliest camera's cut-off
    ss = {c["cam"]: sunset_utc(c["lat"], c["lon"], d) for c in cams}
    cut = min(ss.values()) - features.SAT_LEAD
    grids = features.satellite_grids(cut)
    rows = []
    for c in cams:
        pts = ray_points(c["lat"], c["lon"], ss[c["cam"]])
        rows.append({"cam": c["cam"], "date": d, **features.satellite_row(pts, grids)})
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
