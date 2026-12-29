"""Raw predictors for one place and one evening. Training and live forecasts share this."""
from __future__ import annotations

import datetime as dt

import numpy as np

from . import goes, weather
from .geometry import ray_points

SAT_LEAD = dt.timedelta(minutes=75)


def forecast_row(pts, frames, ss) -> dict:
    row = {}
    for (km, *_), f in zip(pts, frames):
        v = weather.at(f, ss)
        row |= {f"{k}_{km}": v[k] for k in weather.CLOUD_VARS}
        if km == 0:
            row |= {k: v[k] for k in weather.LOCAL_VARS}
    return row


def satellite_grids(cut: dt.datetime) -> dict:
    out = {}
    for p in goes.PRODUCTS:
        k = goes.latest_key(p, cut)
        if k:
            out[p] = goes.load(p, k)
    return out


def satellite_row(pts, grids: dict) -> dict:
    row = {}
    for km, la, lo in pts:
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
    return row


def live(lat: float, lon: float, ss: dt.datetime, now: dt.datetime) -> dict:
    """Everything known at `now` about tonight's sunset."""
    pts = ray_points(lat, lon, ss)
    day0, day1 = (ss - dt.timedelta(hours=2)).date(), (ss + dt.timedelta(hours=2)).date()
    url = "https://api.open-meteo.com/v1/forecast"
    names = weather.CLOUD_VARS + weather.LOCAL_VARS
    try:
        fr = weather.fetch(url, [p[1:] for p in pts], day0, day1, names, models="gfs_hrrr")
        if fr[0].cloud_cover_high.isna().all():
            raise RuntimeError("outside HRRR domain")
    except RuntimeError:
        fr = weather.fetch(url, [p[1:] for p in pts], day0, day1, names, models="gfs_seamless")
    row = forecast_row(pts, fr, ss)
    row |= weather.at(weather.fetch(weather.AIR, [(lat, lon)], day0, day1, weather.AIR_VARS)[0], ss).to_dict()
    try:
        row |= satellite_row(pts, satellite_grids(min(now, ss - dt.timedelta(minutes=45))))
    except Exception as e:  # satellite outage: fall back to forecast-only model
        print(f"satellite unavailable: {type(e).__name__}: {e}")
    return row
