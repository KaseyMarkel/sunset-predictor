"""Cloud forecasts and aerosols along the sunset ray path, from Open-Meteo (CC BY 4.0)."""
from __future__ import annotations

import datetime as dt
import time

import pandas as pd
import requests

FORECAST = "https://historical-forecast-api.open-meteo.com/v1/forecast"
AIR = "https://air-quality-api.open-meteo.com/v1/air-quality"
CLOUD_VARS = ("cloud_cover_low", "cloud_cover_mid", "cloud_cover_high")
LOCAL_VARS = ("relative_humidity_2m", "visibility", "precipitation", "wind_speed_10m")
AIR_VARS = ("aerosol_optical_depth", "pm2_5", "dust")


def fetch(url: str, points: list[tuple[float, float]], start: dt.date, end: dt.date,
          hourly: tuple[str, ...], **extra) -> list[pd.DataFrame]:
    """One hourly, UTC-indexed frame per point."""
    params = {"latitude": ",".join(f"{p[0]:.4f}" for p in points),
              "longitude": ",".join(f"{p[1]:.4f}" for p in points),
              "start_date": start.isoformat(), "end_date": end.isoformat(),
              "hourly": ",".join(hourly), "timezone": "GMT", **extra}
    for attempt in range(6):
        r = requests.get(url, params=params, timeout=90)
        if r.status_code == 200:
            break
        if r.status_code != 429 and r.status_code < 500:
            raise RuntimeError(f"{r.status_code}: {r.text[:300]}")
        time.sleep(20)
    else:
        raise RuntimeError(f"gave up on {url}: {r.status_code} {r.text[:200]}")
    body = r.json()
    out = []
    for loc in body if isinstance(body, list) else [body]:
        df = pd.DataFrame(loc["hourly"])
        df.index = pd.to_datetime(df.pop("time"), utc=True)
        out.append(df.astype(float))
    return out


def at(df: pd.DataFrame, when: dt.datetime) -> pd.Series:
    """Linear interpolation in time; NaN if outside the frame."""
    t = pd.Timestamp(when)
    lo, hi = t.floor("h"), t.ceil("h")
    if lo not in df.index or hi not in df.index:
        return pd.Series(float("nan"), index=df.columns)
    w = (t - lo) / pd.Timedelta(hours=1)
    return df.loc[lo] * (1 - w) + df.loc[hi] * w
