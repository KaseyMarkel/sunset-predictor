"""Features and forecast model."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor

from .geometry import DISTANCES_KM

NEAR = (0, 25, 50)
FAR = (150, 200, 300, 400)


def add_physics(df: pd.DataFrame) -> pd.DataFrame:
    """Canvas (elevated cloud overhead to catch light) x gate (clear path for the light)."""
    X = df.copy()

    def m(prefix, kms):
        return X[[f"{prefix}_{k}" for k in kms]].mean(axis=1)

    if "cloud_cover_high_0" in X:
        up = (m("cloud_cover_high", NEAR) / 100).clip(0, 1)
        mid = (m("cloud_cover_mid", NEAR) / 100).clip(0, 1)
        low = (m("cloud_cover_low", NEAR) / 100).clip(0, 1)
        block = np.maximum(m("cloud_cover_low", FAR), m("cloud_cover_mid", FAR)) / 100
        X["fx_canvas"] = np.maximum(up, .8 * mid) * (1 - low)
        X["fx_gate"] = 1 - block
        X["fx_glow"] = X.fx_canvas * X.fx_gate
        X["fx_low"] = low
        X["fx_broken"] = 4 * up * (1 - up)
    if "sat_cloud_0" in X:
        cloud = m("sat_cloud", NEAR)
        ice = m("sat_ice", NEAR)
        X["st_canvas"] = np.maximum(ice, cloud * (m("sat_top", NEAR) > 4))
        X["st_gate"] = 1 - m("sat_cloud", FAR)
        X["st_glow"] = X.st_canvas * X.st_gate
        X["st_broken"] = 4 * cloud * (1 - cloud)
        X["st_low"] = cloud * (m("sat_top", NEAR) < 3)
    return X


FEATURES = {
    "point": ["cloud_cover_low_0", "cloud_cover_mid_0", "cloud_cover_high_0", "relative_humidity_2m",
              "visibility", "precipitation", "wind_speed_10m", "pm2_5"],
    "forecast": [f"{v}_{k}" for v in ("cloud_cover_low", "cloud_cover_mid", "cloud_cover_high") for k in DISTANCES_KM]
    + ["relative_humidity_2m", "visibility", "precipitation", "wind_speed_10m", "pm2_5", "aerosol_optical_depth",
       "dust", "fx_canvas", "fx_gate", "fx_glow", "fx_low", "fx_broken"],
    "satellite": [f"{v}_{k}" for v in ("sat_top", "sat_cloud", "sat_ice", "sat_cod") for k in DISTANCES_KM]
    + ["st_canvas", "st_gate", "st_glow", "st_broken", "st_low"],
}
FEATURES["all"] = FEATURES["forecast"] + FEATURES["satellite"]


def make_model(seed: int = 0) -> ExtraTreesRegressor:
    # Few independent evenings, many correlated cameras: big leaves, random splits.
    return ExtraTreesRegressor(400, min_samples_leaf=15, max_features=.33, n_jobs=6, random_state=seed)


def old_bot(df: pd.DataFrame) -> pd.Series:
    """The previous bot's hand-tuned formula, kept as the baseline to beat."""
    cloud = 100 * (1 - (1 - df.cloud_cover_low_0 / 100) * (1 - df.cloud_cover_mid_0 / 100) * (1 - df.cloud_cover_high_0 / 100))
    pm = df.pm2_5
    dust = np.where((pm >= 10) & (pm <= 35), 1.25, np.where(pm < 10, -.75, -1.25))
    s = 5 + (100 - (cloud - 40).abs()) / 100 * 3 - 1.5 + (100 - df.relative_humidity_2m) / 100 * 1.5 - .75 \
        + np.minimum(df.visibility / 10000, 1) * 2 - 1 + dust
    return s.clip(1, 10)
