import datetime as dt

import numpy as np
import pandas as pd
import pytest

from sunset import geometry as g
from sunset import goes, weather


def test_grazing_distance():
    assert g.grazing_distance_km(10) == pytest.approx(357, abs=1)


def test_destination_west_from_berkeley():
    lat, lon = g.destination(37.87, -122.27, 270, 100)
    assert lat == pytest.approx(37.86, abs=0.02) and lon == pytest.approx(-123.41, abs=0.02)


def test_december_sunset_ray_heads_southwest():
    pts = g.ray_points(37.87, -122.27, dt.datetime(2026, 12, 22, 0, 54, tzinfo=dt.timezone.utc))
    assert pts[-1][1] < 37.0 and pts[-1][2] < -125


def test_scan_angles_match_noaa_worked_example():
    # GOES-R PUG vol. 3, GOES-16 example: 33.846162 N, 84.690932 W
    p = dict(semi_major_axis=6378137.0, semi_minor_axis=6356752.31414,
             perspective_point_height=35786023.0, longitude_of_projection_origin=-75.0)
    x, y = goes.scan_angles(p, 33.846162, -84.690932)
    assert x == pytest.approx(-0.024052, abs=1e-5) and y == pytest.approx(0.095340, abs=1e-5)


def test_time_interpolation():
    df = pd.DataFrame({"a": [0.0, 10.0]}, index=pd.date_range("2026-01-01", periods=2, freq="h", tz="UTC"))
    assert weather.at(df, dt.datetime(2026, 1, 1, 0, 30, tzinfo=dt.timezone.utc)).a == 5
    assert np.isnan(weather.at(df, dt.datetime(2026, 1, 2, tzinfo=dt.timezone.utc)).a)
