"""Where does tonight's light come from? Points along the sunset ray path."""
from __future__ import annotations

import datetime as dt
import math

from astral import Observer
from astral.sun import azimuth

R_KM = 6371.0
DISTANCES_KM = (0, 25, 50, 100, 150, 200, 300, 400)


def destination(lat: float, lon: float, bearing: float, km: float) -> tuple[float, float]:
    a, b, d = math.radians(lat), math.radians(bearing), km / R_KM
    lat2 = math.asin(math.sin(a) * math.cos(d) + math.cos(a) * math.sin(d) * math.cos(b))
    lon2 = math.radians(lon) + math.atan2(math.sin(b) * math.sin(d) * math.cos(a),
                                          math.cos(d) - math.sin(a) * math.sin(lat2))
    return math.degrees(lat2), (math.degrees(lon2) + 540) % 360 - 180


def grazing_distance_km(cloud_height_km: float) -> float:
    """Distance to the horizon as seen from a cloud: where light reaching it at
    local sunset skims the surface. ~357 km for cirrus at 10 km, ~160 km at 2 km."""
    return math.sqrt(2 * R_KM * cloud_height_km)


def ray_points(lat: float, lon: float, sunset: dt.datetime) -> list[tuple[int, float, float]]:
    az = azimuth(Observer(lat, lon), sunset)
    return [(km, *destination(lat, lon, az, km)) for km in DISTANCES_KM]
