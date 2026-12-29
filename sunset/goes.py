"""GOES-18 cloud products (NOAA Open Data on AWS, public domain) at arbitrary points."""
from __future__ import annotations

import datetime as dt
import io
import re

import h5py
import numpy as np
import requests

BUCKET = "https://noaa-goes18.s3.amazonaws.com/"
PRODUCTS = {"ACHAC": "HT", "ACTPC": "Phase", "CODC": "COD"}


def latest_key(product: str, before: dt.datetime) -> str | None:
    """Newest scan that had *finished processing* by `before` (no peeking ahead)."""
    keys = []
    for back in (0, 1):
        t = before - dt.timedelta(hours=back)
        r = requests.get(BUCKET, params={"list-type": 2, "prefix": f"ABI-L2-{product}/{t:%Y/%j/%H}/"}, timeout=30)
        r.raise_for_status()
        keys += re.findall(r"<Key>([^<]+)</Key>", r.text)
    done = [(m[1], k) for k in keys if (m := re.search(r"_c(\d{13})", k))]
    ok = [k for c, k in sorted(done) if c <= before.strftime("%Y%j%H%M%S")]
    return ok[-1] if ok else None


def load(product: str, key: str) -> dict:
    r = requests.get(BUCKET + key, timeout=60)
    r.raise_for_status()
    with h5py.File(io.BytesIO(r.content)) as f:
        def cf(name):
            v = f[name]
            raw = v[...]
            if v.attrs.get("_Unsigned", b"") in (b"true", "true"):
                raw = raw.astype(raw.dtype.str.replace("i", "u"))
            fill = v.attrs.get("_FillValue")
            x = raw * float(np.ravel(v.attrs.get("scale_factor", 1))[0]) + float(np.ravel(v.attrs.get("add_offset", 0))[0])
            if fill is not None:
                x = np.where(raw == np.ravel(fill).astype(raw.dtype)[0], np.nan, x)
            return x
        p = f["goes_imager_projection"].attrs
        proj = {k: float(np.ravel(p[k])[0]) for k in
                ("perspective_point_height", "semi_major_axis", "semi_minor_axis", "longitude_of_projection_origin")}
        return {"v": cf(PRODUCTS[product]), "x": cf("x"), "y": cf("y"), **proj}


def scan_angles(g: dict, lat, lon):
    """Geodetic lat/lon -> fixed-grid scan angles (GOES-R PUG, section 5.1.2.8.2)."""
    a, b = g["semi_major_axis"], g["semi_minor_axis"]
    H = g["perspective_point_height"] + a
    e2 = 1 - (b / a) ** 2
    la, lo = np.radians(lat), np.radians(np.asarray(lon) - g["longitude_of_projection_origin"])
    lc = np.arctan((b / a) ** 2 * np.tan(la))
    rc = b / np.sqrt(1 - e2 * np.cos(lc) ** 2)
    sx, sy, sz = H - rc * np.cos(lc) * np.cos(lo), -rc * np.cos(lc) * np.sin(lo), rc * np.sin(lc)
    return np.arcsin(-sy / np.sqrt(sx**2 + sy**2 + sz**2)), np.arctan(sz / sx)


def window(g: dict, lat: float, lon: float, half_km: float = 15) -> np.ndarray:
    """All pixels within a box around the point (at least 3x3)."""
    x, y = scan_angles(g, lat, lon)
    if not (g["x"].min() <= x <= g["x"].max() and g["y"].min() <= y <= g["y"].max()):
        return np.array([np.nan])
    i, j = int(np.abs(g["y"] - y).argmin()), int(np.abs(g["x"] - x).argmin())
    k = max(1, round(half_km * 1000 / (abs(g["x"][1] - g["x"][0]) * g["perspective_point_height"])))
    return g["v"][max(0, i - k):i + k + 1, max(0, j - k):j + k + 1]
