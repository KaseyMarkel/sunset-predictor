import pandas as pd

from sunset.geometry import DISTANCES_KM
from sunset.model import add_physics, old_bot


def sky(high=0, low_near=0, low_far=0):
    r = {"relative_humidity_2m": 60, "visibility": 20000, "pm2_5": 8}
    for k in DISTANCES_KM:
        r |= {f"cloud_cover_high_{k}": high, f"cloud_cover_mid_{k}": 0,
              f"cloud_cover_low_{k}": low_far if k >= 150 else low_near}
    return r


def test_glow_needs_canvas_and_open_horizon():
    g = add_physics(pd.DataFrame([sky(high=60), sky(high=60, low_far=100), sky(), sky(high=60, low_near=100)])).fx_glow
    assert g[0] > .5 and g[1] == 0 and g[2] == 0 and g[3] == 0


def test_old_bot_cannot_see_the_horizon():
    p = old_bot(pd.DataFrame([sky(high=60), sky(high=60, low_far=100)]))
    assert p[0] == p[1]
