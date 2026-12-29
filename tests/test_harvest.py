import datetime as dt

import pytest

from sunset import harvest as h


def test_sunset_is_on_the_requested_local_day():
    # Berkeley, June: sunset is after 00:00 UTC, the classic off-by-one-day trap
    s = h.sunset_utc(37.87, -122.27, dt.date(2026, 6, 21))
    local = s.astimezone(h.PACIFIC)
    assert local.date() == dt.date(2026, 6, 21)
    assert (local.hour, local.minute) == (20, 34) or abs(local.minute - 34) <= 2


@pytest.mark.parametrize("hour,q", [(0, 1), (14, 5), (15, 6), (17, 6), (18, 7), (23, 8)])
def test_quarter(hour, q):
    assert h.quarter(dt.datetime(2026, 12, 1, hour, 30, tzinfo=h.PACIFIC)) == ("20261201", q)


def test_nearest_respects_tolerance():
    assert h.nearest([100, 160, 220], 170) == 160
    assert h.nearest([100], 500) is None
    assert h.nearest([], 5) is None


def test_refuses_recent_frames(tmp_path):
    class Boom:
        def get(self, url):
            raise AssertionError("must not touch the network for <24h data")
    today = dt.datetime.now(h.PACIFIC).date()
    assert h.harvest_day(Boom(), {"cam": "x", "lat": 33.0, "lon": -117.0}, today, tmp_path) == []
