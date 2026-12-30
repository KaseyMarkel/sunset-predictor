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


def test_outage_is_retried_next_run(tmp_path):
    class Down:
        def get(self, url):
            return None
    day = dt.datetime.now(h.PACIFIC).date() - dt.timedelta(days=5)
    assert h.harvest_day(Down(), {"cam": "x", "lat": 33.0, "lon": -117.0}, day, tmp_path) == []
    assert not list(tmp_path.glob("x/*.json"))


def test_merge_keeps_old_frames_without_duplicates(tmp_path):
    f = tmp_path / "frames.csv"
    f.write_text("cam,date,offset_min,epoch,sunset_epoch,file\nx,2026-10-01,5,1,1,a\nx,2026-12-01,5,2,2,b\n")
    new = [{"cam": "x", "date": d, "offset_min": 5, "epoch": 2, "sunset_epoch": 2, "file": n}
           for d, n in (("2026-12-01", "b"), ("2026-12-08", "c"))]
    assert [r["file"] for r in h.merge(f, new)] == ["a", "b", "c"]
