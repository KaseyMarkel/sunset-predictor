"""Harvest sunset frames from HPWREN's west-facing cameras.

Data courtesy of HPWREN, University of California San Diego
(https://www.hpwren.ucsd.edu/). Archived data (>24 h old) is CC BY-NC 4.0.
Real-time automated retrieval needs a licence, so this module refuses to fetch
anything younger than MIN_AGE. Frames expire about 90 days after capture.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import io
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zoneinfo import ZoneInfo

import requests
from astral import Observer
from astral.sun import sun
from PIL import Image

LIST = "https://cdn.hpwren.ucsd.edu/hpwren-cameras/{cam}/{y}/{d}/{d}_{cam}_Q{q}.txt"
IMG = "https://cdn.hpwren.ucsd.edu/MTA/{cam}/large/{d}/Q{q}/{t}.jpg"
PACIFIC = ZoneInfo("America/Los_Angeles")
OFFSETS_MIN = (-10, 0, 5, 10, 15, 20, 25)
MIN_AGE = dt.timedelta(hours=24)
TOLERANCE_S = 90
WIDTH = 768


def sunset_utc(lat: float, lon: float, day: dt.date) -> dt.datetime:
    """Sunset for the *local Pacific* calendar day, in UTC."""
    return sun(Observer(lat, lon), date=day, tzinfo=PACIFIC)["sunset"].astimezone(dt.timezone.utc)


def quarter(t: dt.datetime) -> tuple[str, int]:
    """HPWREN files frames in eight 3-hour local-time folders, Q1..Q8."""
    local = t.astimezone(PACIFIC)
    return local.strftime("%Y%m%d"), local.hour // 3 + 1


def nearest(times: list[int], target: float, tol: float = TOLERANCE_S) -> int | None:
    best = min(times, key=lambda t: abs(t - target), default=None)
    return best if best is not None and abs(best - target) <= tol else None


class Client:
    """Small polite client: global rate cap, backoff on 429/5xx, no retry on 403/404."""

    def __init__(self, rate: float):
        self.gap, self.next, self.lock = 1 / rate, 0.0, threading.Lock()
        self.local = threading.local()

    def get(self, url: str) -> bytes | None:
        if not hasattr(self.local, "s"):
            self.local.s = requests.Session()
            self.local.s.headers["User-Agent"] = "sunset-research"
        for attempt in range(4):
            with self.lock:
                wait = max(0.0, self.next - time.monotonic())
                self.next = max(self.next, time.monotonic()) + self.gap
            time.sleep(wait)
            try:
                r = self.local.s.get(url, timeout=30)
            except requests.RequestException:
                time.sleep(2**attempt)
                continue
            if r.status_code == 200:
                return r.content
            if r.status_code in (403, 404):
                return None
            time.sleep(5 * 2**attempt)
        return None


def harvest_day(client: Client, cam: dict, day: dt.date, out: Path) -> list[dict]:
    ss = sunset_utc(cam["lat"], cam["lon"], day)
    if dt.datetime.now(dt.timezone.utc) - ss - dt.timedelta(minutes=30) < MIN_AGE:
        return []
    folder = out / cam["cam"]
    folder.mkdir(parents=True, exist_ok=True)
    marker = folder / f"{day:%Y%m%d}.json"
    if marker.exists():
        return json.loads(marker.read_text())
    lists: dict[tuple[str, int], list[int]] = {}
    rows = []
    for off in OFFSETS_MIN:
        target = ss + dt.timedelta(minutes=off)
        key = quarter(target)
        if key not in lists:
            txt = client.get(LIST.format(cam=cam["cam"], y=key[0][:4], d=key[0], q=key[1]))
            lists[key] = [int(x[:10]) for x in (txt or b"").decode().split() if x[:10].isdigit()]
        t = nearest(lists[key], target.timestamp())
        if t is None:
            continue
        raw = client.get(IMG.format(cam=cam["cam"], d=key[0], q=key[1], t=t))
        if not raw:
            continue
        try:
            im = Image.open(io.BytesIO(raw)).convert("RGB")
        except OSError:
            continue
        im = im.resize((WIDTH, round(im.height * WIDTH / im.width)), Image.LANCZOS)
        name = f"{day:%Y%m%d}_{off:+03d}.jpg"
        im.save(folder / name, quality=90)
        rows.append({"cam": cam["cam"], "date": day.isoformat(), "offset_min": off, "epoch": t,
                     "sunset_epoch": int(ss.timestamp()), "file": f"{cam['cam']}/{name}"})
    if rows:  # an outage leaves no marker, so the next run tries again
        marker.write_text(json.dumps(rows))
    return rows


def merge(index: Path, rows: list[dict]) -> list[dict]:
    """Add rows to those already indexed, so frames older than this run's window stay listed."""
    old = list(csv.DictReader(index.open())) if index.exists() else []
    by_file = {r["file"]: r for r in old + rows}
    return sorted(by_file.values(), key=lambda r: (r["date"], r["cam"], int(r["offset_min"])))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cams", type=Path, default=Path("data/cameras.json"))
    p.add_argument("--out", type=Path, default=Path("data/raw/hpwren"))
    p.add_argument("--days", type=int, default=91)
    p.add_argument("--rate", type=float, default=12, help="max requests per second")
    p.add_argument("--workers", type=int, default=12)
    a = p.parse_args()
    cams = json.loads(a.cams.read_text())
    today = dt.datetime.now(PACIFIC).date()
    days = [today - dt.timedelta(days=k) for k in range(a.days, 0, -1)]  # oldest expire first
    client, rows, t0 = Client(a.rate), [], time.time()
    jobs = [(c, d) for d in days for c in cams]
    with ThreadPoolExecutor(a.workers) as ex:
        for i, r in enumerate(ex.map(lambda j: harvest_day(client, *j, a.out), jobs), 1):
            rows += r
            if i % 100 == 0:
                print(f"{i}/{len(jobs)} camera-days, {len(rows)} frames, {time.time() - t0:.0f}s", flush=True)
    rows = merge(a.out / "frames.csv", rows)
    a.out.mkdir(parents=True, exist_ok=True)
    with open(a.out / "frames.csv", "w", newline="") as f:
        w = csv.DictWriter(f, ["cam", "date", "offset_min", "epoch", "sunset_epoch", "file"])
        w.writeheader()
        w.writerows(rows)
    newest = max((r["date"] for r in rows), default="none")
    print(f"DONE {len(rows)} frames, newest {newest}", flush=True)
    if newest < (today - dt.timedelta(days=7)).isoformat() or newest == "none":
        raise SystemExit("No frames from the past week: the cameras or the archive layout may have changed")


if __name__ == "__main__":
    main()
