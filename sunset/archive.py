"""Sunset frames from HPWREN's archived 3-hour videos, for days whose still images have expired.

Videos older than about 90 days sit in cold storage and answer 403 until HPWREN restores them on request.
Days that aren't ready are skipped without a marker, so running this again picks them up.
Output is laid out exactly like sunset.harvest's.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import imageio_ffmpeg
from PIL import Image

from .harvest import LIST, OFFSETS_MIN, PACIFIC, WIDTH, Client, merge, nearest, quarter, sunset_utc

VIDEO = "https://cdn.hpwren.ucsd.edu/hpwren-cameras/{cam}/{y}/{d}/Q{q}.mp4"


def grab(video: Path, wanted: list[int], out: Path) -> list[Path]:
    """Save the wanted frame numbers (ascending, from 0) and return their paths in order."""
    pick = "+".join(f"eq(n\\,{i})" for i in wanted)
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-i", str(video), "-vf", f"select={pick}",
                    "-fps_mode", "passthrough", str(out / "f%03d.png")], check=True)
    return sorted(out.glob("f*.png"))


def count(video: Path) -> int:
    return imageio_ffmpeg.count_frames_and_secs(str(video))[0]


def archive_day(client: Client, cam: dict, day: dt.date, out: Path) -> list[dict]:
    folder = out / cam["cam"]
    marker = folder / f"{day:%Y%m%d}.json"
    if marker.exists():
        return json.loads(marker.read_text())
    ss = sunset_utc(cam["lat"], cam["lon"], day)
    want: dict[tuple[str, int], list[int]] = {}
    for off in OFFSETS_MIN:
        want.setdefault(quarter(ss + dt.timedelta(minutes=off)), []).append(off)
    rows = []
    for (d, q), offs in want.items():
        with tempfile.TemporaryDirectory() as tmp:
            raw = client.get(VIDEO.format(cam=cam["cam"], y=d[:4], d=d, q=q))
            if not raw:
                return []  # not restored yet: leave the whole evening for a later run
            video = Path(tmp) / "v.mp4"
            video.write_bytes(raw)
            txt = client.get(LIST.format(cam=cam["cam"], y=d[:4], d=d, q=q)) or b""
            times = [int(x[:10]) for x in txt.decode().split() if x[:10].isdigit()]
            if count(video) != len(times):  # can't tell which frame is which minute
                print(f"{cam['cam']} {d} Q{q}: {count(video)} frames but {len(times)} times, skipped", flush=True)
                continue
            hits = {o: nearest(times, (ss + dt.timedelta(minutes=o)).timestamp()) for o in offs}
            hits = {o: t for o, t in hits.items() if t is not None}
            index = sorted({times.index(t) for t in hits.values()})
            if not index:
                continue
            files = dict(zip(index, grab(video, index, Path(tmp))))
            folder.mkdir(parents=True, exist_ok=True)
            for o, t in hits.items():
                im = Image.open(files[times.index(t)]).convert("RGB")
                name = f"{day:%Y%m%d}_{o:+03d}.jpg"
                im.resize((WIDTH, round(im.height * WIDTH / im.width)), Image.LANCZOS).save(folder / name, quality=90)
                rows.append({"cam": cam["cam"], "date": day.isoformat(), "offset_min": o, "epoch": t,
                             "sunset_epoch": int(ss.timestamp()), "file": f"{cam['cam']}/{name}"})
    if rows:
        folder.mkdir(parents=True, exist_ok=True)
        marker.write_text(json.dumps(rows))
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cam", required=True)
    p.add_argument("--start", type=dt.date.fromisoformat, required=True)
    p.add_argument("--end", type=dt.date.fromisoformat, required=True)
    p.add_argument("--cams", type=Path, default=Path("data/cameras.json"))
    p.add_argument("--out", type=Path, default=Path("data/raw/hpwren"))
    a = p.parse_args()
    if a.end >= dt.datetime.now(PACIFIC).date() - dt.timedelta(days=1):
        raise SystemExit("Only archived days: --end must be at least two days ago")
    cam = next(c for c in json.loads(a.cams.read_text()) if c["cam"] == a.cam)
    days = [a.start + dt.timedelta(days=k) for k in range((a.end - a.start).days + 1)]
    client = Client(4)
    with ThreadPoolExecutor(2) as ex:
        got = list(ex.map(lambda d: archive_day(client, cam, d, a.out), days))
    rows = merge(a.out / "frames.csv", [r for g in got for r in g])
    a.out.mkdir(parents=True, exist_ok=True)
    with open(a.out / "frames.csv", "w", newline="") as f:
        w = csv.DictWriter(f, ["cam", "date", "offset_min", "epoch", "sunset_epoch", "file"])
        w.writeheader()
        w.writerows(rows)
    print(f"DONE {sum(map(bool, got))} of {len(days)} evenings available, {len(rows)} frames indexed", flush=True)


if __name__ == "__main__":
    main()
