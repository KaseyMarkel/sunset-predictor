import datetime as dt
import subprocess

import imageio_ffmpeg
import numpy as np
from PIL import Image

from sunset import archive as a


def test_grabs_exactly_the_wanted_frames(tmp_path):
    for i in range(12):  # each frame's brightness is its number
        Image.fromarray(np.full((64, 64, 3), 20 * i, np.uint8)).save(tmp_path / f"s{i:02d}.png")
    v = tmp_path / "v.mp4"
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-framerate", "4", "-i", str(tmp_path / "s%02d.png"), str(v)], check=True)
    assert a.count(v) == 12
    got = [np.asarray(Image.open(f)).mean() / 20 for f in a.grab(v, [2, 5, 11], tmp_path)]
    assert np.allclose(got, [2, 5, 11], atol=.3)


def test_unrestored_day_is_left_for_later(tmp_path):
    class Locked:
        def get(self, url):
            return None
    assert a.archive_day(Locked(), {"cam": "x", "lat": 33.0, "lon": -117.0}, dt.date(2026, 6, 1), tmp_path) == []
    assert not list(tmp_path.rglob("*.json"))
