"""Eyeball the scorer: each row is one camera, evenings sorted from lowest to highest score."""
import sys

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

F = pd.read_csv("data/frame_scores.csv")
W, H, N = 230, 153, 8
cams = sys.argv[2:]
m = Image.new("RGB", (W * N, H * len(cams)))
d = ImageDraw.Draw(m)
for r, c in enumerate(cams):
    g = F[F.cam == c]
    g = g.loc[g.groupby("date").score.idxmax()].sort_values("score").reset_index(drop=True)
    for i, k in enumerate(np.linspace(0, len(g) - 1, N).round().astype(int)):
        x = g.loc[k]
        im = Image.open(f"data/raw/hpwren/{c}/{x.date.replace('-', '')}_{x.offset_min:+03d}.jpg").resize((W, H))
        m.paste(im, (i * W, r * H))
        d.text((i * W + 70, r * H + H - 14), f"{x.score:.1f}  {x.date[5:]} {x.offset_min:+d}m", fill="white")
m.save(sys.argv[1], quality=88)
