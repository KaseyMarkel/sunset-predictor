"""Label every webcam sunset with an image score learned from human ratings.

CLIP ViT-B/32 embedding -> ridge regression fitted on the hand-rated Berkeley frames.
Writes data/scorer.npz (weights), data/frame_scores.csv and data/labels.csv.
"""
import json
from pathlib import Path

import numpy as np
import open_clip
import pandas as pd
import torch
from PIL import Image
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

torch.set_num_threads(6)
model, _, pre = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
model.eval()


def load(path):
    im = Image.open(path).convert("RGB")
    if "hpwren" in str(path):  # drop caption strip, fisheye corners and most of the ground
        w, h = im.size
        im = im.crop((int(.12 * w), int(.05 * h), int(.88 * w), int(.68 * h)))
    return im


def embed(paths, cache):
    cache = Path(cache)
    old = dict(np.load(cache)) if cache.exists() else {}
    todo = [p for p in paths if p not in old]
    with torch.no_grad():
        for k in range(0, len(todo), 64):
            b = todo[k:k + 64]
            e = model.encode_image(torch.stack([pre(load(p)) for p in b]))
            old |= dict(zip(b, torch.nn.functional.normalize(e, dim=1).numpy()))
            if k % 3200 == 0:
                print("embedded", k, "/", len(todo), flush=True)
    np.savez(cache, **old)
    return np.array([old[p] for p in paths])


R = pd.read_csv("data/lhs_ratings.csv")
Xr = embed([f"data/raw/lhs/{f}" for f in R.file], "data/raw/emb_lhs.npz")
reg = make_pipeline(StandardScaler(), RidgeCV(np.logspace(0, 5, 11))).fit(Xr, R.rating)
s, r = reg[0], reg[1]
np.savez("data/scorer.npz", coef=r.coef_ / s.scale_, intercept=r.intercept_ - (r.coef_ / s.scale_) @ s.mean_)

F = pd.concat([pd.DataFrame(json.loads(p.read_text())) for p in sorted(Path("data/raw/hpwren").glob("*/*.json"))])
F = F.drop_duplicates(["cam", "date", "offset_min"]).reset_index(drop=True)
Xh = embed([f"data/raw/hpwren/{f}" for f in F.file], "data/raw/emb_hpwren.npz")
F["score"] = reg.predict(Xh).round(3)
F.drop(columns=["file"]).to_csv("data/frame_scores.csv", index=False)
g = F.groupby(["cam", "date"])
L = g.score.agg(peak="max", mean="mean", n="size").reset_index()
L["peak_offset"] = F.loc[g.score.idxmax()].offset_min.values
L = L[L.n >= 5]
L.round(3).to_csv("data/labels.csv", index=False)
c = L.groupby("cam").peak.agg(["mean", "std", "size"]).round(2)
print(c.sort_values("std").to_string())
print("DONE", len(F), "frames", len(L), "evenings")
