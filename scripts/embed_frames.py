"""CLIP embedding + simple colour statistics for every harvested frame (resumable)."""
import json
from pathlib import Path

import numpy as np
import open_clip
import pandas as pd
import torch
from PIL import Image

OUT = Path("data/raw/frames.npz")
torch.set_num_threads(7)
model, _, pre = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
model.eval()


def colour(im):
    a = np.asarray(im.resize((96, 60)).convert("HSV"), np.float32) / 255
    h, s, v = a[..., 0], a[..., 1], a[..., 2]
    warm = ((h < .13) | (h > .86)) * s * v
    top, mid = slice(0, 25), slice(25, 50)
    f = []
    for z in (top, mid):
        w = warm[z]
        f += [w.mean(), np.percentile(w, 90), (w > .2).mean(), s[z].mean(), v[z].mean(), v[z].std(),
              np.abs(np.diff(v[z], axis=1)).mean(), np.abs(np.diff(v[z], axis=0)).mean()]
    return np.array(f + [s.mean()], np.float32)  # last one flags black-and-white frames


class Frames(torch.utils.data.Dataset):
    def __init__(self, files):
        self.files = files

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        im = Image.open("data/raw/hpwren/" + self.files[i]).convert("RGB")
        w, h = im.size
        im = im.crop((int(.12 * w), int(.05 * h), int(.88 * w), int(.68 * h)))  # drop captions, corners, ground
        return pre(im), colour(im)


if __name__ == "__main__":
    F = pd.concat([pd.DataFrame(json.loads(p.read_text())) for p in sorted(Path("data/raw/hpwren").glob("*/*.json"))])
    rated = set(map(tuple, pd.read_csv("data/hpwren_ratings.csv")[["cam", "date"]].values))
    F["rated"] = [(c, d) in rated for c, d in zip(F.cam, F.date)]
    F = F.sort_values("rated", ascending=False, kind="stable")
    old = dict(np.load(OUT)) if OUT.exists() else {"names": np.array([], str), "E": np.zeros((0, 512), np.float32), "C": np.zeros((0, 17), np.float32)}
    files = [f for f in F.file if f not in set(old["names"])]

    def save(n):
        np.savez(OUT.with_suffix(".tmp.npz"), names=np.concatenate([old["names"], files[:n]]),
                 E=np.vstack([old["E"], *E]), C=np.vstack([old["C"], *C]))
        OUT.with_suffix(".tmp.npz").rename(OUT)

    E, C, n = [], [], 0
    with torch.inference_mode():
        for k, (x, c) in enumerate(torch.utils.data.DataLoader(Frames(files), 64, num_workers=5)):
            E.append(torch.nn.functional.normalize(model.encode_image(x), dim=1).numpy())
            C.append(c.numpy())
            n += len(x)
            if k in (17,) or k % 60 == 59:
                save(n)
                print(n, "/", len(files), flush=True)
    save(n)
    print("DONE", n, flush=True)
