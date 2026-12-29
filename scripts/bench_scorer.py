"""Can an automatic image score reproduce human ratings? Grouped CV by sunset date."""
import numpy as np
import open_clip
import pandas as pd
import torch
from PIL import Image
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

torch.set_num_threads(5)
R = pd.read_csv("data/lhs_ratings.csv")
ims = [Image.open("data/raw/lhs/" + f).convert("RGB") for f in R.file]


def colour(im):
    a = np.asarray(im.resize((160, 107)).convert("HSV"), float) / 255
    a = a[: int(107 * .6)]
    h, s, v = a[..., 0], a[..., 1], a[..., 2]
    warm = ((h < .12) | (h > .88)) * s * v
    return [warm.mean(), np.percentile(warm, 95), s.mean(), s.std(), v.mean(), v.std(), (warm > .25).mean()]


X = {"colour": np.array([colour(i) for i in ims])}
for name, tag in (("ViT-B-32", "laion2b_s34b_b79k"),):
    m, _, pre = open_clip.create_model_and_transforms(name, pretrained=tag)
    m.eval()
    with torch.no_grad():
        E = torch.cat([m.encode_image(torch.stack([pre(i) for i in ims[k:k + 64]])) for k in range(0, len(ims), 64)])
    X[name] = torch.nn.functional.normalize(E, dim=1).numpy()
X["both"] = np.hstack([X["colour"], X["ViT-B-32"] * 10])
y = R.rating.values
for n, x in X.items():
    p = cross_val_predict(make_pipeline(StandardScaler(), RidgeCV(np.logspace(0, 5, 11))), x, y, groups=R.date, cv=GroupKFold(10))
    day = pd.DataFrame({"d": R.date, "y": y, "p": p}).groupby("d").max()
    print(f"{n:10s} frame r={np.corrcoef(p, y)[0,1]:.2f} rho={spearmanr(p, y)[0]:.2f} MAE={abs(p-y).mean():.2f} | per-day max r={np.corrcoef(day.p, day.y)[0,1]:.2f}")
a = R[R.rating_pass == "A"].merge(R[R.rating_pass == "B"], on=["date", "nominal_offset_min"])
print("human pass A vs B: r=%.2f MAE=%.2f n=%d" % (np.corrcoef(a.rating_x, a.rating_y)[0, 1], abs(a.rating_x - a.rating_y).mean(), len(a)))
