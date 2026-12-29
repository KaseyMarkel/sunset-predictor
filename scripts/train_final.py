"""Fit on every labelled evening and save the model the bot uses."""
import pickle

import pandas as pd

from sunset.model import FEATURES, add_physics, make_model

D = pd.read_csv("data/evening_scores.csv")
for k in ("hrrr", "air", "goes"):
    D = D.merge(pd.read_csv(f"data/features_{k}.csv"), on=["cam", "date"])
D = add_physics(D[D.cam != "ihvy-w-mobo-c"]).dropna(subset=["cloud_cover_low_0", "sat_cloud_0"])
oof = pd.read_csv("data/cv_predictions.csv")["pred_all"].values
M = {k: make_model().fit(D[FEATURES[k]].fillna(-1), D.score) for k in ("all", "forecast")}
pickle.dump(M | {"use": "all", "oof": oof}, open("data/model.pkl", "wb"))
print("saved; trained on", len(D), "evenings")
