"""README figures, from committed CSV/JSON (webcam strips also need data/raw)."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

INK, MUTED, BLUE, GREY = "#1f1f1e", "#6b6a66", "#2a78d6", "#b9b8b2"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GREY,
                     "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "savefig.dpi": 160})
R = json.load(open("data/results.json"))["human"]
P = pd.read_csv("data/cv_predictions.csv")

names = [("old bot formula", "Old bot's formula"), ("point", "Weather overhead only"), ("satellite", "Satellite, along the sun's path"),
         ("forecast", "Forecast, along the sun's path"), ("all", "Everything (used by the bot)")]
fig, ax = plt.subplots(figsize=(7.6, 2.9))
for i, (k, lab) in enumerate(names):
    r, c = R[k], BLUE if k == "all" else GREY
    ax.barh(i, r["r"], .55, color=c)
    ax.plot([r["r_lo"], r["r_hi"]], [i, i], color=INK, lw=1.2)
    ax.text(r["r_hi"] + .015, i, f"{r['r']:.2f}", va="center")
ax.set_yticks(range(len(names)), [n[1] for n in names], color=INK)
ax.set_xlim(0, .85)
ax.set_xlabel("Correlation with human ratings (line: 95% interval)")
fig.tight_layout()
fig.savefig("figures/skill.png")

h = P.dropna(subset=["human"])
fig, ax = plt.subplots(figsize=(5, 4.2))
j = np.random.default_rng(0).uniform(-.12, .12, len(h))
ax.scatter(h.pred_all, h.human + j, s=34, color=BLUE, alpha=.65, edgecolor="white", lw=.8)
ax.plot([1, 10], [1, 10], color=GREY, lw=1, zorder=0)
ax.text(8.2, 8.6, "perfect", color=MUTED, rotation=40)
ax.set(xlim=(1, 10), ylim=(.6, 10.4), xlabel="Forecast (from weeks the model never saw)", ylabel="Human rating")
fig.tight_layout()
fig.savefig("figures/forecast_vs_human.png")

c = pd.read_csv("data/labeller_cv.csv")
fig, ax = plt.subplots(figsize=(5, 4.2))
ax.scatter(c.cv_score, c.rating + np.random.default_rng(1).uniform(-.12, .12, len(c)), s=34, color=BLUE, alpha=.65, edgecolor="white", lw=.8)
ax.plot([1, 10], [1, 10], color=GREY, lw=1, zorder=0)
ax.set(xlim=(1, 10), ylim=(.6, 10.4), xlabel="Automatic image score (held-out dates)", ylabel="Human rating")
fig.tight_layout()
fig.savefig("figures/labeller.png")

# What the forecast's best and worst evenings actually looked like: chosen by forecast alone, one per date
S = P.sort_values("pred_all", ascending=False)
best, worst = S.drop_duplicates("date").head(5), S[::-1].drop_duplicates("date").head(5)
fig, ax = plt.subplots(2, 5, figsize=(12, 3.7))
for row, (g, lab) in enumerate(((best, "Highest forecasts"), (worst, "Lowest forecasts"))):
    for a, x in zip(ax[row], g.itertuples()):
        a.imshow(Image.open(f"data/raw/hpwren/{x.cam}/{x.date.replace('-', '')}_+05.jpg"))
        a.set_title(f"forecast {x.pred_all:.1f}  |  {x.date}", fontsize=9)
        a.axis("off")
    ax[row][0].text(-.04, .5, lab, transform=ax[row][0].transAxes, rotation=90, va="center", ha="right", fontsize=10)
fig.tight_layout()
fig.savefig("figures/best_worst.png")
