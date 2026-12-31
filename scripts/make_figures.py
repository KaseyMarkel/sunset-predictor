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

# Of the evenings in each fifth of the forecasts, how many did the human rate 5 or better?
h = P.dropna(subset=["human"]).sort_values("pred_all")
fifths = [h.iloc[i * len(h) // 5:(i + 1) * len(h) // 5] for i in range(5)]
fig, ax = plt.subplots(figsize=(7.6, 3))
for i, g in enumerate(fifths):
    good = int((g.human >= 5).sum())
    ax.bar(i, 100 * good / len(g), .62, color=BLUE if i == 4 else GREY)
    ax.text(i, 100 * good / len(g) + 2, f"{good} of {len(g)}", ha="center")
ax.set_xticks(range(5), ["Lowest\nforecasts", "", "Middle", "", "Highest\nforecasts"], color=INK)
ax.set(ylim=(0, 100), ylabel="% rated 5 or better")
fig.tight_layout()
fig.savefig("figures/fifths.png")

# Does it hold up in months it never saw? Correlation with human ratings, resampling whole dates for the interval
N = pd.read_csv("data/new_season_predictions.csv")
mon = N.date.str[5:7].astype(int)
groups = [("Autumn\n(43 cameras)", ~N.new), ("January-April\n(La Jolla)", N.new & (mon < 5)), ("May-September\n(La Jolla)", N.new & (mon >= 5))]
rng = np.random.default_rng(0)
fig, ax = plt.subplots(figsize=(7.6, 3.2))
for i, (lab, q) in enumerate(groups):
    g = N[q].reset_index(drop=True)
    hum, p = g.human.values, g["autumn only (live bot)"].values
    ix = list(g.groupby("date").indices.values())
    bs = [np.concatenate([ix[k] for k in rng.integers(0, len(ix), len(ix))]) for _ in range(2000)]
    lo, hi = np.percentile([np.corrcoef(p[b], hum[b])[0, 1] for b in bs], [2.5, 97.5])
    r = np.corrcoef(p, hum)[0, 1]
    print(lab.replace("\n", " "), len(g), f"r={r:.2f} ({lo:.2f} to {hi:.2f})")
    ax.bar(i, r, .55, color=BLUE if i < 2 else "#eb6834")
    ax.plot([i, i], [lo, hi], color=INK, lw=1.2)
    ax.text(i + .06, hi + .03, f"{r:.2f}", ha="left")
ax.axhline(0, color=INK, lw=.8)
ax.set_xticks(range(3), [g[0] for g in groups], color=INK)
ax.set(ylim=(-.55, 1), ylabel="Match with human ratings")
fig.tight_layout()
fig.savefig("figures/seasons.png")

# Canvas and gate: height above the ground of light that lights a 10 km cloud at sunset, on a round Earth
x = np.linspace(0, 430, 300)
D = (2 * 6371 * 10) ** .5  # distance to where that light grazes the ground, about 357 km
ray = (x - D) ** 2 / (2 * 6371)
fig, axes = plt.subplots(1, 2, figsize=(10, 3.3), sharey=True)
for ax, blocked in zip(axes, (False, True)):
    lit = x >= 335 if blocked else x >= 0
    ax.plot(x[lit], ray[lit], color="#eb6834", lw=2.5)
    if blocked:
        ax.plot(x[~lit], ray[~lit], color=GREY, lw=1.5, ls=":")
        ax.add_patch(plt.matplotlib.patches.FancyBboxPatch((262, .08), 70, 1.5, boxstyle="round,pad=0,rounding_size=.6", color="#8a8983"))
        ax.text(297, 1.9, "low cloud blocks\nthe light", ha="center", va="bottom")
    else:
        ax.text(215, 3.1, "sunlight", color=INK, ha="center")
    ax.add_patch(plt.matplotlib.patches.FancyBboxPatch((-38, 9.7), 85, 1.1, boxstyle="round,pad=0,rounding_size=.5",
                                                       color="#8a8983" if blocked else "#eb6834"))
    ax.text(58, 10.2, "high cloud stays grey" if blocked else "high cloud glows", va="center", ha="right")
    ax.plot(0, .35, "o", color=INK, ms=7)
    ax.text(9, .55, "you", va="bottom")
    ax.axhline(0, color=INK, lw=1.5)
    ax.set(xlim=(440, -45), ylim=(-.05, 12), xlabel="Distance towards the sunset (km)")
    ax.set_title("Gate shut: dull" if blocked else "Gate open: vivid", loc="left", fontsize=11)
axes[0].set_ylabel("Height above ground (km)")
fig.tight_layout()
fig.savefig("figures/canvas_gate.png")

# How the pieces fit together
fig, ax = plt.subplots(figsize=(10, 2.9))
ax.set(xlim=(0, 100), ylim=(0, 30))
ax.axis("off")
def box(x0, y0, text, w=20, blue=False):
    ax.add_patch(plt.matplotlib.patches.FancyBboxPatch((x0, y0), w, 9, boxstyle="round,pad=0,rounding_size=1.2",
                                                       fc="#e3eefb" if blue else "#f3f2ee", ec=BLUE if blue else GREY))
    ax.text(x0 + w / 2, y0 + 4.5, text, ha="center", va="center", fontsize=9.5)
def arrow(x0, y0, x1, y1):
    ax.annotate("", (x1, y1), (x0, y0), arrowprops={"arrowstyle": "->", "color": MUTED, "lw": 1.3})
box(0, 18, "One person rates\n150 webcam sunsets")
box(27, 18, "Computer learns\nto rate photos")
box(54, 18, "It rates about\n3,600 evenings")
box(27, 2, "Weather and satellite\ndata for those evenings", w=24)
box(80, 10, "Forecaster learns which\nweather gives high scores", w=20, blue=True)
arrow(20.5, 22.5, 26.5, 22.5)
arrow(47.5, 22.5, 53.5, 22.5)
arrow(74.5, 21, 79.5, 16.5)
arrow(51.5, 7, 79.5, 12.5)
fig.tight_layout()
fig.savefig("figures/how_it_learns.png")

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
