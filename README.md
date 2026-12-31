# Will tonight's sunset be beautiful?

Any app can tell you *when* the sun sets. This one forecasts how good it will *look*, from 1 to 10, and messages you
on Telegram an hour before.

![](figures/best_worst.png)
*Figure 1. The evenings the model forecast highest (top) and lowest (bottom), one per date. It chose them from weather data
alone, in weeks it had not been trained on. Images: HPWREN, UC San Diego (CC BY-NC 4.0).*

## Summary

- **It works, imperfectly.** Of the evenings it ranked in its top fifth, 21 of 29 were rated 5 or better by a person. In
  the bottom fifth, 3 of 29 were.
- **The trick is looking towards the sunset**, up to 400 km away, not just at the sky overhead.
- **It works from autumn to spring, but not yet in summer.** Tested on a new year of evenings at one coastal camera, it did well from
  January to April and showed no skill from May to September. The Bay Area is still unproven.

## 1. What makes a good sunset

You need two things: a **canvas**, high cloud overhead to catch the color, and an open **gate**, a clear path for the
light to reach it. Because the Earth is round, light that hits a high cloud above you at sunset has just skimmed the
ground about 350 km away. A bank of low cloud out there can ruin a sky that looks promising from where you stand.

![](figures/canvas_gate.png)
*Figure 2. The same high cloud with the gate open and shut. The light's path looks curved because the ground is drawn flat.*

So for each evening, the model checks clouds, haze and humidity at eight points between you and 400 km towards the
sunset. The data come from US weather forecasts, a weather satellite and an air-quality model.

## 2. How it learned

A model needs thousands of examples, and nobody wants to rate thousands of sunsets. So it learned in two steps.

![](figures/how_it_learns.png)
*Figure 3. A person teaches the computer to rate photos. Those ratings then teach the forecaster.*

One person rated 150 evenings from 43 webcams, where 3 means a plain, clear-sky sunset. The photo rater learned that taste
well enough to be useful, though it is typically off by about one point. The forecaster never sees a photo of the evening
it is forecasting, only the weather.

## 3. Does it work?

To test it fairly, we hid whole weeks, trained on the rest, and compared forecasts for the hidden weeks with the
person's own ratings.

![](figures/fifths.png)
*Figure 4. 145 hidden evenings, sorted from lowest to highest forecast and split into five equal groups. Good sunsets
cluster in the top group.*

![](figures/skill.png)
*Figure 5. How closely each method tracks the person's ratings: 0 is no relationship, 1 is perfect. The black lines show
the uncertainty.*

Looking towards the sunset beats looking only overhead, and combining everything does best (0.63, against 0.23 for this
project's earlier hand-written formula). Repeating the test with a weather forecast issued about three hours before sunset,
as the bot would have, gave nearly the same result (0.62).

## 4. Does it work in other seasons?

The model learned from one autumn. To see if that carries over, HPWREN restored 91 older evenings from a camera in La Jolla, January
to September 2026, and the same person rated 46 of them.

![](figures/seasons.png)
*Figure 6. The autumn-trained model in autumn and in months it never saw, on the same scale as Figure 5. The black lines show the
uncertainty, which is wide: there are only 20 and 26 evenings in the two new groups, and we chose the May split after seeing the
results. Autumn is 0.60 here, not 0.63, because this test was slightly stricter.*

It held up from January to April. From May to September, when low coastal cloud is common, its forecasts had almost nothing
to do with how the sunset looked. Retraining with the new evenings didn't fix this: three versions all did about the same as the
original on the new months. So the bot still uses the original model. One camera every third day is probably too little to learn summer from.

## 5. The bot

An hour before sunset it sends a score and a one-line reason. About 25 minutes after sunset it asks how it was, and you tap
a number. Your ratings gradually shift its scores towards your taste.

Commands: `/now`, `/setlocation`, `/stats`, `/stop`, `/start`.

## 6. What it can't do yet

- **Don't trust it in summer**, especially near the coast.
- **It plays safe.** It rarely forecasts above 6, so "better than 90% of evenings" says more than the score.
- **It reflects one person's taste**, learned from about 90 days of weather. We also tried several versions against the same
  ratings, so the results above may be slightly flattering.
- **It needs more summers.** The webcam images disappear after about 90 days, so a weekly job now saves new ones for retraining.

## For developers

```bash
pip install -e ".[dev]" && pytest
python scripts/evaluate.py       # rerun the test from the saved tables
python scripts/train_final.py    # train the model the bot uses
```

To rebuild from raw data, run `python -m sunset.harvest`, `scripts/build_features.py {hrrr,air,goes}`, `scripts/embed_frames.py`
and `scripts/fit_labeller.py`; the last two also need `torch` and `open_clip_torch`. `scripts/new_season_test.py` runs the test in section 4. `scripts/make_figures.py` draws the
figures and needs `matplotlib`. The bot is `python -m sunset.service`, with its settings listed at the top of that file.
Bot and weekly job both run on Google Cloud.

## Credits

Webcam images: HPWREN, University of California San Diego (https://www.hpwren.ucsd.edu/), CC BY-NC 4.0, cropped or resized.
Weather: [Open-Meteo.com](https://open-meteo.com/) (CC BY 4.0), including NOAA HRRR and CAMS data. Satellite: NOAA GOES-18.
