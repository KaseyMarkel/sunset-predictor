# Can you forecast a beautiful sunset?

Sunset *time* is a solved problem. Sunset *beauty* isn't. This project forecasts how good tonight's sunset will
look about an hour ahead, and checks itself against webcams and one person's 1-10 ratings.

## Summary

![](figures/best_worst.png)
*Figure 1. The five highest and five lowest forecasts, one per date, picked by the forecast alone. The model had not
seen any evening from those weeks. Images: HPWREN, UC San Diego (CC BY-NC 4.0).*

- On weeks it never saw, the forecast correlates with human ratings at **r = 0.63** (95% interval 0.52-0.73).
  The previous version's hand-tuned formula manages 0.23. Replayed with only the forecast available before sunset, it holds at 0.62.
- In the top fifth of forecasts, 21 of 29 evenings were rated 5 or better. In the bottom fifth, 3 of 29 were.
- Looking **along the sun's path**, not just overhead, is what helps most.
- It is cautious: it rarely forecasts above 6, so read the percentile as well as the score.
- Evidence so far covers one autumn (late September to late December 2026), almost all in Southern California.

## 1. The idea: canvas and gate

A vivid sunset needs a *canvas* (mid or high cloud overhead) and a *gate* (a clear path for the light). Light that
reaches a 10 km-high cloud at sunset skims the Earth about 350 km away, so the weather that matters is far to the west.
For each evening we sample eight points from 0 to 400 km along the sunset direction, using:

| Source | What it gives |
|---|---|
| HRRR forecast, via Open-Meteo | low, middle and high cloud at each point; local humidity, visibility, rain, wind |
| GOES-18 satellite | cloud cover, top height, ice and thickness, at least 75 minutes before sunset |
| CAMS, via Open-Meteo | aerosols and dust |

## 2. Labels: teaching a computer one person's taste

We collected 26,020 frames of 3,900 evenings from 43 west-facing HPWREN cameras. One person rated 150 evenings, where
3 means a plain clear-sky sunset, plus 15 hidden repeats. The repeats agreed at r = 0.95.

![](figures/labeller.png)
*Figure 2. Automatic image score against human rating, on dates held out of training (r = 0.72).*

A first scorer, trained on 896 older ratings from a Berkeley camera, looked excellent there (r = 0.80 per frame) but reached
only 0.35 on these cameras. The current one compares each evening with that camera's usual view.

## 3. Does the forecast work?

Whole weeks are held out for every camera at once, with a two-day buffer, because neighbouring cameras see the same weather.

![](figures/skill.png)
*Figure 3. Agreement with human ratings on 145 held-out evenings.*

![](figures/forecast_vs_human.png)
*Figure 4. Each held-out evening. The order is useful; the range is squeezed towards the middle.*

**Replay with real-time inputs.** The archived forecasts above are fresher than anything available before sunset. Swapping in
the HRRR run started about three hours before sunset, which the bot could really have had, gives r = 0.62 (0.49-0.72) on the
same evenings. Rain, wind and aerosols were not swapped.

## 4. The bot

A Telegram bot sends the forecast an hour before sunset and asks for a rating afterwards. Commands: `/now`,
`/setlocation`, `/stats`, `/stop`. It drops a forecast rather than send it late. Ratings slowly shift the scores towards each
user's taste. Outside the area covered by GOES-18 it uses the forecast-only model, which is untested there.

## Caveats

- One rater, one season, one region. Ninety dates is a small number of independent weather situations.
- Several scorer and feature variants were compared on the same ratings, so the headline may be slightly optimistic.
- HPWREN frames expire after about 90 days, so raw images can't be downloaded again later. Derived tables are committed.

## Reproduce

```bash
uv sync --extra dev && uv run pytest
uv run python scripts/evaluate.py        # from the committed tables
uv run python scripts/train_final.py     # writes data/model.pkl
```

From scratch: `python -m sunset.harvest`, `scripts/build_features.py {hrrr,air,goes}`, `scripts/embed_frames.py`,
`scripts/fit_labeller.py`. The embedding and labelling steps also need `torch` and `open_clip_torch`.
The bot is `python -m sunset.service`; its settings are listed at the top of that file.

## Credits

Webcam data courtesy of HPWREN, University of California San Diego (https://www.hpwren.ucsd.edu/), CC BY-NC 4.0; images
here were cropped or resized. Weather data by [Open-Meteo.com](https://open-meteo.com/) (CC BY 4.0). GOES-18 data: NOAA.
