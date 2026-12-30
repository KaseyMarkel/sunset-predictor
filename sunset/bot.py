"""Telegram bot logic. No I/O of its own: Telegram, storage, clock and forecaster are injected."""
from __future__ import annotations

import datetime as dt
from typing import Callable
from zoneinfo import ZoneInfo

from astral import Observer
from astral.sun import sun

LEAD = dt.timedelta(minutes=60)
RATE_AFTER = dt.timedelta(minutes=25)  # colour usually peaks 5-20 min after sunset
WINDOW = dt.timedelta(minutes=30)      # never send a forecast later than this after it was due
MAX_USERS = 100
SHRINK = 10                            # ratings needed before a personal offset gets half weight
HELP = ("I message you an hour before sunset with a forecast, then ask how it was.\n\n"
        "/now - forecast for tonight\n/setlocation City, Region - move me\n"
        "/stats - how well I'm doing\n/stop and /start - pause and resume\n\n"
        "You can also just send a number from 1 to 10 after a sunset.")


def next_event(user: dict, now: dt.datetime) -> tuple[str, dt.datetime]:
    """(local date, sunset in UTC) for the user's current local day."""
    tz = ZoneInfo(user["tz"])
    day = now.astimezone(tz).date()
    ss = sun(Observer(user["lat"], user["lon"]), date=day, tzinfo=tz)["sunset"]
    return day.isoformat(), ss.astimezone(dt.timezone.utc)


def buttons(kind: str, ref: str) -> dict:
    def b(n):
        return {"text": str(n), "callback_data": f"{kind}|{ref}|{n}"}
    rows = [[b(n) for n in range(1, 6)], [b(n) for n in range(6, 11)]]
    if kind == "live":
        rows.append([{"text": "Didn't see it", "callback_data": f"live|{ref}|0"}])
    return {"inline_keyboard": rows}


class Bot:
    def __init__(self, send: Callable, state: dict, forecast: Callable, geocode: Callable,
                 photo: Callable | None = None):
        self.send, self.forecast, self.geocode, self.photo = send, forecast, geocode, photo
        self.s = state
        for k in ("users", "forecasts", "ratings", "photo_ratings"):
            state.setdefault(k, {})
        state.setdefault("seen_updates", [])

    # ---- incoming ----------------------------------------------------------------
    def handle(self, update: dict, now: dt.datetime) -> None:
        uid = update.get("update_id")
        if uid in self.s["seen_updates"]:  # Telegram retries webhooks
            return
        self.s["seen_updates"] = (self.s["seen_updates"] + [uid])[-200:]
        if "callback_query" in update:
            q = update["callback_query"]
            self._button(str(q["message"]["chat"]["id"]), q["data"], now)
        elif "text" in update.get("message", {}):
            m = update["message"]
            self._text(str(m["chat"]["id"]), m["text"].strip(), now)

    def _text(self, chat: str, text: str, now: dt.datetime) -> None:
        cmd, _, arg = text.partition(" ")
        cmd = cmd.lower().split("@")[0]
        u = self.s["users"].get(chat)
        if u is None:
            if len(self.s["users"]) >= MAX_USERS:
                self.send(chat, "Sorry, the bot is full right now.")
                return
            u = self.s["users"][chat] = {"place": "Richmond, CA", "lat": 37.9358, "lon": -122.3478,
                                         "tz": "America/Los_Angeles", "active": True}
            self.send(chat, f"Welcome! You're set to {u['place']}.\n\n{HELP}")
            if cmd == "/start":
                return
        if cmd == "/start":
            u["active"] = True
            self.send(chat, f"You're on. Location: {u['place']}.\n\n{HELP}")
        elif cmd == "/stop":
            u["active"] = False
            self.send(chat, "Paused. Send /start to resume.")
        elif cmd == "/setlocation":
            hit = self.geocode(arg) if arg else None
            if not hit:
                self.send(chat, "I couldn't find that. Try: /setlocation Berkeley, California")
                return
            u.update(hit)
            self.send(chat, f"Moved you to {u['place']} ({u['lat']:.2f}, {u['lon']:.2f}).")
        elif cmd == "/now":
            day, ss = next_event(u, now)
            self.send(chat, self._forecast_text(chat, u, day, ss))
        elif cmd == "/photo":
            self._send_photo(chat, now)
        elif cmd == "/stats":
            self.send(chat, self.stats(chat))
        elif text.isdigit() and 1 <= int(text) <= 10:
            self._rate(chat, self._day_being_rated(u, now), int(text))
        else:
            self.send(chat, HELP)

    @staticmethod
    def _day_being_rated(u: dict, now: dt.datetime) -> str:
        """Before tonight's sunset a bare number means yesterday's."""
        day, ss = next_event(u, now)
        if now < ss - dt.timedelta(minutes=15):
            return (dt.date.fromisoformat(day) - dt.timedelta(days=1)).isoformat()
        return day

    def _button(self, chat: str, data: str, now: dt.datetime) -> None:
        kind, ref, n = data.split("|")
        n = int(n)
        if not 0 <= n <= 10:
            return
        if kind == "live" and n:
            self._rate(chat, ref, n)
        elif kind == "live":
            self.send(chat, "No problem.")
        elif kind == "photo" and n:
            self.s["photo_ratings"][f"{chat}|{ref}"] = n
            self.send(chat, f"Saved {n}/10 for that photo. /photo for another.")

    def _rate(self, chat: str, day: str, n: int) -> None:
        self.s["ratings"][f"{chat}|{day}"] = n
        f = self.s["forecasts"].get(f"{chat}|{day}")
        self.send(chat, f"Saved {n}/10 for {day}." + (f" I had predicted {f['shown']:.1f}." if f else ""))

    # ---- outgoing ----------------------------------------------------------------
    def offset(self, chat: str) -> float:
        """Shrunken personal correction: your ratings minus the raw forecast."""
        d = [r - self.s["forecasts"][k]["raw"] for k, r in self.s["ratings"].items()
             if k.startswith(chat + "|") and k in self.s["forecasts"]]
        return sum(d) / (len(d) + SHRINK) if d else 0.0

    def _forecast_text(self, chat: str, u: dict, day: str, ss: dt.datetime) -> str:
        f = self.forecast(u["lat"], u["lon"], ss)
        shown = min(10.0, max(1.0, f["score"] + self.offset(chat)))
        self.s["forecasts"][f"{chat}|{day}"] = {"raw": f["score"], "shown": shown}
        t = ss.astimezone(ZoneInfo(u["tz"]))
        pct = f"Better than about {f['percentile']:.0f}% of evenings.\n" if f.get("percentile") is not None else ""
        return f"Sunset for {u['place']}: {shown:.1f}/10\n{pct}{f['why']}\n\nSun sets at {t:%-I:%M %p}."

    def _send_photo(self, chat: str, now: dt.datetime) -> None:
        p = self.photo(chat, now) if self.photo else None
        if not p:
            self.send(chat, "No webcam sunsets left to rate right now.")
            return
        self.send(chat, "How good is this one?\nImage: HPWREN, UC San Diego (CC BY-NC 4.0)",
                  photo=p["file"], markup=buttons("photo", p["ref"]))

    def tick(self, now: dt.datetime) -> int:
        """Call every few minutes. Idempotent: each message goes out at most once a day."""
        sent = 0
        for chat, u in list(self.s["users"].items()):
            if not u["active"]:
                continue
            try:
                day, ss = next_event(u, now)
                if ss - LEAD <= now < ss - LEAD + WINDOW and u.get("last_forecast") != day:
                    self.send(chat, self._forecast_text(chat, u, day, ss))
                    u["last_forecast"] = day
                    sent += 1
                if ss + RATE_AFTER <= now < ss + RATE_AFTER + 4 * WINDOW and u.get("last_ask") != day \
                        and u.get("last_forecast") == day:
                    if f"{chat}|{day}" not in self.s["ratings"]:
                        self.send(chat, "How was the sunset tonight?", markup=buttons("live", day))
                    u["last_ask"] = day
                    sent += 1
            except Exception as e:  # one user's failure must not silence the rest
                print(f"tick failed for one user: {type(e).__name__}", flush=True)  # details could hold the token
        return sent

    def stats(self, chat: str) -> str:
        p = [(self.s["forecasts"][k]["shown"], r) for k, r in self.s["ratings"].items()
             if k.startswith(chat + "|") and k in self.s["forecasts"]]
        if not p:
            return "No rated forecasts yet. Rate tonight's sunset and I'll start keeping score."
        return f"{len(p)} rated forecasts. On average I'm off by {sum(abs(a - b) for a, b in p) / len(p):.1f} points."
