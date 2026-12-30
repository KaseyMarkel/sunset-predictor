"""HTTP service: Telegram webhook at /telegram, scheduler at /tick.

Environment: TELEGRAM_BOT_TOKEN, WEBHOOK_SECRET, TICK_SECRET, STATE_BUCKET (or STATE_FILE locally).
User IDs and ratings live only in the private bucket, never in the repository.
"""
from __future__ import annotations

import datetime as dt
import hmac
import json
import os
import pickle
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pandas as pd
import requests

from .bot import Bot
from .explain import explain
from .features import live
from .model import FEATURES, add_physics

LOCK = threading.Lock()  # deployed with max one instance, so this serialises all state changes
MODEL = None


class Store:
    def __init__(self):
        self.bucket = os.environ.get("STATE_BUCKET")
        self.file = Path(os.environ.get("STATE_FILE", "data/private/state.json"))
        if self.bucket:
            from google.cloud import storage
            self.blob = storage.Client().bucket(self.bucket).blob("state.json")

    def load(self) -> dict:
        if self.bucket:
            return json.loads(self.blob.download_as_text()) if self.blob.exists() else {}
        return json.loads(self.file.read_text()) if self.file.exists() else {}

    def save(self, s: dict) -> None:
        if self.bucket:
            self.blob.upload_from_string(json.dumps(s), content_type="application/json")
        else:
            self.file.parent.mkdir(parents=True, exist_ok=True)
            self.file.write_text(json.dumps(s))


def send(chat, text, photo=None, markup=None):
    base = f"https://api.telegram.org/bot{os.environ['TELEGRAM_BOT_TOKEN']}/"
    body = {"chat_id": chat} | ({"photo": photo, "caption": text} if photo else {"text": text})
    if markup:
        body["reply_markup"] = markup
    r = requests.post(base + ("sendPhoto" if photo else "sendMessage"), json=body, timeout=20)
    if not r.ok:  # never print the URL: it contains the token
        raise RuntimeError(f"telegram {r.status_code}: {r.json().get('description')}")


def handle(bot, update, now):
    q = update.get("callback_query")
    if q:  # stops the spinner on the tapped button; harmless if it fails
        try:
            requests.post(f"https://api.telegram.org/bot{os.environ['TELEGRAM_BOT_TOKEN']}/answerCallbackQuery",
                          json={"callback_query_id": q["id"]}, timeout=10)
        except requests.RequestException:
            pass
    bot.handle(update, now)


def geocode(q: str) -> dict | None:
    name, _, region = (x.strip() for x in q.partition(","))
    r = requests.get("https://geocoding-api.open-meteo.com/v1/search", params={"name": name, "count": 10}, timeout=20)
    hits = r.json().get("results", []) if r.ok else []
    if region:
        w = region.lower()
        hits = [h for h in hits if any(w in str(h.get(k, "")).lower() for k in ("admin1", "admin2", "country", "country_code"))] or hits
    if not hits:
        return None
    h = hits[0]
    return {"place": ", ".join(x for x in (h["name"], h.get("admin1"), h.get("country_code")) if x),
            "lat": h["latitude"], "lon": h["longitude"], "tz": h["timezone"]}


def forecast(lat, lon, ss, now=None) -> dict:
    global MODEL
    if MODEL is None:
        MODEL = pickle.loads(Path(os.environ.get("MODEL_FILE", "data/model.pkl")).read_bytes())
    row = live(lat, lon, ss, now or dt.datetime.now(dt.timezone.utc))
    X = add_physics(pd.DataFrame([row]))
    kind = MODEL["use"] if all(c in X and X[c].notna().all() for c in FEATURES[MODEL["use"]]) else "forecast"
    raw = float(MODEL[kind].predict(X[FEATURES[kind]].fillna(-1))[0])
    pct = float((MODEL["oof"] < raw).mean() * 100)
    return {"score": raw,
            "percentile": pct, "why": explain(X.iloc[0], pct)}


class Handler(BaseHTTPRequestHandler):
    def _reply(self, code, text="ok"):
        self.send_response(code)
        self.end_headers()
        self.wfile.write(text.encode())

    def _ok(self, header, env):
        want = os.environ.get(env, "")
        return bool(want) and hmac.compare_digest(self.headers.get(header, ""), want)

    def do_GET(self):
        self._reply(200)

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        now = dt.datetime.now(dt.timezone.utc)
        if self.path == "/telegram" and self._ok("X-Telegram-Bot-Api-Secret-Token", "WEBHOOK_SECRET"):
            work = lambda bot: handle(bot, json.loads(body), now)  # noqa: E731
        elif self.path == "/tick" and self._ok("X-Tick-Secret", "TICK_SECRET"):
            work = lambda bot: bot.tick(now)  # noqa: E731
        else:
            return self._reply(403, "no")
        with LOCK:
            store = Store()
            state = store.load()
            try:
                work(Bot(send, state, forecast, geocode))
            except Exception as e:
                print(f"{self.path} failed: {type(e).__name__}", flush=True)
            store.save(state)
        self._reply(200)

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    ThreadingHTTPServer(("", int(os.environ.get("PORT", 8080))), Handler).serve_forever()
