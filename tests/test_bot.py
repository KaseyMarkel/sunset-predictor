import datetime as dt

import pytest

from sunset.bot import LEAD, RATE_AFTER, Bot, next_event

UTC = dt.timezone.utc
NOON = dt.datetime(2026, 12, 29, 20, 0, tzinfo=UTC)  # noon in California


@pytest.fixture
def b():
    out = []
    bot = Bot(lambda chat, text, **k: out.append((chat, text, k)), {},
              forecast=lambda la, lo, ss: {"score": 6.0, "percentile": 80, "why": "High cloud, open horizon."},
              geocode=lambda q: {"place": "Tokyo", "lat": 35.68, "lon": 139.69, "tz": "Asia/Tokyo"} if "Tokyo" in q else None)
    bot.out = out
    return bot


def msg(b, text, now=NOON, chat=1, uid=[0]):
    uid[0] += 1
    b.handle({"update_id": uid[0], "message": {"chat": {"id": chat}, "text": text}}, now)


def test_forecast_sent_once_an_hour_before_sunset(b):
    msg(b, "/start")
    day, ss = next_event(b.s["users"]["1"], NOON)
    b.out.clear()
    assert b.tick(ss - LEAD - dt.timedelta(minutes=5)) == 0
    assert b.tick(ss - LEAD + dt.timedelta(minutes=2)) == 1
    assert b.tick(ss - LEAD + dt.timedelta(minutes=9)) == 0
    assert "6.0/10" in b.out[0][1]


def test_never_sends_a_stale_forecast(b):
    msg(b, "/start")
    _, ss = next_event(b.s["users"]["1"], NOON)
    assert b.tick(ss + dt.timedelta(minutes=5)) == 0  # the old bot's failure: hours late


def test_rating_goes_to_the_right_evening(b):
    msg(b, "/start")
    _, ss = next_event(b.s["users"]["1"], NOON)
    msg(b, "8", now=NOON)
    msg(b, "3", now=ss + dt.timedelta(minutes=20))
    assert b.s["ratings"] == {"1|2026-12-28": 8, "1|2026-12-29": 3}


def test_button_rating_and_personal_offset(b):
    msg(b, "/start")
    _, ss = next_event(b.s["users"]["1"], NOON)
    b.tick(ss - LEAD)
    b.tick(ss + RATE_AFTER)
    data = b.out[-1][2]["markup"]["inline_keyboard"][1][3]["callback_data"]
    b.handle({"update_id": 999, "callback_query": {"message": {"chat": {"id": 1}}, "data": data}}, ss)
    assert b.s["ratings"]["1|2026-12-29"] == 9
    assert b.offset("1") == pytest.approx(3 / 11)


def test_location_uses_its_own_timezone(b):
    msg(b, "/start")
    msg(b, "/setlocation Tokyo, Japan")
    day, ss = next_event(b.s["users"]["1"], NOON)
    assert day == "2026-12-30" and ss.hour in (7, 8)


def test_duplicate_webhook_ignored_and_failure_isolated(b):
    for c in (1, 2):
        msg(b, "/start", chat=c)
    n = len(b.out)
    u = {"update_id": 5000, "message": {"chat": {"id": 1}, "text": "/stats"}}
    b.handle(u, NOON)
    b.handle(u, NOON)
    assert len(b.out) == n + 1
    b.s["users"]["1"]["tz"] = "Not/AZone"
    _, ss = next_event(b.s["users"]["2"], NOON)
    assert b.tick(ss - LEAD) == 1


def test_asks_for_a_rating_once_even_if_the_forecast_failed(b):
    msg(b, "/start")
    _, ss = next_event(b.s["users"]["1"], NOON)
    b.out.clear()
    assert b.tick(ss + RATE_AFTER) == 1
    assert "How was" in b.out[0][1] and b.out[0][2]["markup"]
    assert b.tick(ss + RATE_AFTER + dt.timedelta(minutes=10)) == 0


def test_no_reminder_if_already_rated(b):
    msg(b, "/start")
    _, ss = next_event(b.s["users"]["1"], NOON)
    msg(b, "4", now=ss + dt.timedelta(minutes=10))
    b.out.clear()
    b.tick(ss + RATE_AFTER)
    assert b.out == []
