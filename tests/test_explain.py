from sunset.explain import explain

BASE = dict(fx_canvas=.6, fx_gate=.9, fx_low=0, st_canvas=.6, st_gate=.9, st_low=0)


def test_good_ingredients_and_blocked_horizon():
    assert "good ingredients" in explain(BASE, 90)
    assert "block" in explain(BASE | {"fx_gate": .1, "st_gate": .1}, 40)


def test_low_cloud_message_never_contradicts_a_good_forecast():
    assert "hide" in explain(BASE | {"fx_low": 1}, 10)
    assert "hide" not in explain(BASE | {"fx_low": 1}, 70)


def test_works_without_satellite():
    x = {k: v for k, v in BASE.items() if k.startswith("fx")}
    assert "good ingredients" in explain(x, 90)
