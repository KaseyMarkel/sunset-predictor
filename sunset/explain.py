"""One plain sentence about why, from the same numbers the model sees."""


def explain(x, percentile: float = 0) -> str:
    sat = x.get("st_canvas") == x.get("st_canvas") and x.get("st_canvas") is not None
    canvas = max(x["fx_canvas"], x["st_canvas"]) if sat else x["fx_canvas"]
    gate = (x["fx_gate"] + x["st_gate"]) / 2 if sat else x["fx_gate"]
    low = max(x["fx_low"], x["st_low"]) if sat else x["fx_low"]
    if low > .7 and percentile > 50:  # model and simple story disagree: say so
        return "There's a lot of low cloud about, but other signs look decent. Less certain than usual."
    if low > .7:
        return "Low cloud or fog is likely to hide it."
    if canvas < .15:
        return "Few high clouds to catch the light, so expect a clean, simple glow."
    if gate > .65:
        return "High cloud overhead and a clear path for the light to the west: good ingredients."
    if gate < .35:
        return "There is cloud to light up, but more cloud to the west may block the sun."
    return "Some high cloud, and a partly open horizon to the west. Could go either way."
