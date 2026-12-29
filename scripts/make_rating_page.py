"""Self-contained page for rating webcam evenings 1-10 by keyboard. Output: ratings CSV download."""
import base64
import io
import json
import sys

import pandas as pd
from PIL import Image

N, REPEATS, OFFS = 150, 15, (0, 10, 20)
F = pd.read_csv("data/frame_scores.csv")
F = F[F.cam != "ihvy-w-mobo-c"]  # sky is always blown out
ok = F[F.offset_min.isin(OFFS)].groupby(["cam", "date"]).size()
E = ok[ok == len(OFFS)].reset_index()[["cam", "date"]].sample(frac=1, random_state=1)
# Spread over dates first (weather varies by day), then cameras. The model's score is NOT used to choose.
E["k"] = E.groupby("date").cumcount()
E["c"] = E.groupby("cam").cumcount()
E = E.sort_values(["k", "c"], kind="stable").head(N)
E = pd.concat([E, E.sample(REPEATS, random_state=2)]).sample(frac=1, random_state=3)
items = []
for x in E.itertuples():
    strip = Image.new("RGB", (1290, 285))
    for i, o in enumerate(OFFS):
        im = Image.open(f"data/raw/hpwren/{x.cam}/{x.date.replace('-', '')}_{o:+03d}.jpg").resize((430, 285))
        strip.paste(im, (430 * i, 0))
    b = io.BytesIO()
    strip.save(b, "JPEG", quality=80)
    items.append({"cam": x.cam, "date": x.date, "img": base64.b64encode(b.getvalue()).decode()})
html = """<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width"><title>Rate sunsets</title>
<style>body{background:#161616;color:#eee;font:16px system-ui;text-align:center;margin:20px}img{width:100%;max-width:1290px}
button{font:18px system-ui;min-width:48px;padding:10px;margin:3px;background:#333;color:#eee;border:1px solid #666;border-radius:6px}
small{color:#aaa}</style><h2>How beautiful is this sunset? <span id=n></span></h2>
<img id=i alt="Three webcam frames of one evening"><p>Left to right: at sunset, 10 minutes after, 20 minutes after</p><div id=b></div>
<p><button id=u>Undo</button><button id=s>Skip (bad image)</button><button id=d>Download ratings</button></p>
<small>Keys: 1-9, 0 for 10, Backspace to undo, S to skip. Progress is kept in this browser.<br>Images: HPWREN, UC San Diego, CC BY-NC 4.0</small>
<script>const D=__D__,K="sunset-ratings-v1";let R=JSON.parse(localStorage[K]||"[]");const $=x=>document.getElementById(x);
function show(){localStorage[K]=JSON.stringify(R);const k=R.length;$("n").textContent=k<D.length?`${k+1} / ${D.length}`:"All done, please download";
$("i").style.display=k<D.length?"":"none";if(k<D.length)$("i").src="data:image/jpeg;base64,"+D[k].img}
function rate(v){if(R.length<D.length){R.push(v);show()}}function undo(){R.pop();show()}
for(let v=1;v<=10;v++){const e=document.createElement("button");e.textContent=v;e.onclick=()=>rate(v);$("b").append(e)}
$("u").onclick=undo;$("s").onclick=()=>rate("");
$("d").onclick=()=>{const c="order,cam,date,rating\\n"+R.map((v,k)=>[k,D[k].cam,D[k].date,v].join()).join("\\n");
const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([c]));a.download="hpwren_ratings.csv";a.click()};
onkeydown=e=>{if(e.metaKey||e.ctrlKey)return;if(/^[0-9]$/.test(e.key))rate(+e.key||10);else if(e.key=="Backspace")undo();else if(e.key=="s")rate("")};show()</script>"""
open(sys.argv[1], "w").write(html.replace("__D__", json.dumps(items)))
print(len(items), "evenings,", E.date.nunique(), "dates,", E.cam.nunique(), "cameras")
