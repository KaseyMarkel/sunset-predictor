"""Open the rating page and save each rating as it is made: python3 scripts/rate.py [ratings.csv] [port] [page.html]"""
import csv
import json
import re
import sys
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
PAGE = Path(ARGS[2] if len(ARGS) > 2 else "data/private/rate.html")
OUT = Path(ARGS[0] if ARGS else "data/hpwren_ratings.csv")
PORT = int(ARGS[1]) if len(ARGS) > 1 else 8765
html = PAGE.read_text()
items = [(d["cam"], d["date"]) for d in json.loads(re.search(r"const D=(\[.*?\]);let R=", html, re.S)[1])]


class H(BaseHTTPRequestHandler):
    def do_GET(self):
        done = []
        if OUT.exists():
            done = [int(r["rating"]) if r["rating"] else "" for r in csv.DictReader(OUT.open())]
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(html.replace("__R__", json.dumps(done)).encode())

    def do_POST(self):
        r = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        ok = self.headers.get("Content-Type") == "application/json" and len(r) <= len(items) \
            and all(v == "" or (isinstance(v, int) and 1 <= v <= 10) for v in r)
        if ok:
            tmp = OUT.with_suffix(".tmp")
            with tmp.open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["order", "cam", "date", "rating"])
                w.writerows([i, *items[i], v] for i, v in enumerate(r))
            tmp.replace(OUT)
        self.send_response(200 if ok else 400)
        self.end_headers()

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    srv = HTTPServer(("127.0.0.1", PORT), H)
    if "--no-open" not in sys.argv:
        webbrowser.open(f"http://127.0.0.1:{PORT}")
    srv.serve_forever()
