"""Download ESPN play-by-play for a date range; keep a compact copy per game. No CBBD calls."""
import json, sys, time, urllib.request, datetime as dt
from pathlib import Path
OUT = Path(sys.argv[1]); start, end = dt.date.fromisoformat(sys.argv[2]), dt.date.fromisoformat(sys.argv[3])
BASE = "https://site.api.espn.com/apis/site/v2/sports/basketball/mens-college-basketball"
get = lambda url: json.load(urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "ncaab-dashboard"}), timeout=30))
KEEP = ("id", "sequenceNumber", "type", "text", "period", "clock", "team", "participants", "coordinate",
        "scoreValue", "scoringPlay", "shootingPlay", "pointsAttempted", "homeScore", "awayScore")
from concurrent.futures import ThreadPoolExecutor
def one(e, d):
        f = OUT / f"{e['id']}.json"
        if f.exists() or not e["status"]["type"]["completed"]:
            return 0
        try:
            g = get(f"{BASE}/summary?event={e['id']}")
        except Exception as ex:
            print("fail", e["id"], type(ex).__name__, flush=True); return 0
        comp = g["header"]["competitions"][0]
        teams = [{"id": c["team"]["id"], "name": c["team"]["location"], "home": c["homeAway"] == "home",
                  "score": c.get("score"), "starters": [a["athlete"]["id"] for b in g["boxscore"].get("players", [])
                    if b["team"]["id"] == c["team"]["id"] for st in b["statistics"] for a in st["athletes"] if a.get("starter")]}
                 for c in comp["competitors"]]
        plays = [{k: p[k] for k in KEEP if k in p} for p in g.get("plays", [])]
        f.write_text(json.dumps({"id": e["id"], "date": str(d), "neutral": comp.get("neutralSite"), "teams": teams, "plays": plays}))
        return 1
d = start; n = 0
with ThreadPoolExecutor(4) as ex:
    while d <= end:
        sb = get(f"{BASE}/scoreboard?dates={d:%Y%m%d}&groups=50&limit=1000")
        n += sum(ex.map(lambda e: one(e, d), sb["events"]))
        print(d, "games so far", n, flush=True)
        d += dt.timedelta(days=1)
