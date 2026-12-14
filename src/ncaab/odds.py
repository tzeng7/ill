"""Pinnacle odds for upcoming games, from Pinnacle's guest API.

This is the unauthenticated API behind pinnacle.com's own pages. It is
unofficial and undocumented: it can change, block, or disappear without
notice. Pinnacle closed its documented API to the public in July 2025.
Any failure is logged and the site builds without odds.

Pinnacle posts most college lines on the day of the game, so only games in
the next day or so usually have prices.
"""

from __future__ import annotations

import json
import re
import unicodedata
import urllib.request
from difflib import SequenceMatcher
from datetime import datetime, timedelta

import duckdb
import pandas as pd

BASE = "https://guest.api.arcadia.pinnacle.com/0.1/leagues/493"     # 493 = NCAA (USA)
MATCH_WINDOW = timedelta(hours=12)      # Pinnacle start time vs schedule start time
MIN_SIMILARITY = 0.5                    # for the one name that is not an exact match
TIMEOUT_S = 20

# Pinnacle name -> our school name, both normalized, where they differ. Exact names only.
ALIASES = {
    "miami florida": "miami", "miami ohio": "miami oh", "mississippi": "ole miss",
    "st marys ca": "st marys", "college of charleston": "charleston", "mcneese st": "mcneese",
    "tennessee martin": "ut martin", "louisiana monroe": "ul monroe",
    "appalachian st": "app st", "connecticut": "uconn",
    "hawaii": "hawaii", "north carolina st": "nc st", "southern methodist": "smu",
    "louisiana st": "lsu", "texas christian": "tcu", "brigham young": "byu",
    "virginia commonwealth": "vcu", "central florida": "ucf", "nevada las vegas": "unlv",
    "southern california": "usc", "massachusetts": "umass", "pennsylvania": "penn",
}


def norm(name: str) -> str:
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    s = s.replace("&", " and ").replace("'", "").replace("’", "")
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    s = " ".join("st" if w in ("state", "saint", "st") else w for w in s.split())
    return ALIASES.get(s, s)


def _get(path: str):
    req = urllib.request.Request(f"{BASE}/{path}", headers={"User-Agent": "ncaab-dashboard"})
    with urllib.request.urlopen(req, timeout=TIMEOUT_S) as r:
        return json.load(r)


def fetch(get=_get) -> tuple[list[dict], list[dict]]:
    return get("matchups"), get("markets/straight")


def parse(matchups: list[dict], markets: list[dict], fetched_at: datetime) -> pd.DataFrame:
    """One row per full-game matchup with at least one main-line price."""
    games = {}
    for m in matchups:
        if m.get("type") != "matchup" or m.get("parentId") or m.get("isLive"):
            continue
        side = {p.get("alignment"): p.get("name") for p in m.get("participants") or []}
        if "home" in side and "away" in side:
            games[m["id"]] = {"fetched_at": fetched_at, "matchup_id": m["id"],
                              "start_time": pd.Timestamp(m["startTime"]).tz_convert("UTC").tz_localize(None),
                              "home_name": side["home"], "away_name": side["away"]}
    for k in markets:
        g = games.get(k.get("matchupId"))
        if g is None or k.get("period") != 0 or k.get("isAlternate") or k.get("status", "open") != "open":
            continue
        by = {p.get("designation"): p for p in k.get("prices") or []}
        if k["type"] == "moneyline" and "home" in by and "away" in by:
            g["ml_home"], g["ml_away"] = by["home"]["price"], by["away"]["price"]
        elif k["type"] == "spread" and "home" in by:
            g["spread"], g["spread_home_price"] = by["home"].get("points"), by["home"]["price"]
            g["spread_away_price"] = (by.get("away") or {}).get("price")
        elif k["type"] == "total" and "over" in by:
            g["total"], g["over_price"] = by["over"].get("points"), by["over"]["price"]
            g["under_price"] = (by.get("under") or {}).get("price")
    cols = ["fetched_at", "matchup_id", "start_time", "home_name", "away_name", "ml_home", "ml_away",
            "spread", "spread_home_price", "spread_away_price", "total", "over_price", "under_price"]
    rows = [g for g in games.values() if any(c in g for c in ("ml_home", "spread", "total"))]
    return pd.DataFrame(rows, columns=cols)


def refresh(con: duckdb.DuckDBPyConnection, now: datetime, get=_get) -> str:
    """Fetch and store current odds. Returns a short status for the build log. `now` is naive UTC."""
    try:
        df = parse(*fetch(get), now)
    except Exception as e:
        con.execute("INSERT INTO odds_fetches VALUES (?, false, NULL)", [now])
        return f"fetch failed ({getattr(e, 'code', None) or type(e).__name__})"
    if not df.empty:
        con.register("new_odds", df)
        try:
            con.execute("INSERT OR REPLACE INTO odds BY NAME SELECT * FROM new_odds")
        finally:
            con.unregister("new_odds")
    con.execute("INSERT INTO odds_fetches VALUES (?, true, ?)", [now, len(df)])
    return f"{len(df)} games with lines"


def last_fetch(con: duckdb.DuckDBPyConnection) -> datetime | None:
    return con.execute("SELECT max(fetched_at) FROM odds_fetches WHERE ok").fetchone()[0]


def latest(con: duckdb.DuckDBPyConnection, now: datetime) -> pd.DataFrame:
    """Odds from the last good fetch for games that have not started."""
    last = last_fetch(con)
    if last is None:
        return parse([], [], now)
    return con.execute("SELECT * FROM odds WHERE fetched_at = ? AND start_time > ?", [last, now]).df()


def implied(home: float | None, away: float | None) -> float | None:
    """Home win chance from a moneyline pair, with the bookmaker's margin removed."""
    def raw(p):
        return 100 / (p + 100) if p > 0 else -p / (-p + 100)
    if home is None or away is None or pd.isna(home) or pd.isna(away):
        return None
    h, a = raw(home), raw(away)
    return h / (h + a)


def match(odds: pd.DataFrame, games: pd.DataFrame) -> tuple[dict[int, dict], list[str]]:
    """Map schedule game_id -> odds, from our home team's side. Returns (matched, unmatched).

    games: schedule rows with game_id, start_date (naive UTC), home_team, away_team.
    A Pinnacle game matches when both names equal (after normalizing) the two
    teams of exactly one scheduled game starting within MATCH_WINDOW. Failing
    that, when one name matches exactly, that team's only game in the window
    is used, provided the other name is still similar (a spelling difference
    such as "Tennessee Martin" vs "UT Martin").
    """
    out, missed = {}, []
    if odds.empty or games.empty:
        return out, missed
    games = games.assign(h=games["home_team"].map(norm), a=games["away_team"].map(norm))
    val = lambda x: None if x is None or pd.isna(x) else float(x)
    for o in odds.itertuples():
        h, a = norm(o.home_name), norm(o.away_name)
        near = games[(games["start_date"] - o.start_time).abs() <= MATCH_WINDOW]
        g = near[((near["h"] == h) & (near["a"] == a)) | ((near["h"] == a) & (near["a"] == h))]
        if g.empty:
            g = _anchored(near, h, a)
        if len(g) != 1:
            missed.append(f"{o.away_name} at {o.home_name}")
            continue
        g = g.iloc[0]
        flip = g["h"] == a or g["a"] == h        # Pinnacle lists the teams the other way round
        sp = val(o.spread)
        ml_h, ml_a = val(o.ml_away if flip else o.ml_home), val(o.ml_home if flip else o.ml_away)
        out[int(g["game_id"])] = {
            "spread": None if sp is None else (-sp if flip else sp),
            "spread_home_price": val(o.spread_away_price if flip else o.spread_home_price),
            "spread_away_price": val(o.spread_home_price if flip else o.spread_away_price),
            "total": val(o.total), "over_price": val(o.over_price), "under_price": val(o.under_price),
            "ml_home": ml_h, "ml_away": ml_a, "home_win": implied(ml_h, ml_a),
        }
    return out, missed


def _anchored(near: pd.DataFrame, h: str, a: str) -> pd.DataFrame:
    """Games where one side matches exactly and the other side is similar."""
    sim = lambda x, y: SequenceMatcher(None, x, y).ratio()
    hits = set()
    for exact, other in ((h, a), (a, h)):
        for g in near[(near["h"] == exact) | (near["a"] == exact)].itertuples():
            if sim(other, g.a if g.h == exact else g.h) >= MIN_SIMILARITY:
                hits.add(g.Index)
    return near.loc[sorted(hits)]
