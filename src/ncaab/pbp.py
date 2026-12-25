"""ESPN play-by-play: shot locations, pace and transition, with no CBBD API calls.

ESPN's public game summaries carry every play with the game clock and, for shots, court
coordinates (feet; basket at x=25, y=0.25). Each game is reduced to per-team counts, plus a
compact sheet for its recap (ncaab.recap); the raw plays are not kept.

Which numbers to trust was settled by a split-half test on 2,113 games of 2026-27 (see
docs/pbp_study.md): shot locations, pace and transition share are stable team traits
(reliability 0.54-0.89); shooting percentages by zone are mostly noise (0.20-0.45) and are
not published.
"""

from __future__ import annotations

import json
import math
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta

import duckdb
import pandas as pd

BASE = "https://site.api.espn.com/apis/site/v2/sports/basketball/mens-college-basketball"
TIMEOUT_S = 30
WORKERS = 4                # ~1 request a second in total; ESPN takes ~8 s per summary
MAX_GAMES_PER_RUN = 1500
TIME_BUDGET_S = 15 * 60    # a first run (about 2,000 games) catches up over a few runs
TRANS_SEC = 10             # a shot within 10 s of a steal or defensive rebound = transition
PUTBACK_SEC = 3
PRESS_SEC = 10
BASKET = (25.0, 0.25)

COUNTS = ["fga", "fga_xy", "fgm", "rim_a", "short_a", "mid_a", "corner3_a", "above3_a",
          "trans_a", "trans_m", "oreb", "putback_a", "tov", "press_tov", "first_action_n", "first_action_sec"]

# ESPN team id -> our normalized school name, where ESPN's name differs from ours.
ESPN_NAMES = {"2443": "new orleans", "2900": "st thomas minnesota"}


def _get(path: str) -> dict:
    req = urllib.request.Request(f"{BASE}/{path}", headers={"User-Agent": "ncaab-dashboard"})
    with urllib.request.urlopen(req, timeout=TIMEOUT_S) as r:
        return json.load(r)


def _secs(clock: dict | None) -> float:
    v = (clock or {}).get("displayValue", "0")
    if ":" in v:
        m, s = v.split(":")
        return int(m) * 60 + float(s)
    return float(v)


def _where(p: dict) -> tuple[float, float] | None:
    c = p.get("coordinate") or {}
    x, y = c.get("x"), c.get("y")
    if x is None or y is None or not (0 <= x <= 50 and 0 <= y <= 94):   # ESPN uses -2^31 for unknown
        return None
    return math.hypot(x - BASKET[0], y - BASKET[1]), y


def zone(dist: float, y: float, points: int) -> str:
    if points == 3:
        return "corner3" if y <= 8.5 else "above3"
    return "rim" if dist <= 4 else "short" if dist < 10 else "mid"


def parse(game: dict) -> dict[str, dict]:
    """Per-team counts for one summary. Keys: ESPN team ids. Empty if not exactly two teams."""
    tids = [c["team"]["id"] for c in game["header"]["competitions"][0]["competitors"]]
    if len(tids) != 2:
        return {}
    other = {tids[0]: tids[1], tids[1]: tids[0]}
    S = {t: dict.fromkeys(COUNTS, 0.0) for t in tids}
    poss = {"team": None, "start": None, "kind": None, "period": None, "open": False}
    last_oreb: dict[str, tuple] = {}
    last_make: dict[str, tuple] = {}
    for p in sorted(game.get("plays") or [], key=lambda p: int(p.get("sequenceNumber") or 0)):
        t = (p.get("team") or {}).get("id")
        if t not in S:
            continue
        typ, per, clk = p["type"]["text"], (p.get("period") or {}).get("number"), _secs(p.get("clock"))
        fga = bool(p.get("shootingPlay")) and p.get("pointsAttempted") in (2, 3)

        def start(team, kind):
            poss.update(team=team, start=clk, kind=kind, period=per, open=True)

        def same_poss():
            return poss["open"] and poss["team"] == t and poss["period"] == per

        def first_action():
            if same_poss() and 0 <= poss["start"] - clk <= 35:
                S[t]["first_action_n"] += 1
                S[t]["first_action_sec"] += poss["start"] - clk
            poss["open"] = False

        if fga:
            made = bool(p.get("scoringPlay"))
            S[t]["fga"] += 1
            S[t]["fgm"] += made
            w = _where(p)
            if w:
                S[t]["fga_xy"] += 1
                S[t][zone(w[0], w[1], p["pointsAttempted"]) + "_a"] += 1
            if same_poss() and poss["kind"] in ("dreb", "steal") and poss["start"] - clk <= TRANS_SEC:
                S[t]["trans_a"] += 1
                S[t]["trans_m"] += made
            if t in last_oreb and last_oreb[t][0] == per and 0 <= last_oreb[t][1] - clk <= PUTBACK_SEC:
                S[t]["putback_a"] += 1
            last_oreb.pop(t, None)
            first_action()
            if made:
                last_make[t] = (per, clk)
                start(other[t], "inbound")
        elif typ == "Defensive Rebound":
            start(t, "dreb")
        elif typ == "Offensive Rebound":
            S[t]["oreb"] += 1
            last_oreb[t] = (per, clk)
        elif "Turnover" in typ:
            first_action()
            S[t]["tov"] += 1
            o = other[t]
            if o in last_make and last_make[o][0] == per and 0 <= last_make[o][1] - clk <= PRESS_SEC:
                S[o]["press_tov"] += 1
            start(o, "dead")                  # a Steal event that follows re-labels it live
        elif typ == "Steal":
            start(t, "steal")
        elif p.get("shootingPlay") and p.get("pointsAttempted") == 1:
            m = re.search(r"(\d) of (\d)", p.get("text", ""))
            if m and m.group(1) == m.group(2) and p.get("scoringPlay"):
                start(other[t], "inbound")
    return S


def _rows(game: dict, season: int, day: date) -> tuple[dict, list[dict]]:
    comp = game["header"]["competitions"][0]
    names = {c["team"]["id"]: c["team"].get("location") or c["team"].get("displayName", "") for c in comp["competitors"]}
    gid = str(game["header"]["id"])
    counts = parse(game)
    head = {"espn_game_id": gid, "season": season, "game_date": day, "n_plays": len(game.get("plays") or [])}
    rows = [{"espn_game_id": gid, "espn_team_id": t, "season": season, "game_date": day, "team_name": names[t],
             "opp_espn_id": next(o for o in counts if o != t), **c} for t, c in counts.items()] if head["n_plays"] else []
    return head, rows


def store(con: duckdb.DuckDBPyConnection, heads: list[dict], rows: list[dict]) -> None:
    if heads:
        h = pd.DataFrame(heads)
        con.register("h", h)
        con.execute("INSERT OR REPLACE INTO pbp_games BY NAME SELECT * FROM h")
        con.unregister("h")
    if rows:
        r = pd.DataFrame(rows)
        con.register("r", r)
        con.execute("INSERT OR REPLACE INTO pbp_team_games BY NAME SELECT * FROM r")
        con.unregister("r")


def refresh(con: duckdb.DuckDBPyConnection, season: int, start: date, end: date, get=None,
            max_games: int = MAX_GAMES_PER_RUN, workers: int = WORKERS,
            budget_s: float = TIME_BUDGET_S) -> tuple[int, int]:
    """Fetch completed games from start to end that are not stored yet, oldest first, storing
    as it goes, until max_games or budget_s runs out. Games stored before recaps existed are
    fetched again after the new ones, newest first. Returns (games stored, days scanned)."""
    from . import recap
    t0 = time.monotonic()
    get = get or _get
    seen = {r[0] for r in con.execute("SELECT espn_game_id FROM pbp_games").fetchall()}
    todo: list[tuple[str, date]] = []
    d, days = start, 0
    while d <= end and len(todo) < max_games:
        sb = get(f"scoreboard?dates={d:%Y%m%d}&groups=50&limit=1000")
        days += 1
        todo += [(e["id"], d) for e in sb.get("events", [])
                 if e["status"]["type"]["completed"] and e["id"] not in seen]
        d += timedelta(days=1)
    todo = (todo + recap.missing(con, season))[:max_games]

    def one(item):
        gid, day = item
        try:
            game = get(f"summary?event={gid}")
            try:
                sheet = recap.extract(game)
            except (KeyError, TypeError, ValueError):      # an odd summary costs its recap, not its counts
                sheet = None
            return (*_rows(game, season, day), (str(gid), sheet))
        except Exception:
            time.sleep(1)
            return None
    n = 0
    with ThreadPoolExecutor(workers) as ex:
        for i in range(0, len(todo), 40):
            if time.monotonic() - t0 > budget_s:
                break
            got = [o for o in ex.map(one, todo[i:i + 40]) if o]
            store(con, [o[0] for o in got], [r for o in got for r in o[1]])
            recap.store(con, [o[2] for o in got])
            n += len(got)
    return n, days


def opening_night(con: duckdb.DuckDBPyConnection, season: int, season_start: date) -> date | None:
    """The day before the season's first UTC date, when no game is stored for it: evening games
    in the US are already the next day in UTC, so the opening slate is ESPN's day before ours."""
    eve = season_start - timedelta(days=1)
    n = con.execute("SELECT count(*) FROM pbp_games WHERE season = ? AND game_date <= ?", [season, eve]).fetchone()[0]
    return None if n else eve


def catch_up_from(con: duckdb.DuckDBPyConnection, season: int, season_start: date) -> date:
    last = con.execute("SELECT max(game_date) FROM pbp_games WHERE season = ?", [season]).fetchone()[0]
    return max(season_start, last - timedelta(days=2)) if last else season_start


# --- Team style numbers -----------------------------------------------------------

MIN_GAMES = 5
# key, label, side, numerator, denominator, scale, unit. side: off = the team's own plays,
# def = opponents' plays against it. Reliability from docs/pbp_study.md.
STYLE = [
    ("rim", "Shots at the rim", "off", ["rim_a"], ["fga_xy"], 100, "%"),
    ("mid", "Mid-range jumpers", "off", ["mid_a"], ["fga_xy"], 100, "%"),
    ("three", "Threes", "off", ["corner3_a", "above3_a"], ["fga_xy"], 100, "%"),
    ("corner", "Corner share of threes", "off", ["corner3_a"], ["corner3_a", "above3_a"], 100, "%"),
    ("trans", "Transition shots", "off", ["trans_a"], ["fga"], 100, "%"),
    ("secs", "Seconds to first shot (pace)", "off", ["first_action_sec"], ["first_action_n"], 1, "s"),
    ("rim", "Shots at the rim", "def", ["rim_a"], ["fga_xy"], 100, "%"),
    ("mid", "Mid-range jumpers", "def", ["mid_a"], ["fga_xy"], 100, "%"),
    ("three", "Threes", "def", ["corner3_a", "above3_a"], ["fga_xy"], 100, "%"),
    ("corner", "Corner share of threes", "def", ["corner3_a"], ["corner3_a", "above3_a"], 100, "%"),
    ("trans", "Transition shots", "def", ["trans_a"], ["fga"], 100, "%"),
    ("secs", "Seconds to first shot (pace)", "def", ["first_action_sec"], ["first_action_n"], 1, "s"),
]


def espn_to_team_ids(con: duckdb.DuckDBPyConnection, season: int) -> dict[str, int]:
    from ncaab import odds
    ours = {odds.norm(s): t for t, s in con.execute("SELECT team_id, school FROM teams WHERE season = ?", [season]).fetchall()}
    out = {}
    for eid, name in con.execute("SELECT DISTINCT espn_team_id, team_name FROM pbp_team_games WHERE season = ?",
                                 [season]).fetchall():
        n = ESPN_NAMES.get(eid) or odds.ALIASES.get(odds.norm(name), odds.norm(name))
        if n in ours:
            out[eid] = ours[n]
    return out


def team_style(con: duckdb.DuckDBPyConnection, season: int, as_of: date) -> dict[int, dict]:
    """Per D1 team: each STYLE number, its D1 percentile (100 = most) and the D1 average."""
    cols = ", ".join(f"sum(o.{c}) AS o_{c}, sum(d.{c}) AS d_{c}" for c in COUNTS)
    df = con.execute(f"""
        SELECT o.espn_team_id, count(*) AS games, {cols}
        FROM pbp_team_games o JOIN pbp_team_games d
          ON d.espn_game_id = o.espn_game_id AND d.espn_team_id = o.opp_espn_id
        WHERE o.season = ? AND o.game_date <= ?
        GROUP BY o.espn_team_id""", [season, as_of]).df()
    ids = espn_to_team_ids(con, season)
    d1 = {r[0] for r in con.execute("SELECT DISTINCT team_id FROM d1_team_games WHERE season = ?", [season]).fetchall()}
    df["team_id"] = df["espn_team_id"].map(ids)
    df = df[df["team_id"].isin(d1) & (df["games"] >= MIN_GAMES)].set_index("team_id")
    if df.empty:
        return {}
    out: dict[int, dict] = {int(t): {"games": int(g), "offense": {}, "defense": {}} for t, g in df["games"].items()}
    for key, label, side, num, den, scale, unit in STYLE:
        p = "o_" if side == "off" else "d_"
        n, dn = df[[p + c for c in num]].sum(axis=1), df[[p + c for c in den]].sum(axis=1)
        v = n / dn.where(dn > 0)
        avg = n.sum() / dn.sum()
        pct = v.rank(pct=True) * 100
        for t in df.index:
            if pd.notna(v[t]):
                out[int(t)]["offense" if side == "off" else "defense"][key] = {
                    "label": label, "value": round(float(v[t]) * scale, 1), "d1": round(float(avg) * scale, 1),
                    "pctile": int(round(pct[t])), "unit": unit}
    return out
