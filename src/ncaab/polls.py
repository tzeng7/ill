"""AP Top 25 polls from ESPN's public API, every week of a season (no CBBD calls).

ESPN's core API lists a season's polls at
  /seasons/{season}/rankings/1          (1 = AP Top 25)
and each poll at
  /seasons/{season}/types/{type}/weeks/{week}/rankings/1
with the 25 ranked teams (`ranks`) and the teams receiving votes (`others`),
each with vote points and ESPN's team id.

Women's team ids are ESPN's, so they map directly. Men's ids are CBBD's, so the
men's ESPN ids are matched by school name (`odds.norm`); unmatched teams keep
team_id NULL and the fetch reports them.
"""

from __future__ import annotations

import json
import urllib.request
from datetime import datetime

import duckdb

CORE = "https://sports.core.api.espn.com/v2/sports/basketball/leagues/{league}"
SITE = "https://site.api.espn.com/apis/site/v2/sports/basketball/{league}"
ESPN_LEAGUE = {"men": "mens-college-basketball", "women": "womens-college-basketball"}
TIMEOUT_S = 20


def _get(url: str) -> dict:
    url = url.replace("http://", "https://").replace(".espn.pvt", ".espn.com")
    req = urllib.request.Request(url, headers={"User-Agent": "ncaab-dashboard"})
    with urllib.request.urlopen(req, timeout=TIMEOUT_S) as r:
        return json.load(r)


def week_refs(league: str, season: int) -> list[tuple[int, int, str]]:
    """(season_type, week, url) of every AP poll ESPN has for the season, oldest first."""
    d = _get(f"{CORE.format(league=ESPN_LEAGUE[league])}/seasons/{season}/rankings/1")
    out = []
    for r in d.get("rankings", []):
        ref = r["$ref"]
        t = int(ref.split("/types/")[1].split("/")[0])
        w = int(ref.split("/weeks/")[1].split("/")[0])
        out.append((t, w, ref))
    return sorted(out)


def parse_week(d: dict, season: int, season_type: int, week: int) -> list[dict]:
    rows = []
    for r in d.get("ranks", []) + d.get("others", []):
        eid = r["team"]["$ref"].split("/teams/")[1].split("?")[0]
        rows.append({"season": season, "season_type": season_type, "week": week,
                     "poll_date": datetime.fromisoformat(d["date"].replace("Z", "+00:00")).replace(tzinfo=None),
                     "espn_id": eid, "rank": int(r.get("current") or 0), "points": float(r.get("points") or 0),
                     "first_place": int(r.get("firstPlaceVotes") or 0)})
    return rows


def espn_names(league: str) -> dict[str, str]:
    """ESPN team id -> location name ("Michigan State"), every D1 team. One request."""
    d = _get(f"{SITE.format(league=ESPN_LEAGUE[league])}/teams?limit=500")
    teams = d["sports"][0]["leagues"][0]["teams"]
    return {t["team"]["id"]: t["team"].get("location") or t["team"]["displayName"] for t in teams}


def team_map(con: duckdb.DuckDBPyConnection, league: str, espn_ids: set[str],
             names: dict[str, str] | None = None) -> dict[str, int]:
    """ESPN id -> our team_id for the given ids."""
    known = {r[0] for r in con.execute("SELECT DISTINCT team_id FROM teams").fetchall()}
    if league == "women":
        return {e: int(e) for e in espn_ids if int(e) in known}
    from . import odds, pbp
    ours = {}
    for t, s in con.execute("SELECT team_id, school FROM teams ORDER BY season").fetchall():
        ours[odds.norm(s)] = t                       # latest season's name wins
    names = names if names is not None else espn_names(league)
    out = {}
    for e in espn_ids:
        n = pbp.ESPN_NAMES.get(e) or odds.norm(names.get(e, ""))
        if n in ours:
            out[e] = ours[n]
    return out


def refresh(con: duckdb.DuckDBPyConnection, league: str, season: int, names: dict[str, str] | None = None,
            refetch_last: int = 1) -> tuple[int, list[str]]:
    """Store every poll of `season` not stored yet (plus the latest `refetch_last`).

    Returns (polls fetched, ESPN ids with no team match).
    """
    have = {(t, w) for t, w in con.execute(
        "SELECT DISTINCT season_type, week FROM polls WHERE season = ?", [season]).fetchall()}
    refs = week_refs(league, season)
    recent = refs[len(refs) - refetch_last:] if refetch_last > 0 else []
    todo = [r for r in refs if (r[0], r[1]) not in have] + [r for r in recent if (r[0], r[1]) in have]
    rows = []
    for t, w, url in todo:
        week = parse_week(_get(url), season, t, w)
        if t < 3 and week and 4 <= week[0]["poll_date"].month <= 6:
            continue                                     # the final poll filed as a regular week; type 3 has it
        rows += week
    if not rows:
        return 0, []
    ids = team_map(con, league, {r["espn_id"] for r in rows}, names)
    for r in rows:
        r["team_id"] = ids.get(r["espn_id"])
    import pandas as pd
    df = pd.DataFrame(rows)
    con.register("new_polls", df)
    try:
        con.execute("BEGIN")
        for t, w in {(r["season_type"], r["week"]) for r in rows}:
            con.execute("DELETE FROM polls WHERE season = ? AND season_type = ? AND week = ?", [season, t, w])
        con.execute("INSERT INTO polls BY NAME SELECT * FROM new_polls")
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise
    finally:
        con.unregister("new_polls")
    return len(todo), sorted({r["espn_id"] for r in rows if r["team_id"] is None})


def weeks(con: duckdb.DuckDBPyConnection, season: int) -> list[tuple[int, int, datetime]]:
    """Stored polls of a season, oldest first: (season_type, week, poll_date)."""
    return [tuple(r) for r in con.execute(
        "SELECT DISTINCT season_type, week, poll_date FROM polls WHERE season = ? ORDER BY poll_date",
        [season]).fetchall()]
