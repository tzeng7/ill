"""Upcoming games: when and where two teams meet next.

The `schedule` table holds games from the last refresh date to the end of the
season, from the API's games endpoint (about 1,200 games per 30-day call). A
refresh replaces every stored game on or after its start date, so moved or
cancelled games drop out. Lookups read only the table and cost no API calls.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import duckdb
import pandas as pd

from . import ingest

WINDOW_DAYS = 30     # days per API call; ~1,250 games, well under ingest.ROW_GUARD
STALE_DAYS = 3       # refresh automatically when the stored schedule is older than this
ET = ZoneInfo("America/New_York")


def _windows(season: int, today: date) -> list[tuple[date, date]]:
    start, end = ingest.season_window(season)
    start = max(start, today)
    out = []
    while start <= end:
        out.append((start, min(start + timedelta(days=WINDOW_DAYS - 1), end)))
        start += timedelta(days=WINDOW_DAYS)
    return out


def planned_calls(season: int, today: date) -> int:
    return len(_windows(season, today))


def _row(g: dict, season: int) -> dict:
    status = g.get("status")
    status = getattr(status, "value", status)
    st = g.get("seasonType")
    return {
        "game_id": g["id"], "season": season,
        "start_date": pd.Timestamp(g["startDate"]).tz_convert("UTC").tz_localize(None),
        "status": str(status), "season_type": str(getattr(st, "value", st)),
        "tournament": g.get("tournament"), "neutral_site": bool(g.get("neutralSite")),
        "home_team_id": g.get("homeTeamId"), "home_team": g.get("homeTeam"),
        "away_team_id": g.get("awayTeamId"), "away_team": g.get("awayTeam"),
        "venue": g.get("venue"), "city": g.get("city"), "state": g.get("state"),
    }


def refresh(api, con: duckdb.DuckDBPyConnection, season: int, today: date | None = None) -> int:
    """Fetch every game from `today` to the end of the season and replace the stored ones."""
    today = today or datetime.now(timezone.utc).date()
    rows = []
    for start, end in _windows(season, today):
        lo = datetime(start.year, start.month, start.day, tzinfo=timezone.utc)
        hi = datetime(end.year, end.month, end.day, 23, 59, 59, tzinfo=timezone.utc)
        games = api.get_games(lo, hi)
        ingest.log_call(con, "games", {"start": str(start), "end": str(end)}, len(games))
        if len(games) >= ingest.ROW_GUARD:
            raise RuntimeError(f"{len(games)} games in one window: lower WINDOW_DAYS")
        rows += [_row(ingest._as_dict(g), season) for g in games]
    df = pd.DataFrame(rows, columns=list(_row({"id": 0, "startDate": "2000-01-01T00:00:00Z"}, 0)))
    df = df.drop_duplicates("game_id")
    con.register("new_schedule", df)
    try:
        con.execute("BEGIN")
        con.execute("DELETE FROM schedule WHERE season = ? AND start_date::DATE >= ?", [season, today])
        con.execute("INSERT OR REPLACE INTO schedule BY NAME SELECT * FROM new_schedule")
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise
    finally:
        con.unregister("new_schedule")
    return len(df)


def age_days(con: duckdb.DuckDBPyConnection, season: int) -> float | None:
    """Days since the schedule for `season` was last refreshed (None = never)."""
    v = con.execute("SELECT max(fetched_at) FROM schedule WHERE season = ?", [season]).fetchall()[0][0]
    if v is None:
        return None
    return (datetime.now() - v).total_seconds() / 86400


def _game(r: dict, a_id: int | None = None) -> dict:
    when = pd.Timestamp(r["start_date"]).tz_localize("UTC").tz_convert(ET)
    if r["neutral_site"]:
        home = None
    elif a_id is not None:
        home = "a" if r["home_team_id"] == a_id else "b"
    else:
        home = r["home_team"]
    return {
        "game_id": int(r["game_id"]), "date_et": when.strftime("%a %b %-d, %Y"),
        "time_et": when.strftime("%-I:%M %p ET"),
        "home_team": r["home_team"], "away_team": r["away_team"],
        "neutral_site": bool(r["neutral_site"]), "home": home,
        "venue": r["venue"], "city": r["city"], "state": r["state"],
        "tournament": r["tournament"], "status": r["status"],
    }


def next_meeting(con: duckdb.DuckDBPyConnection, season: int, a_id: int, b_id: int,
                 today: date | None = None) -> dict | None:
    """The first stored game between the two teams on or after `today`.

    `home` is None for a neutral site, else "a" or "b" (which of the two is at home).
    """
    today = today or datetime.now(timezone.utc).date()
    r = con.execute("""
        SELECT * FROM schedule
        WHERE season = ? AND start_date::DATE >= ?
          AND ((home_team_id = ? AND away_team_id = ?) OR (home_team_id = ? AND away_team_id = ?))
        ORDER BY start_date LIMIT 1
    """, [season, today, a_id, b_id, b_id, a_id]).df()
    return None if r.empty else _game(r.iloc[0].to_dict(), a_id)


def upcoming(con: duckdb.DuckDBPyConnection, season: int, team_id: int, n: int = 10,
             today: date | None = None) -> list[dict]:
    today = today or datetime.now(timezone.utc).date()
    r = con.execute("""
        SELECT * FROM schedule
        WHERE season = ? AND start_date::DATE >= ? AND ? IN (home_team_id, away_team_id)
        ORDER BY start_date LIMIT ?
    """, [season, today, team_id, n]).df()
    return [_game(x) for x in r.to_dict("records")]


def describe(g: dict) -> str:
    """'Sun Dec 20, 2026, 7:30 PM ET: Illinois vs Missouri at Enterprise Center, St. Louis, MO (neutral site)'"""
    place = ", ".join(x for x in (g["venue"], g["city"], g["state"]) if x)
    if g["neutral_site"]:
        teams, where = f"{g['away_team']} vs {g['home_team']}", "neutral site"
    else:
        teams, where = f"{g['away_team']} at {g['home_team']}", f"{g['home_team']} home game"
    extra = f", {g['tournament']}" if g["tournament"] else ""
    return f"{g['date_et']}, {g['time_et']}: {teams} at {place} ({where}{extra})"
