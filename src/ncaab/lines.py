"""Betting lines from the CollegeBasketballData API.

Used to test the model against the market (market.py), to fit line ratings
(lineratings.py), and to grade the shown projections (report.py).
"""

from __future__ import annotations

from datetime import date

import duckdb
import pandas as pd

from ncaab.ingest import ROW_GUARD, _as_dict, _utc, log_call, season_window, windows

# One week of lines is about 350 games, so 30 days is about 1,500 rows per call.
WINDOW_DAYS = 30


def _rows(payloads: list[dict]) -> list[dict]:
    out = []
    for g in payloads:
        for ln in g.get("lines") or []:
            if ln.get("spread") is None and ln.get("overUnder") is None:
                continue
            out.append({
                "game_id": g["gameId"], "provider": ln["provider"], "season": g["season"],
                "start_date": g["startDate"],
                "home_team_id": g.get("homeTeamId"), "away_team_id": g.get("awayTeamId"),
                "spread": ln.get("spread"), "over_under": ln.get("overUnder"),
                "spread_open": ln.get("spreadOpen"), "over_under_open": ln.get("overUnderOpen"),
                "home_moneyline": ln.get("homeMoneyline"), "away_moneyline": ln.get("awayMoneyline"),
            })
    return out


def store(con: duckdb.DuckDBPyConnection, payloads: list[dict]) -> int:
    """Upsert lines. Returns rows stored (games x sportsbooks)."""
    rows = _rows(payloads)
    if not rows:
        return 0
    df = pd.DataFrame(rows)
    df["start_date"] = pd.to_datetime(df["start_date"], utc=True).dt.tz_localize(None)
    for c in ("spread", "over_under", "spread_open", "over_under_open", "home_moneyline", "away_moneyline"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    con.register("new_lines", df)
    try:
        con.execute("INSERT OR REPLACE INTO lines BY NAME SELECT * FROM new_lines")
    finally:
        con.unregister("new_lines")
    return len(df)


def fetch_window(api, con: duckdb.DuckDBPyConnection, start: date, end: date) -> tuple[int, int]:
    """Fetch one window, splitting it if the response looks capped. Returns (calls, rows stored)."""
    params = {"start_date_range": _utc(start), "end_date_range": _utc(end)}
    payloads = [_as_dict(x) for x in api.get_lines(**params)]
    log_call(con, "lines", params, len(payloads))
    if len(payloads) >= ROW_GUARD and (end - start).days > 1:
        mid = start + (end - start) / 2
        c1, r1 = fetch_window(api, con, start, mid)
        c2, r2 = fetch_window(api, con, mid, end)
        return 1 + c1 + c2, r1 + r2
    return 1, store(con, payloads)


def ingest_season(api, con: duckdb.DuckDBPyConnection, season: int, progress: bool = False) -> tuple[int, int]:
    calls = rows = 0
    for ws, we in windows(*season_window(season), days=WINDOW_DAYS):
        c, r = fetch_window(api, con, ws, we)
        calls, rows = calls + c, rows + r
        if progress:
            print(f"  {ws} -> {we}: {r} lines ({c} call(s))")
    return calls, rows


def planned_calls(seasons: list[int]) -> int:
    return sum(len(list(windows(*season_window(s), days=WINDOW_DAYS))) for s in seasons)


def consensus(con: duckdb.DuckDBPyConnection, seasons: list[int]) -> pd.DataFrame:
    """One row per game: the mean across sportsbooks of each line, from the home side.

    Spreads stored with the teams swapped are turned around first
    (lineratings.repair); `swapped` counts them.
    """
    from ncaab import lineratings
    fixes = pd.concat([lineratings.repair(con, s, prior=lineratings.prior(con, s)) for s in seasons])
    fixes = fixes[["game_id", "provider", "swapped", "swapped_open"]]
    con.register("line_fixes", fixes)
    try:
        return con.execute(f"""
        SELECT game_id, any_value(season) AS season, any_value(home_team_id) AS home_team_id,
               any_value(away_team_id) AS away_team_id, count(*) AS books,
               avg(CASE WHEN swapped THEN -spread ELSE spread END) AS spread, avg(over_under) AS over_under,
               avg(CASE WHEN swapped_open THEN -spread_open ELSE spread_open END) AS spread_open,
               avg(over_under_open) AS over_under_open,
               count(*) FILTER (WHERE swapped) AS swapped
        FROM lines LEFT JOIN line_fixes USING (game_id, provider) WHERE season IN ({",".join("?" * len(seasons))})
        GROUP BY game_id
    """, seasons).df()
    finally:
        con.unregister("line_fixes")
