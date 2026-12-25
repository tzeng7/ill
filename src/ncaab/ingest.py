"""Pull data from the CollegeBasketballData API into DuckDB.

The `api` argument of every function only needs two methods:
    get_game_teams(start_date_range=..., end_date_range=...) -> list
    get_teams(season=...) -> list
`client.CbbdSource` provides them from the real API; tests pass a fake.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import Any, Iterator, Protocol

import duckdb
import pandas as pd

from ncaab.flatten import flatten_game_team, is_complete

# Days per API request. One week of all D1 games is roughly 1,000-2,000
# team-game rows, which keeps each response small.
WINDOW_DAYS = 7

# Assumption: the API may cap rows per response. The cap is not documented in
# the client, so if a window returns at least this many rows we split it and
# fetch again rather than risk silently missing games.
ROW_GUARD = 3000


class Source(Protocol):
    def get_game_teams(self, start_date_range: datetime, end_date_range: datetime) -> list: ...
    def get_teams(self, season: int) -> list: ...


def _as_dict(x: Any) -> dict:
    return x.to_dict() if hasattr(x, "to_dict") else dict(x)


def season_window(season: int) -> tuple[date, date]:
    """Date span of a season. Season 2027 = 2026-27: Nov 1, 2026 to Apr 15, 2027."""
    return date(season - 1, 11, 1), date(season, 4, 15)


def windows(start: date, end: date, days: int = WINDOW_DAYS) -> Iterator[tuple[date, date]]:
    """Split [start, end) into consecutive windows of `days` days."""
    cur = start
    while cur < end:
        nxt = min(cur + timedelta(days=days), end)
        yield cur, nxt
        cur = nxt


def _utc(d: date) -> datetime:
    return datetime(d.year, d.month, d.day, tzinfo=timezone.utc)


@dataclass
class IngestResult:
    calls: int = 0
    rows_fetched: int = 0
    rows_stored: int = 0
    rows_skipped_incomplete: int = 0

    def __iadd__(self, other: "IngestResult") -> "IngestResult":
        self.calls += other.calls
        self.rows_fetched += other.rows_fetched
        self.rows_stored += other.rows_stored
        self.rows_skipped_incomplete += other.rows_skipped_incomplete
        return self


def log_call(con: duckdb.DuckDBPyConnection, endpoint: str, params: dict, n_rows: int) -> None:
    con.execute(
        "INSERT INTO api_calls (endpoint, params, n_rows) VALUES (?, ?, ?)",
        [endpoint, json.dumps(params, default=str), n_rows],
    )


def calls_this_month(con: duckdb.DuckDBPyConnection) -> int:
    return con.execute(
        "SELECT count(*) FROM api_calls WHERE date_trunc('month', called_at) = date_trunc('month', current_timestamp)"
    ).fetchall()[0][0]


def store_game_teams(con: duckdb.DuckDBPyConnection, payloads: list[dict]) -> tuple[int, int]:
    """Upsert raw payloads and flattened rows. Returns (stored, skipped_incomplete)."""
    rows, raws = [], []
    for p in payloads:
        row = flatten_game_team(p)
        if not is_complete(row):
            continue
        rows.append(row)
        raws.append({"game_id": p["gameId"], "team_id": p["teamId"],
                     "payload": json.dumps(p, default=str)})
    if not rows:
        return 0, len(payloads)

    df = pd.DataFrame(rows)
    df["start_date"] = pd.to_datetime(df["start_date"], utc=True).dt.tz_localize(None)
    raw_df = pd.DataFrame(raws)

    con.register("new_rows", df)
    con.register("new_raw", raw_df)
    try:
        con.execute("BEGIN")
        con.execute("INSERT OR REPLACE INTO team_games BY NAME SELECT * FROM new_rows")
        con.execute(
            "INSERT OR REPLACE INTO raw_game_teams (game_id, team_id, payload) "
            "SELECT game_id, team_id, payload::JSON FROM new_raw"
        )
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise
    finally:
        con.unregister("new_rows")
        con.unregister("new_raw")
    return len(rows), len(payloads) - len(rows)


def fetch_window(api: Source, con: duckdb.DuckDBPyConnection, start: date, end: date) -> IngestResult:
    """Fetch and store one date window, splitting it if the response looks capped."""
    res = IngestResult()
    params = {"start_date_range": _utc(start), "end_date_range": _utc(end)}
    payloads = [_as_dict(x) for x in api.get_game_teams(**params)]
    res.calls += 1
    log_call(con, "games/teams", params, len(payloads))

    if len(payloads) >= ROW_GUARD and (end - start).days > 1:
        mid = start + (end - start) / 2
        res += fetch_window(api, con, start, mid)
        res += fetch_window(api, con, mid, end)
        return res

    res.rows_fetched = len(payloads)
    res.rows_stored, res.rows_skipped_incomplete = store_game_teams(con, payloads)
    return res


def ingest_range(api: Source, con: duckdb.DuckDBPyConnection, start: date, end: date,
                 progress: bool = False) -> IngestResult:
    total = IngestResult()
    for ws, we in windows(start, end):
        r = fetch_window(api, con, ws, we)
        total += r
        if progress:
            print(f"  {ws} -> {we}: {r.rows_stored} rows stored ({r.calls} call(s))")
    return total


def ingest_teams(api: Source, con: duckdb.DuckDBPyConnection, season: int) -> int:
    teams = [_as_dict(t) for t in api.get_teams(season=season)]
    log_call(con, "teams", {"season": season}, len(teams))
    if not teams:
        return 0
    df = pd.DataFrame([{
        "season": season,
        "team_id": t["id"],
        "school": t["school"],
        "abbreviation": t.get("abbreviation"),
        "conference": t.get("conference"),
    } for t in teams])
    con.register("new_teams", df)
    try:
        con.execute("INSERT OR REPLACE INTO teams BY NAME SELECT * FROM new_teams")
    finally:
        con.unregister("new_teams")
    return len(df)


def ingest_api_ratings(api, con: duckdb.DuckDBPyConnection, season: int) -> int:
    """Store the API's own adjusted ratings for one season (one API call)."""
    rows = [_as_dict(r) for r in api.get_adjusted_efficiency(season=season)]
    log_call(con, "ratings/adjusted", {"season": season}, len(rows))
    if not rows:
        return 0
    df = pd.DataFrame([{
        "season": season, "team_id": r["teamId"], "team": r["team"],
        "conference": r.get("conference"), "off_rating": r.get("offensiveRating"),
        "def_rating": r.get("defensiveRating"), "net_rating": r.get("netRating"),
        "fetched_at": datetime.now(timezone.utc).replace(tzinfo=None),      # a replaced row keeps its old default
    } for r in rows])
    con.register("new_api_ratings", df)
    try:
        con.execute("INSERT OR REPLACE INTO api_ratings BY NAME SELECT * FROM new_api_ratings")
    finally:
        con.unregister("new_api_ratings")
    return len(df)


def planned_calls(seasons: list[int]) -> int:
    """API calls a backfill needs, before any window splitting (+1 teams call per season)."""
    return sum(len(list(windows(*season_window(s)))) + 1 for s in seasons)
