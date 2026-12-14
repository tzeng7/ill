"""Player box scores and availability flags.

The data API has no injury reports, and ESPN's college feeds carry none either
(checked Dec 2026: 59 power-conference rosters, 907 players, zero injury
entries). Availability is therefore inferred from box scores: a player who
does not play is absent from that game's box score.

A rotation player (at least ROTATION_MIN minutes per game played, in at least
MIN_GAMES games) is flagged when:

    out            missed the team's last 2 or more games in a row
    missed last    missed the team's most recent game
    minutes down   played each of the last 3 games, but averaged under half
                   his usual minutes in them

The box score cannot say why (injury, illness, suspension, coach's decision,
transfer). `minute_share` is the share of available minutes the player has
played across all of the team's games (like KenPom's %Min: 0.75 = 75% of the
minutes one player could have played): a rough measure of how much the
absence matters.
"""

from __future__ import annotations

import json
from datetime import date, timedelta

import duckdb
import pandas as pd

from . import ingest

WINDOW_DAYS = 7          # ~650 team-games per week, well under ingest.ROW_GUARD
ROTATION_MIN = 15.0
MIN_GAMES = 3
MINUTES_DOWN_RATIO = 0.5


def _rows(p: dict) -> list[dict]:
    out = []
    for pl in p.get("players") or []:
        out.append({
            "game_id": p["gameId"], "team_id": p["teamId"], "athlete_id": pl["athleteId"],
            "season": p["season"], "start_date": p["startDate"], "team": p["team"],
            "opponent_id": p.get("opponentId"), "game_minutes": p.get("gameMinutes"),
            "name": pl.get("name"),
            "athlete_source_id": pl.get("athleteSourceId"), "position": pl.get("position"),
            "starter": bool(pl.get("starter")), "minutes": pl.get("minutes"),
            "points": pl.get("points"), "usage": pl.get("usage"),
            "offensive_rating": pl.get("offensiveRating"),
            "payload": json.dumps(pl, default=str),
        })
    return out


def store(con: duckdb.DuckDBPyConnection, payloads: list[dict]) -> int:
    """Upsert player rows. A game's rows are replaced as a set, so a corrected box
    score that drops a player also drops the stale row."""
    rows = [r for p in payloads for r in _rows(p)]
    if not rows:
        return 0
    df = pd.DataFrame(rows)
    df["start_date"] = pd.to_datetime(df["start_date"], utc=True).dt.tz_localize(None)
    keys = df[["game_id", "team_id"]].drop_duplicates()
    con.register("new_players", df)
    con.register("new_keys", keys)
    try:
        con.execute("BEGIN")
        con.execute("DELETE FROM player_games WHERE (game_id, team_id) IN (SELECT game_id, team_id FROM new_keys)")
        con.execute("INSERT INTO player_games BY NAME SELECT * REPLACE (payload::JSON AS payload) FROM new_players")
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise
    finally:
        con.unregister("new_players")
        con.unregister("new_keys")
    return len(df)


def fetch(api, con: duckdb.DuckDBPyConnection, start: date, end: date) -> int:
    """Fetch player box scores for games from start to end (inclusive), in weekly windows."""
    n = 0
    d = start
    while d <= end:
        hi = min(d + timedelta(days=WINDOW_DAYS - 1), end)
        payloads = [ingest._as_dict(x) for x in api.get_game_players(ingest._utc(d), ingest._utc(hi + timedelta(days=1)))]
        ingest.log_call(con, "games/players", {"start": str(d), "end": str(hi)}, len(payloads))
        if len(payloads) >= ingest.ROW_GUARD:
            raise RuntimeError(f"{len(payloads)} rows in one window: lower players.WINDOW_DAYS")
        n += store(con, payloads)
        d = hi + timedelta(days=1)
    return n


def planned_calls(start: date, end: date) -> int:
    return max(0, ((end - start).days // WINDOW_DAYS) + 1)


def availability(con: duckdb.DuckDBPyConnection, season: int, as_of: date | None = None) -> pd.DataFrame:
    """Flagged rotation players for every team, one row per player.

    Columns: team_id, team, name, athlete_id, status, missed, avg_min, recent_min,
    minute_share, games_played, team_games, last_played, last_team_game.
    """
    q = "SELECT * EXCLUDE (payload) FROM player_games WHERE season = ?"
    params: list = [season]
    if as_of is not None:
        q += " AND start_date::DATE <= ?"
        params.append(as_of)
    df = con.execute(q, params).df()
    cols = ["team_id", "team", "name", "athlete_id", "status", "missed", "avg_min", "recent_min",
            "minute_share", "games_played", "team_games", "last_played", "last_team_game"]
    if df.empty:
        return pd.DataFrame(columns=cols)
    out = []
    for tid, g in df.groupby("team_id"):
        games = g[["game_id", "start_date", "game_minutes"]].drop_duplicates("game_id").sort_values("start_date")
        order = {gid: i for i, gid in enumerate(games["game_id"])}
        n = len(order)
        available = games["game_minutes"].fillna(40.0).sum()      # minutes one player could have played
        last3 = set(list(order)[-3:])
        for aid, p in g.groupby("athlete_id"):
            gp = len(p)
            avg = p["minutes"].mean()
            if gp < MIN_GAMES or avg < ROTATION_MIN:
                continue
            last_idx = max(order[x] for x in p["game_id"])
            missed = n - 1 - last_idx
            recent = p[p["game_id"].isin(last3)]
            recent_min = recent["minutes"].mean() if len(recent) else 0.0
            if missed >= 2:
                status = "out"
            elif missed == 1:
                status = "missed last"
            elif len(recent) == min(3, n) and recent_min < MINUTES_DOWN_RATIO * avg:
                status = "minutes down"
            else:
                continue
            out.append({
                "team_id": int(tid), "team": g["team"].iloc[-1], "name": p["name"].iloc[-1],
                "athlete_id": int(aid), "status": status, "missed": int(missed),
                "avg_min": round(float(avg), 1), "recent_min": round(float(recent_min), 1),
                "minute_share": round(float(p["minutes"].sum() / available), 3),
                "games_played": gp, "team_games": n,
                "last_played": p["start_date"].max().date(),
                "last_team_game": games["start_date"].iloc[-1].date(),
            })
    r = pd.DataFrame(out, columns=cols)
    return r.sort_values(["team", "minute_share"], ascending=[True, False]).reset_index(drop=True)
