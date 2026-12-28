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
import numpy as np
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
    # A few API box scores list a player under both teams. Keep the row with more minutes, else the first.
    df = (df.sort_values("minutes", ascending=False, kind="stable", na_position="last")
            .drop_duplicates(["game_id", "athlete_id"]).sort_index())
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


# --- Player cards: season line, last season, specialties ------------------------

CARD_MIN_GAMES = 3
CARD_MIN_MPG = 10.0       # rotation players, including specialists off the bench
PCTILE_MIN_MINUTES = 60   # minutes this season before a player enters the percentile pool
SPECIALTY_PCTILE = 85     # top 15% of D1 rotation players = a specialty tag
SHOOT_GAP = 0.07           # 3P% this season at least this far from last season...
SHOOT_PRIOR_3PA = 60       # ...on at least this many attempts last season
SHOOT_NOW_3PA = 12
SLOW_START_MIN_PCT = 0.33  # bounce-back calls only for real shooters
HOT_MIN_PCT = 0.38         # cool-off calls only for genuinely hot shooting
# Tested on 2026-27 (Nov vs Dec 1-14), players with 60+ attempts last season:
#   cold starters (121): 25.7% in Nov -> 37.1% in Dec; last season 38.1%
#   hot starters  (123): 45.3% in Nov -> 35.5% in Dec; last season 32.7%
# Within 2025-26, early 3P% (40+ attempts) predicted the rest of the season with slope 0.08.
# Team level, 2024-25 and 2025-26: opponents' 3P% against a team carried from Nov-Dec to
# Jan-Mar with correlation 0.08-0.09 (its own 3P%: 0.25-0.29).
# Best guess from here: pool both seasons with SHRINK_ATTEMPTS league-average attempts.
# 2026-27 Dec error: 0.117 (k 200-400 all within 0.0003), last season alone 0.123, this season
# alone 0.141; binomial noise alone 0.110, so single-player December results are mostly noise.
# On average hot starters kept 16% of the gain, cold starters 12% of the drop. Hot starters whose
# FT% also rose 5+ points shot 37.8% in Dec vs 33.8% for the rest (48 vs 63 players, ~1.7 SE).
SHRINK_ATTEMPTS = 300
FT_SIGNAL = 0.05
TEAM_LUCK_SLOPE = 0.08

# key, label, per-40 column ranked (None = special), per-game text
SPECIALTIES = [
    ("scorer", "Scorer", "ppg", lambda p: f"{p['ppg']:.1f} ppg"),
    ("shooter", "Shooter", "fg3m40", lambda p: f"{p['fg3m']:.1f} threes a game, {p['fg3_pct_blend']:.0%} over two seasons"),
    ("line", "Gets to the line", "fta40", lambda p: f"{p['fta']:.1f} free throws a game"),
    ("inside", "Inside scorer", "fg2m40", lambda p: f"{p['fg2m']:.1f} twos a game at {p['fg2_pct']:.0%}"),
    ("playmaker", "Playmaker", "ast40", lambda p: f"{p['apg']:.1f} assists a game"),
    ("oreb", "Offensive rebounder", "oreb40", lambda p: f"{p['orpg']:.1f} offensive boards a game"),
    ("dreb", "Defensive rebounder", "dreb40", lambda p: f"{p['drpg']:.1f} defensive boards a game"),
    ("steals", "Ball hawk", "stl40", lambda p: f"{p['spg']:.1f} steals a game"),
    ("blocks", "Rim protector", "blk40", lambda p: f"{p['bpg']:.1f} blocks a game"),
]

# How much of an opponent's tilt shows up in a player's own numbers (walk-forward test,
# 2025-26 Jan-Apr and 2026-27 Dec, 27,028 player-games each; +-2 SE): a team that allows
# 20% more threes per possession than average adds about 0.62 x 20% = 12% to a shooter's attempts.
PASS_THROUGH = {"fg3a": 0.62, "fta": 0.57, "fg2a": 0.68, "ast": 0.67,     # each +-0.04 to 0.06
                "oreb": 0.40, "dreb": 0.83, "stl": 0.40, "blk": 0.27}    # each +-0.07 to 0.11

# The opponent's allowed rate, from its games: (numerator, denominator) on its team-game rows.
ALLOWED = {"fg3a": ("opp_fg3a", "poss"), "fta": ("opp_fta", "poss"), "fg2a": ("opp_fga - opp_fg3a", "poss"),
           "ast": ("opp_ast", "poss"), "oreb": ("opp_oreb", "opp_oreb + dreb"),
           "dreb": ("opp_dreb", "oreb + opp_dreb"), "stl": ("opp_stl", "poss"), "blk": ("opp_blk", "fga - fg3a")}


def team_luck(con: duckdb.DuckDBPyConnection, season: int, as_of: date) -> dict[int, dict]:
    """Opponents' 3P% against each team vs the D1 average. lucky_pts = points per game the
    defense has gained from it (negative = lost), after the small share that carries over."""
    df = con.execute("SELECT team_id, count(*) AS g, sum(opp_fg3m) AS m, sum(opp_fg3a) AS a FROM d1_team_games "
                     "WHERE season = ? AND start_date::DATE <= ? GROUP BY 1", [season, as_of]).df().set_index("team_id")
    avg = df.m.sum() / df.a.sum()
    out = {}
    for t, r in df.iterrows():
        pct = r.m / r.a if r.a else avg
        out[int(t)] = {"opp_fg3_pct": round(float(pct), 3), "d1_fg3_pct": round(float(avg), 3), "games": int(r.g),
                       "lucky_pts": round(float((avg - pct) * (1 - TEAM_LUCK_SLOPE) * r.a / r.g * 3), 1)}
    return out


def allowed(con: duckdb.DuckDBPyConnection, season: int, as_of: date) -> dict[int, dict]:
    """Per team: what it gives up to opponents, as a ratio to the D1 average, and its
    D1 rank (1 = gives up the most). Raw season-to-date rates, not opponent-adjusted."""
    cols = ", ".join(f"sum({n}) AS n_{k}, sum({d}) AS d_{k}" for k, (n, d) in ALLOWED.items())
    df = con.execute(f"SELECT team_id, {cols} FROM d1_team_games WHERE season = ? AND start_date::DATE <= ? "
                     "GROUP BY team_id", [season, as_of]).df().set_index("team_id")
    out: dict[int, dict] = {int(t): {} for t in df.index}
    for k in ALLOWED:
        f = (df[f"n_{k}"] / df[f"d_{k}"]) / (df[f"n_{k}"].sum() / df[f"d_{k}"].sum())
        rank = f.rank(ascending=False, method="min")
        for t in df.index:
            out[int(t)][k] = {"f": round(float(f[t]), 3), "rank": int(rank[t])}
    return out


_J = lambda path: f"coalesce(json_extract(payload, '$.{path}')::DOUBLE, 0)"


def _season_lines(con: duckdb.DuckDBPyConnection, season: int, as_of: date | None) -> pd.DataFrame:
    """Per-player totals for a season (through as_of), one row per player and team."""
    q = f"""
        WITH g AS (
            SELECT *, row_number() OVER (PARTITION BY team_id, athlete_id ORDER BY start_date DESC) AS rn
            FROM player_games WHERE season = ? {"AND start_date::DATE <= ?" if as_of else ""} AND minutes > 0)
        SELECT team_id, athlete_id, arg_max(name, start_date) AS name, arg_max(position, start_date) AS pos,
               arg_max(team, start_date) AS team,
               count(*) AS gp, sum(minutes) AS min_tot, avg(points) AS ppg, stddev_samp(points) AS pts_sd,
               avg(points) FILTER (WHERE rn <= 5) AS last5_ppg, avg({_J('gameScore')}) AS gmsc,
               sum(points) AS pts, sum({_J('threePointFieldGoals.made')}) AS fg3m_tot,
               sum({_J('threePointFieldGoals.attempted')}) AS fg3a_tot,
               sum({_J('twoPointFieldGoals.made')}) AS fg2m_tot, sum({_J('twoPointFieldGoals.attempted')}) AS fg2a_tot,
               sum({_J('freeThrows.attempted')}) AS fta_tot, sum({_J('freeThrows.made')}) AS ftm_tot,
               sum({_J('rebounds.offensive')}) AS oreb_tot,
               sum({_J('rebounds.defensive')}) AS dreb_tot, sum({_J('assists')}) AS ast_tot,
               sum({_J('steals')}) AS stl_tot, sum({_J('blocks')}) AS blk_tot, sum({_J('turnovers')}) AS tov_tot
        FROM g GROUP BY team_id, athlete_id
    """
    return con.execute(q, [season, as_of] if as_of else [season]).df()


def cards(con: duckdb.DuckDBPyConnection, season: int, as_of: date) -> dict[int, list[dict]]:
    """Rotation players per team, best average Game Score first: season line, last 5,
    last season (any team), and specialty percentiles vs D1 rotation players."""
    cur = _season_lines(con, season, as_of)
    prev = _season_lines(con, season - 1, None).groupby("athlete_id").agg(
        prev_team=("team", "last"), prev_gp=("gp", "sum"), prev_pts=("pts", "sum"),
        prev_fg3m=("fg3m_tot", "sum"), prev_fg3a=("fg3a_tot", "sum"),
        prev_ftm=("ftm_tot", "sum"), prev_fta=("fta_tot", "sum"))
    df = cur.merge(prev, left_on="athlete_id", right_index=True, how="left")
    gp, mins = df["gp"], df["min_tot"].where(df["min_tot"] > 0)
    for k, tot in (("fg3m", "fg3m_tot"), ("fg3a", "fg3a_tot"), ("fg2m", "fg2m_tot"), ("fg2a", "fg2a_tot"), ("fta", "fta_tot"),
                   ("orpg", "oreb_tot"), ("drpg", "dreb_tot"), ("apg", "ast_tot"), ("spg", "stl_tot"),
                   ("bpg", "blk_tot"), ("tpg", "tov_tot")):
        df[k] = df[tot] / gp
    df["mpg"] = df["min_tot"] / gp
    df["rpg"] = df["orpg"] + df["drpg"]
    for k, tot in (("fg3m40", "fg3m_tot"), ("fta40", "fta_tot"), ("fg2m40", "fg2m_tot"), ("ast40", "ast_tot"),
                   ("oreb40", "oreb_tot"), ("dreb40", "dreb_tot"), ("stl40", "stl_tot"), ("blk40", "blk_tot")):
        df[k] = df[tot] / mins * 40
    df["fg3_pct"] = df["fg3m_tot"] / df["fg3a_tot"].where(df["fg3a_tot"] > 0)
    df["fg2_pct"] = df["fg2m_tot"] / df["fg2a_tot"].where(df["fg2a_tot"] > 0)
    a3 = df["fg3a_tot"] + df["prev_fg3a"].fillna(0)
    df["fg3_pct_blend"] = (df["fg3m_tot"] + df["prev_fg3m"].fillna(0)) / a3.where(a3 > 0)
    shots = df["fg2a_tot"] + df["fg3a_tot"] + 0.44 * df["fta_tot"]
    df["ts_pct"] = df["pts"] / (2 * shots.where(shots > 0))
    df["prev_fg3_pct"] = df["prev_fg3m"] / df["prev_fg3a"].where(df["prev_fg3a"] > 0)
    df["prev_ppg"] = df["prev_pts"] / df["prev_gp"]

    d1 = {r[0] for r in con.execute("SELECT DISTINCT team_id FROM d1_team_games WHERE season = ?", [season]).fetchall()}
    lg3 = df.loc[df["team_id"].isin(d1), ["fg3m_tot", "fg3a_tot"]].sum()
    avg3 = lg3["fg3m_tot"] / lg3["fg3a_tot"] if lg3["fg3a_tot"] else 0.33
    df["fg3_est"] = ((df["fg3m_tot"] + df["prev_fg3m"].fillna(0) + SHRINK_ATTEMPTS * avg3)
                     / (df["fg3a_tot"] + df["prev_fg3a"].fillna(0) + SHRINK_ATTEMPTS))
    df["ft_pct"] = df["ftm_tot"] / df["fta_tot"].where(df["fta_tot"] >= 10)
    df["prev_ft_pct"] = df["prev_ftm"] / df["prev_fta"].where(df["prev_fta"] >= 20)
    rot = (df["gp"] >= CARD_MIN_GAMES) & (df["mpg"] >= CARD_MIN_MPG) & df["team_id"].isin(d1)
    pool = rot & (df["min_tot"] >= PCTILE_MIN_MINUTES)
    for key, _, col, _ in SPECIALTIES:
        ref = np.sort(df.loc[pool, col].dropna().to_numpy())
        pct = np.searchsorted(ref, df[col].fillna(-1).to_numpy(), side="right") / max(len(ref), 1) * 100
        if key == "shooter":           # volume counts only with accuracy, judged over two seasons
            ok = (df["fg3_pct_blend"] >= 0.34) & (a3 >= 25)
            pct = np.where(ok, pct, np.minimum(pct, 50))
        df[f"pct_{key}"] = np.where(df["min_tot"] >= PCTILE_MIN_MINUTES, np.round(pct), np.nan)

    out: dict[int, list[dict]] = {}
    num = lambda x, d=1: None if pd.isna(x) else round(float(x), d)
    for tid, grp in df[rot].sort_values("gmsc", ascending=False).groupby("team_id", sort=False):
        rows = []
        for p in grp.to_dict("records"):
            spec = [{"key": k, "label": lab, "pctile": int(p[f"pct_{k}"]), "text": text(p)}
                    for k, lab, _, text in SPECIALTIES if pd.notna(p[f"pct_{k}"])]
            spec.sort(key=lambda x: -x["pctile"])
            regression = None
            if (pd.notna(p["prev_fg3_pct"]) and pd.notna(p["fg3_pct"]) and p["prev_fg3a"] >= SHOOT_PRIOR_3PA
                    and p["fg3a_tot"] >= SHOOT_NOW_3PA):
                gap = p["fg3_pct"] - p["prev_fg3_pct"]
                base = (f"{p['fg3_pct']:.0%} from three on {int(p['fg3a_tot'])} attempts, "
                        f"{p['prev_fg3_pct']:.0%} last season on {int(p['prev_fg3a'])}. Best guess from here: {p['fg3_est']:.0%}.")
                ft_up = bool(pd.notna(p["ft_pct"]) and pd.notna(p["prev_ft_pct"])
                             and p["ft_pct"] - p["prev_ft_pct"] >= FT_SIGNAL)
                if gap <= -SHOOT_GAP and p["prev_fg3_pct"] >= SLOW_START_MIN_PCT:
                    regression = {"dir": "up", "gap": round(float(gap), 3), "est": round(float(p["fg3_est"]), 3),
                                  "label": "Cold start", "text": base}
                elif gap >= SHOOT_GAP and p["fg3_pct"] >= HOT_MIN_PCT:
                    text = base + (f" Free-throw shooting is up too ({p['prev_ft_pct']:.0%} to {p['ft_pct']:.0%}): "
                                   "hot starters with that sign kept more of the gain in tests, which the best guess leaves out." if ft_up else "")
                    regression = {"dir": "down", "gap": round(float(gap), 3), "est": round(float(p["fg3_est"]), 3),
                                  "label": "Hot start", "text": text, "ft_up": ft_up}
            rows.append({
                "athlete_id": int(p["athlete_id"]), "name": p["name"], "pos": p["pos"] or "", "gp": int(p["gp"]),
                **{k: num(p[k]) for k in ("mpg", "ppg", "rpg", "orpg", "drpg", "apg", "spg", "bpg", "tpg", "fg3m",
                                          "fg3a", "fg2a", "fta", "gmsc", "last5_ppg", "pts_sd", "prev_ppg")},
                **{k: num(p[k], 3) for k in ("fg3_pct", "fg3_pct_blend", "ts_pct", "prev_fg3_pct")},
                "prev_team": None if pd.isna(p["prev_team"]) else p["prev_team"],
                "specialties": spec, "tags": [s["label"] for s in spec if s["pctile"] >= SPECIALTY_PCTILE][:3],
                "regression": regression,
            })
        out[int(tid)] = rows
    return out
