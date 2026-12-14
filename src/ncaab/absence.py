"""How much a team's margin drops when rotation players are missing.

The ratings learn from games, so they already contain each team's injuries up
to the fit date. What they miss is a NEW absence in the game being predicted.
This module measures that effect on past games, walk-forward:

1. For each game day D, refit the ratings on games before D.
2. Each team's rotation before D: players averaging ROTATION_MPG+ minutes over
   at least MIN_GAMES of the team's games. A player's minute share = his
   minutes / the team's total game minutes (a 40-minute starter = 1.0 of one
   seat; five seats sum to 5.0).
3. missing share = sum of the minute shares of rotation players absent from
   the team's box score on D.
4. residual = actual margin - predicted margin. Fit
       residual = -k * (missing_a - missing_b)    (least squares, no intercept)
   k = points of margin lost per 1.0 of missing minute share.

`measure` returns k, its standard error, and the out-of-sample gain from using
it (a two-fold check: k fitted on one half of the game days, scored on the other).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import duckdb
import numpy as np
import pandas as pd

from . import ratings
from .backtest import predict_games

ROTATION_MPG = 15.0
MIN_GAMES = 3


@dataclass
class Result:
    k: float                 # points of margin per 1.0 missing minute share
    se: float
    n_games: int             # team-games scored
    n_with_absence: int      # team-games where either side missed someone
    rmse_base: float         # prediction error on games with an absence, model alone
    rmse_adjusted: float     # same games, with the adjustment (out of sample)


def missing_shares(con: duckdb.DuckDBPyConnection, season: int, day: date) -> pd.DataFrame:
    """Per (game_id, team_id) on `day`: minute share of rotation players absent from the box score."""
    return con.execute("""
        WITH hist AS (
            SELECT p.team_id, p.athlete_id, sum(p.minutes) AS mins
            FROM player_games p
            WHERE p.season = ? AND p.start_date < ?::DATE AND p.minutes > 0
            GROUP BY 1, 2),
        team_hist AS (
            SELECT team_id, count(*) AS n, sum(coalesce(game_minutes, 40)) AS gmins
            FROM (SELECT DISTINCT game_id, team_id, game_minutes FROM player_games
                  WHERE season = ? AND start_date < ?::DATE) GROUP BY 1),
        rot AS (
            SELECT h.team_id, h.athlete_id, h.mins / t.gmins AS share
            FROM hist h JOIN team_hist t USING (team_id)
            WHERE t.n >= ? AND h.mins / t.n >= ?),
        today AS (
            SELECT DISTINCT game_id, team_id FROM player_games
            WHERE season = ? AND start_date >= ?::DATE AND start_date < ?::DATE + 1),
        played AS (
            SELECT DISTINCT game_id, team_id, athlete_id FROM player_games
            WHERE season = ? AND start_date >= ?::DATE AND start_date < ?::DATE + 1 AND minutes > 0)
        SELECT d.game_id, d.team_id, coalesce(sum(r.share) FILTER (WHERE pl.athlete_id IS NULL), 0) AS missing
        FROM today d
        JOIN rot r ON r.team_id = d.team_id
        LEFT JOIN played pl ON pl.game_id = d.game_id AND pl.team_id = d.team_id AND pl.athlete_id = r.athlete_id
        GROUP BY 1, 2
    """, [season, day, season, day, MIN_GAMES, ROTATION_MPG, season, day, day, season, day, day]).df()


def residuals(con: duckdb.DuckDBPyConnection, season: int, start: date, end: date) -> pd.DataFrame:
    """One row per team-game in [start, end]: residual and both sides' missing share."""
    games = con.execute("SELECT * FROM d1_team_games WHERE season = ? AND start_date >= ?::DATE "
                        "AND start_date < ?::DATE + 1", [season, start, end]).df()
    out = []
    for day in sorted(games["start_date"].dt.date.unique()):
        g = games[games["start_date"].dt.date == day].reset_index(drop=True)
        f = ratings.fit(con, season, as_of=day - timedelta(days=1))
        p = predict_games(f, g)
        keep = g["team_id"].isin(f.ratings["team_id"]) & g["opponent_id"].isin(f.ratings["team_id"])
        p["game_id"] = g.loc[keep, "game_id"].to_numpy()
        p["team_id"] = g.loc[keep, "team_id"].to_numpy()
        p["opponent_id"] = g.loc[keep, "opponent_id"].to_numpy()
        m = missing_shares(con, season, day)
        p = p.merge(m, on=["game_id", "team_id"], how="inner")
        p = p.merge(m.rename(columns={"team_id": "opponent_id", "missing": "opp_missing"}),
                    on=["game_id", "opponent_id"], how="inner")
        out.append(p)
    r = pd.concat(out, ignore_index=True)
    r["resid"] = r["margin"] - r["pred_margin"]
    r["diff"] = r["missing"] - r["opp_missing"]
    return r


def fit_k(r: pd.DataFrame) -> tuple[float, float]:
    """Least squares resid = -k * diff, with each game counted once (team_id < opponent_id)."""
    one = r[r["team_id"] < r["opponent_id"]]
    x, y = one["diff"].to_numpy(), one["resid"].to_numpy()
    if (x ** 2).sum() == 0:
        return 0.0, float("inf")
    k = -(x @ y) / (x @ x)
    se = np.sqrt(((y + k * x) ** 2).sum() / (len(x) - 1) / (x @ x))
    return float(k), float(se)


def measure(con: duckdb.DuckDBPyConnection, season: int, start: date, end: date) -> Result:
    r = residuals(con, season, start, end)
    k, se = fit_k(r)
    one = r[r["team_id"] < r["opponent_id"]].copy()
    days = sorted(one["date"].unique())
    one["fold"] = one["date"].map({d: i % 2 for i, d in enumerate(days)})
    adj = np.empty(len(one))
    for f in (0, 1):
        kf, _ = fit_k(r[r["date"].map({d: i % 2 for i, d in enumerate(days)}) != f])
        sel = (one["fold"] == f).to_numpy()
        adj[sel] = one.loc[sel, "resid"].to_numpy() + kf * one.loc[sel, "diff"].to_numpy()
    hit = (one["diff"] != 0).to_numpy()
    return Result(k, se, len(one), int(hit.sum()),
                  float(np.sqrt((one["resid"].to_numpy()[hit] ** 2).mean())),
                  float(np.sqrt((adj[hit] ** 2).mean())))
