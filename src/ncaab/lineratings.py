"""Team ratings fitted to closing betting lines, and the blend with the stats model.

Each team gets one number, in points, such that a game's line is about
    home margin = r_home - r_away + hca   (no hca at a neutral site)
fitted by ridge regression on the consensus closing spreads of games played
so far (ncaab.lines), shrunk toward last season's final line ratings * REGRESS,
with older games down-weighted (half-life HALF_LIFE days).

Projections average this margin with the stats model's (50/50). Tested on
2025-26 with settings tuned on 2023-24 only (README, "Line-fitted ratings"):
next-day margin error 11.37 points for the average vs 11.51 for the stats
model and 11.45 for line ratings alone; the closing line itself was 11.23.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date

import duckdb
import numpy as np
import pandas as pd

LAM = 0.25          # ridge penalty, in game-weights (lines are precise, so it is small)
HALF_LIFE = 90      # days
REGRESS = 0.9       # share of last season's final rating carried into the new season
WEIGHT = 0.5        # weight of the line ratings in the blended margin
BLEND_SD = 10.7     # win probability = Phi(blended margin / BLEND_SD); best log loss on 2023-24


@dataclass
class LineFit:
    season: int
    as_of: date
    ratings: pd.Series      # team_id -> points vs an average team, neutral site
    hca: float              # home edge, points
    n_games: int


def games(con: duckdb.DuckDBPyConnection, season: int, as_of: date | None = None) -> pd.DataFrame:
    """Played D1 games with a closing spread, from the home side."""
    q = """
        SELECT l.game_id, l.home_team_id, l.away_team_id, g.start_date::DATE AS date,
               g.neutral_site, -avg(l.spread) AS line
        FROM lines l
        JOIN d1_team_games g ON g.game_id = l.game_id AND g.team_id = l.home_team_id
        WHERE l.season = ? AND l.spread IS NOT NULL AND l.away_team_id = g.opponent_id
    """
    params: list = [season]
    if as_of is not None:
        q += " AND g.start_date::DATE <= ?"
        params.append(as_of)
    q += " GROUP BY ALL"
    return con.execute(q, params).df()


def solve(df: pd.DataFrame, as_of: date, prior: pd.Series, lam: float = LAM,
          half_life: float | None = HALF_LIFE) -> tuple[pd.Series, float]:
    """Ratings for every team in `df` or `prior`, and the home edge."""
    teams = np.unique(np.r_[df["home_team_id"], df["away_team_id"], prior.index.to_numpy()]).astype(int)
    k = len(teams)
    p = prior.reindex(teams).fillna(0.0).to_numpy()
    if df.empty:
        return pd.Series(p, index=teams), 0.0
    idx = {t: i for i, t in enumerate(teams)}
    hi = df["home_team_id"].map(idx).to_numpy()
    ai = df["away_team_id"].map(idx).to_numpy()
    site = (~df["neutral_site"].astype(bool)).to_numpy(dtype=float)
    age = (pd.Timestamp(as_of) - pd.to_datetime(df["date"])).dt.days.to_numpy()
    w = 0.5 ** (age / half_life) if half_life else np.ones(len(df))
    y = df["line"].to_numpy() - (p[hi] - p[ai])
    A = np.zeros((k + 1, k + 1))
    b = np.zeros(k + 1)
    np.add.at(A, (hi, hi), w); np.add.at(A, (ai, ai), w)
    np.add.at(A, (hi, ai), -w); np.add.at(A, (ai, hi), -w)
    np.add.at(A, (hi, k), w * site); np.add.at(A, (ai, k), -w * site)
    A[k, :k] = A[:k, k]
    A[k, k] = (w * site).sum() + 1e-6
    np.add.at(b, hi, w * y); np.add.at(b, ai, -w * y)
    b[k] = (w * site * y).sum()
    A[np.arange(k), np.arange(k)] += lam
    x = np.linalg.solve(A, b)
    return pd.Series(p + x[:k], index=teams), float(x[k])


def prior(con: duckdb.DuckDBPyConnection, season: int) -> pd.Series:
    """Last season's final line ratings * REGRESS (empty when its lines are not stored)."""
    last = games(con, season - 1)
    if last.empty:
        return pd.Series(dtype=float)
    r, _ = solve(last, max(last["date"]), pd.Series(dtype=float))
    return r * REGRESS


def fit(con: duckdb.DuckDBPyConnection, season: int, as_of: date,
        start: pd.Series | None = None) -> LineFit | None:
    """Line ratings from games through `as_of`. None when no lines are stored at all."""
    df = games(con, season, as_of)
    p = prior(con, season) if start is None else start
    if df.empty and p.empty:
        return None
    r, hca = solve(df, as_of, p)
    return LineFit(season, as_of, r, hca, len(df))


def line_margin(lf: LineFit | None, home_id: int, away_id: int, neutral: bool) -> float | None:
    if lf is None or home_id not in lf.ratings.index or away_id not in lf.ratings.index:
        return None
    return float(lf.ratings[home_id] - lf.ratings[away_id] + (0.0 if neutral else lf.hca))


def blend(stats_margin: float, line: float | None) -> float:
    return stats_margin if line is None else (1 - WEIGHT) * stats_margin + WEIGHT * line


def win_prob(margin: float, sd: float = BLEND_SD) -> float:
    return 0.5 * math.erfc(-margin / sd / math.sqrt(2))
