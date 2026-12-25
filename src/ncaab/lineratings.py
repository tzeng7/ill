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

Totals work the same way, fitted to the closing over/under:
    total = mu + t_home + t_away
with ridge TOT_LAM toward last season's final total ratings * TOT_REGRESS and a
TOT_HALF_LIFE-day half-life. Projections average this total with the stats
model's (50/50). Tuned on 2022-23 and 2023-24, scored once on later seasons
(each game predicted from lines before its day): total error 2024-25 16.67 ->
16.60, 2025-26 17.34 -> 17.23, 2026-27 to Dec 14 17.30 -> 17.09 (2-3 standard
errors each). The closing total was 16.27, 16.94 and 16.71.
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

# Swapped lines. At a neutral site "home" is arbitrary, and some stored spreads have the two
# teams the wrong way round. See `repair`.
SWAP_GAP = 7.0        # points from what the other lines imply, to call a lone line swapped
SWAP_GAP_CONFLICT = 2.0   # the same, when sportsbooks (or a book's own moneyline) contradict each other
SWAP_GAP_HOME = 15.0  # at a true home site, where a swap is rare: only when it is unmistakable
CONFLICT = 5.0        # books on opposite sides, this far apart, contradict each other

TOT_LAM = 1.0         # ridge penalty for total ratings; 0.25-1 all within 0.002 points
TOT_MU_LAM = 2.0      # weak pull of the league-average total toward last season's
TOT_HALF_LIFE = 45    # days; 45 beat 90 days and no decay by 0.005-0.010 points
TOT_REGRESS = 0.5     # share of last season's final total rating carried over (0.9 within 0.002)
TOT_WEIGHT = 0.5      # weight of the line total in the blended total


@dataclass
class LineFit:
    season: int
    as_of: date
    ratings: pd.Series      # team_id -> points vs an average team, neutral site
    hca: float              # home edge, points
    n_games: int
    tot: pd.Series | None = None    # team_id -> points added to a game's total
    tot_mu: float | None = None     # total of a game between two average teams


def repair(con: duckdb.DuckDBPyConnection, season: int, as_of: date | None = None,
           prior: pd.Series | None = None) -> pd.DataFrame:
    """Closing spreads by sportsbook, from the home side, with swapped ones turned around.

    A line is called swapped when it is far from the margin the other
    lines imply for these two teams (line ratings fitted to all of them) and the same
    number for the other team is less than half as far. Only lines are used: no final
    scores and no stats model, so grading against repaired lines stays fair. "Far" is
    much farther at a true home site than at a neutral one. With `as_of`, nothing after
    that day is used.

    Columns: game_id, provider, home_team_id, away_team_id, date, neutral_site,
    line, line_open (both + = home favored), swapped, swapped_open.
    """
    q = """
        SELECT l.game_id, l.provider, l.home_team_id, l.away_team_id, g.start_date::DATE AS date,
               g.neutral_site, -l.spread AS line, -l.spread_open AS line_open,
               l.away_moneyline - l.home_moneyline AS ml
        FROM lines l
        JOIN d1_team_games g ON g.game_id = l.game_id AND g.team_id = l.home_team_id
        WHERE l.season = ? AND l.spread IS NOT NULL AND l.away_team_id = g.opponent_id
    """
    params: list = [season]
    if as_of is not None:
        q += " AND g.start_date::DATE <= ?"
        params.append(as_of)
    b = con.execute(q + " ORDER BY l.game_id, l.provider", params).df()
    b["swapped"] = b["swapped_open"] = False
    neutral = b["neutral_site"].astype(bool).to_numpy()
    if b.empty:
        return b
    raw = b["line"].to_numpy(dtype=float)
    by_game = b.groupby("game_id")["line"]
    lo, hi = by_game.transform("min").to_numpy(), by_game.transform("max").to_numpy()
    ml = b["ml"].fillna(0).to_numpy()
    conflict = ((lo * hi < 0) & (hi - lo >= CONFLICT)) | ((ml * raw < 0) & (np.abs(raw) >= 3))
    need = np.where(~neutral, SWAP_GAP_HOME, np.where(conflict, SWAP_GAP_CONFLICT, SWAP_GAP))
    p = pd.Series(dtype=float) if prior is None else prior
    swap = np.zeros(len(b), dtype=bool)
    for _ in range(5):                       # the first fits still contain the swapped lines
        r, hca = solve(_by_game(b), b["date"].max(), p, half_life=None)
        implied = (r.reindex(b["home_team_id"]).to_numpy() - r.reindex(b["away_team_id"]).to_numpy()
                   + np.where(neutral, 0.0, hca))
        off, off_flipped = np.abs(raw - implied), np.abs(-raw - implied)
        new = (off >= need) & (off_flipped < off / 2)
        b["line"] = np.where(new, -raw, raw)
        if (new == swap).all():
            break
        swap = new
    b["swapped"] = new
    # The opener can be swapped when the close is not, and the reverse: match it to the repaired close.
    op, close = b["line_open"].to_numpy(dtype=float), b["line"].to_numpy()
    b["swapped_open"] = (np.abs(op - close) >= np.where(neutral, CONFLICT, SWAP_GAP_HOME)) & (np.abs(-op - close) < np.abs(op - close) / 2)
    b["line_open"] = np.where(b["swapped_open"], -op, op)
    return b


def _by_game(b: pd.DataFrame) -> pd.DataFrame:
    """One row per game: the mean line across sportsbooks."""
    return b.groupby(["game_id", "home_team_id", "away_team_id", "date", "neutral_site"],
                     as_index=False)["line"].mean()


def games(con: duckdb.DuckDBPyConnection, season: int, as_of: date | None = None,
          prior: pd.Series | None = None) -> pd.DataFrame:
    """Played D1 games with a closing spread, from the home side, swapped lines repaired."""
    return _by_game(repair(con, season, as_of, prior))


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
    p = prior(con, season) if start is None else start
    df = games(con, season, as_of, p)
    if df.empty and p.empty:
        return None
    r, hca = solve(df, as_of, p)
    tf = fit_totals(con, season, as_of)
    return LineFit(season, as_of, r, hca, len(df),
                   tot=None if tf is None else tf[0], tot_mu=None if tf is None else tf[1])


def total_games(con: duckdb.DuckDBPyConnection, season: int, as_of: date | None = None) -> pd.DataFrame:
    """Played D1 games with a closing over/under."""
    q = """
        SELECT l.game_id, l.home_team_id, l.away_team_id, g.start_date::DATE AS date,
               avg(l.over_under) AS line
        FROM lines l
        JOIN d1_team_games g ON g.game_id = l.game_id AND g.team_id = l.home_team_id
        WHERE l.season = ? AND l.over_under IS NOT NULL AND l.away_team_id = g.opponent_id
    """
    params: list = [season]
    if as_of is not None:
        q += " AND g.start_date::DATE <= ?"
        params.append(as_of)
    q += " GROUP BY ALL"
    return con.execute(q, params).df()


def solve_totals(df: pd.DataFrame, as_of: date, prior: pd.Series, mu0: float, lam: float = TOT_LAM,
                 half_life: float | None = TOT_HALF_LIFE) -> tuple[pd.Series, float]:
    """Total ratings for every team in `df` or `prior`, and the league-average total.

    total line = mu + t_home + t_away. Ridge pulls each t toward `prior` (lam)
    and mu toward mu0 (TOT_MU_LAM).
    """
    teams = np.unique(np.r_[df["home_team_id"], df["away_team_id"], prior.index.to_numpy()]).astype(int)
    k = len(teams)
    p = prior.reindex(teams).fillna(0.0).to_numpy()
    if df.empty:
        return pd.Series(p, index=teams), float(mu0)
    idx = {t: i for i, t in enumerate(teams)}
    hi = df["home_team_id"].map(idx).to_numpy()
    ai = df["away_team_id"].map(idx).to_numpy()
    age = (pd.Timestamp(as_of) - pd.to_datetime(df["date"])).dt.days.to_numpy()
    w = 0.5 ** (age / half_life) if half_life else np.ones(len(df))
    y = df["line"].to_numpy() - mu0 - (p[hi] + p[ai])
    A = np.zeros((k + 1, k + 1))
    b = np.zeros(k + 1)
    np.add.at(A, (hi, hi), w); np.add.at(A, (ai, ai), w)
    np.add.at(A, (hi, ai), w); np.add.at(A, (ai, hi), w)
    np.add.at(A, (hi, k), w); np.add.at(A, (ai, k), w)
    A[k, :k] = A[:k, k]
    A[k, k] = w.sum() + TOT_MU_LAM
    np.add.at(b, hi, w * y); np.add.at(b, ai, w * y)
    b[k] = (w * y).sum()
    A[np.arange(k), np.arange(k)] += lam
    x = np.linalg.solve(A, b)
    return pd.Series(p + x[:k], index=teams), float(mu0 + x[k])


def total_prior(con: duckdb.DuckDBPyConnection, season: int) -> tuple[pd.Series, float | None]:
    """Last season's final total ratings * TOT_REGRESS, and its mean closing total.

    (empty, None) when last season's totals are not stored.
    """
    last = total_games(con, season - 1)
    if last.empty:
        return pd.Series(dtype=float), None
    r, mu = solve_totals(last, max(last["date"]), pd.Series(dtype=float), float(last["line"].mean()))
    return r * TOT_REGRESS, mu


def fit_totals(con: duckdb.DuckDBPyConnection, season: int, as_of: date) -> tuple[pd.Series, float] | None:
    """Total ratings and mu from totals through `as_of`. None when no totals are stored."""
    df = total_games(con, season, as_of)
    p, mu0 = total_prior(con, season)
    if mu0 is None:
        if df.empty:
            return None
        mu0 = float(df["line"].mean())
    return solve_totals(df, as_of, p, mu0)


def line_margin(lf: LineFit | None, home_id: int, away_id: int, neutral: bool) -> float | None:
    if lf is None or home_id not in lf.ratings.index or away_id not in lf.ratings.index:
        return None
    return float(lf.ratings[home_id] - lf.ratings[away_id] + (0.0 if neutral else lf.hca))


def blend(stats_margin: float, line: float | None) -> float:
    return stats_margin if line is None else (1 - WEIGHT) * stats_margin + WEIGHT * line


def line_total(lf: LineFit | None, home_id: int, away_id: int) -> float | None:
    if lf is None or lf.tot is None or home_id not in lf.tot.index or away_id not in lf.tot.index:
        return None
    return float(lf.tot_mu + lf.tot[home_id] + lf.tot[away_id])


def blend_total(stats_total: float, line: float | None) -> float:
    return stats_total if line is None else (1 - TOT_WEIGHT) * stats_total + TOT_WEIGHT * line


def win_prob(margin: float, sd: float = BLEND_SD) -> float:
    return 0.5 * math.erfc(-margin / sd / math.sqrt(2))
