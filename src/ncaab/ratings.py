"""Opponent-adjusted efficiency and tempo ratings (KenPom-style), fit by ridge regression.

Efficiency model, one observation per team per game (each game gives two:
team A's offense against team B's defense, and the reverse):

    100 * pts / poss  =  mu  +  O[offense]  +  D[defense]  +  h * site

    site = +1 for the home offense, -1 for the away offense, 0 at a neutral site.
    Observations are weighted by possessions (and optionally by recency).
    O and D get a ridge penalty, which shrinks teams with few games toward average.

    adj_o = avg_eff + O[team]    points per 100 possessions vs an average D1 defense
    adj_d = avg_eff + D[team]    points allowed per 100 vs an average D1 offense
                                  (lower is better)

Tempo model, one observation per game:

    40 * poss / game_minutes  =  mu_t  +  T[team_a]  +  T[team_b]

    adj_t = avg_tempo + T[team]

Preseason prior (optional): the ridge penalty pulls O, D, and T toward a
starting value from last season's final ratings instead of toward zero. The
pull is fixed while games accumulate, so its share of the fit fades as the
season goes on.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import duckdb
import numpy as np
import pandas as pd

from . import settings as _settings_mod

_settings = _settings_mod.load("men")

# Ridge strength for efficiency, in possession-weighted units: how hard each
# team is pulled toward its preseason starting point (or toward average when
# there is no prior). 300 is worth about 4 games of possessions.
# Chosen jointly with PRIOR_REGRESS by backtest (`ncaab backtest --tune`); see
# README "Preseason priors". Without a prior, the best value was 100.
# The value lives in settings.json, per league (settings.activate switches).
EFF_LAMBDA = _settings.ridge
# Used instead when no prior is available (first stored season, or prior off):
# shrinking toward plain average needs a lighter touch. Tuned without a prior.
EFF_LAMBDA_NO_PRIOR = 100.0

# Strength of the pull of the home-court coefficient toward its value in past
# seasons, in possession-weighted units. A full season has ~800k weighted
# home/away possessions, so 200k lets a full season mostly decide, while early
# season data (dominated by strong teams hosting weak ones, which shrinkage
# confuses with home court) leans on history.
HCA_PRIOR_LAMBDA = 200_000.0

# Preseason prior: each team starts at `PRIOR_REGRESS` x its rating relative to
# average at the end of last season, and the ridge penalty pulls toward that
# starting point instead of toward average. Teams with no rated games last
# season start at average. 0 turns the prior off.
# Set by backtest; see README "Preseason priors". Value in settings.json.
PRIOR_REGRESS = _settings.prior_regress

# Recency weighting: a game's weight halves every HALF_LIFE_DAYS days. 0 = off.
# Value in settings.json. Pass half_life_days=0 to fit() to turn it off.
HALF_LIFE_DAYS = _settings.half_life_days

# Ridge strength for tempo, in per-game units: game pace noise SD ~5
# possessions (variance 25), team tempo SD ~3 (variance 9). 25 / 9 ~= 3.
TEMPO_LAMBDA = 3.0


@dataclass
class Fit:
    season: int
    as_of: date
    ratings: pd.DataFrame   # one row per team
    avg_eff: float
    avg_tempo: float
    hca: float              # pts/100 per team; home margin edge per 100 = 2 * hca
    ridge_lambda: float
    half_life_days: float | None
    n_games: int
    prior_regress: float = 0.0   # 0 when no prior was used


def load_games(con: duckdb.DuckDBPyConnection, season: int, as_of: date | None) -> pd.DataFrame:
    """D1-vs-D1 team-game rows of a season, on or before `as_of` (UTC date)."""
    q = "SELECT * FROM d1_team_games WHERE season = ?"
    params: list = [season]
    if as_of is not None:
        q += " AND start_date::DATE <= ?"
        params.append(as_of)
    return con.execute(q, params).df()


def _recency(df: pd.DataFrame, as_of: date, half_life_days: float | None) -> np.ndarray:
    if not half_life_days:
        return np.ones(len(df))
    age = (pd.Timestamp(as_of) - df["start_date"].dt.normalize()).dt.days.clip(lower=0)
    return 0.5 ** (age.to_numpy() / half_life_days)


def _ridge(X: np.ndarray, y: np.ndarray, w: np.ndarray, penalty: np.ndarray,
           prior: np.ndarray | None = None) -> np.ndarray:
    """Solve (X'WX + P) b = X'Wy + P b0, with P = diag(penalty), b0 = prior (default 0).

    This shrinks each coefficient toward its prior value instead of toward zero.
    """
    Xw = X * w[:, None]
    rhs = Xw.T @ y
    if prior is not None:
        rhs = rhs + penalty * prior
    return np.linalg.solve(X.T @ Xw + np.diag(penalty), rhs)


def fit_efficiency(df: pd.DataFrame, teams: np.ndarray, weights: np.ndarray, lam: float,
                   hca_prior: float | None = None, o_prior: np.ndarray | None = None,
                   d_prior: np.ndarray | None = None):
    """Return (mu, O, D, h) for the efficiency model.

    hca_prior: when given, h is shrunk toward it with HCA_PRIOR_LAMBDA.
    o_prior, d_prior: per-team values (same order as `teams`) that O and D are
    shrunk toward. Default: zero (average).
    """
    idx = {t: i for i, t in enumerate(teams)}
    n, k = len(df), len(teams)
    X = np.zeros((n, 2 + 2 * k))
    rows = np.arange(n)
    X[:, 0] = 1.0
    X[:, 1] = np.where(df["neutral_site"], 0.0, np.where(df["is_home"], 1.0, -1.0))
    X[rows, 2 + df["team_id"].map(idx).to_numpy()] = 1.0
    X[rows, 2 + k + df["opponent_id"].map(idx).to_numpy()] = 1.0

    y = 100.0 * df["pts"].to_numpy() / df["poss"].to_numpy()
    w = df["poss"].to_numpy() * weights
    h_pen = 0.0 if hca_prior is None else HCA_PRIOR_LAMBDA
    penalty = np.r_[0.0, h_pen, np.full(2 * k, lam)]
    prior = np.zeros(2 + 2 * k)
    prior[1] = hca_prior or 0.0
    if o_prior is not None:
        prior[2:2 + k] = o_prior
    if d_prior is not None:
        prior[2 + k:] = d_prior
    b = _ridge(X, y, w, penalty, prior)

    mu, h, O, D = b[0], b[1], b[2:2 + k], b[2 + k:]
    # Center O and D on zero across teams. mu absorbs the shift, so every
    # prediction mu + O + D is unchanged.
    mu, O, D = mu + O.mean() + D.mean(), O - O.mean(), D - D.mean()
    return mu, O, D, h


def fit_tempo(df: pd.DataFrame, teams: np.ndarray, weights: np.ndarray, lam: float,
              t_prior: np.ndarray | None = None):
    """Return (mu_t, T). Uses one row per game, since both teams share the pace.

    t_prior: per-team values T is shrunk toward (default zero).
    """
    one = (df["team_id"] < df["opponent_id"]).to_numpy()
    g = df[one]
    idx = {t: i for i, t in enumerate(teams)}
    n, k = len(g), len(teams)
    X = np.zeros((n, 1 + k))
    rows = np.arange(n)
    X[:, 0] = 1.0
    X[rows, 1 + g["team_id"].map(idx).to_numpy()] += 1.0
    X[rows, 1 + g["opponent_id"].map(idx).to_numpy()] += 1.0
    y = 40.0 * g["poss"].to_numpy() / g["game_minutes"].to_numpy()
    prior = None if t_prior is None else np.r_[0.0, t_prior]
    b = _ridge(X, y, weights[one], np.r_[0.0, np.full(k, lam)], prior)
    mu, T = b[0], b[1:]
    # T enters twice per game, so moving mean(T) into mu counts it twice.
    return mu + 2 * T.mean(), T - T.mean()


def past_hca(con: duckdb.DuckDBPyConnection, season: int) -> float | None:
    """Mean home-court coefficient of earlier seasons' final (latest as_of) fits."""
    v = con.execute("""
        SELECT avg(hca) FROM rating_fits f
        WHERE season < ? AND as_of = (SELECT max(as_of) FROM rating_fits g WHERE g.season = f.season)
    """, [season]).fetchall()[0][0]
    return None if v is None else float(v)


def preseason_prior(con: duckdb.DuckDBPyConnection, season: int) -> pd.DataFrame | None:
    """Last season's final ratings relative to average: columns o, d, t, indexed by team_id.

    Fit fresh (not read from the ratings table) with the plain model, so the
    result does not depend on what was saved or on prior settings. Returns None
    when last season has no stored games.
    """
    try:
        last = fit(con, season - 1, prior_regress=0.0, half_life_days=0)
    except ValueError:
        return None
    r = last.ratings.set_index("team_id")
    return pd.DataFrame({"o": r["adj_o"] - last.avg_eff, "d": r["adj_d"] - last.avg_eff,
                         "t": r["adj_t"] - last.avg_tempo})


def fit(con: duckdb.DuckDBPyConnection, season: int, as_of: date | None = None,
        lam: float | None = None, half_life_days: float | None = None,
        prior_regress: float | None = None, prior: pd.DataFrame | None = None) -> Fit:
    """Fit ratings for `season` on games through `as_of`.

    lam: ridge strength. Default EFF_LAMBDA with a prior, EFF_LAMBDA_NO_PRIOR without.
    prior_regress: share of last season's relative rating each team starts
    from (default PRIOR_REGRESS; 0 = no prior). prior: a precomputed
    preseason_prior() result, to skip refitting last season in loops.
    """
    prior_regress = PRIOR_REGRESS if prior_regress is None else prior_regress
    half_life_days = HALF_LIFE_DAYS if half_life_days is None else half_life_days
    df = load_games(con, season, as_of)
    if df.empty:
        raise ValueError(f"no D1 games stored for season {season}")
    as_of = as_of or df["start_date"].max().date()

    teams = np.unique(np.r_[df["team_id"].to_numpy(), df["opponent_id"].to_numpy()])
    w = _recency(df, as_of, half_life_days)
    o_p = d_p = t_p = None
    if prior_regress:
        if prior is None:
            prior = preseason_prior(con, season)
        if prior is not None:
            pr = prior.reindex(teams).fillna(0.0) * prior_regress
            o_p, d_p, t_p = pr["o"].to_numpy(), pr["d"].to_numpy(), pr["t"].to_numpy()
    if lam is None:
        lam = EFF_LAMBDA if o_p is not None else EFF_LAMBDA_NO_PRIOR
    mu, O, D, h = fit_efficiency(df, teams, w, lam, hca_prior=past_hca(con, season),
                                 o_prior=o_p, d_prior=d_p)
    mu_t, T = fit_tempo(df, teams, w, TEMPO_LAMBDA, t_prior=t_p)

    info = (df.sort_values("start_date")
              .groupby("team_id")
              .agg(team=("team", "last"), conference=("conference", "last"),
                   games=("game_id", "count")))
    r = pd.DataFrame({"team_id": teams, "adj_o": mu + O, "adj_d": mu + D, "adj_t": mu_t + T})
    r = r.merge(info, left_on="team_id", right_index=True, how="inner")
    r["adj_em"] = r["adj_o"] - r["adj_d"]
    r = r.sort_values("adj_em", ascending=False).reset_index(drop=True)
    r["rank"] = np.arange(1, len(r) + 1)
    r.insert(0, "as_of", as_of)
    r.insert(0, "season", season)
    return Fit(season, as_of, r, float(mu), float(mu_t), float(h), lam, half_life_days,
               int(df["game_id"].nunique()), prior_regress if o_p is not None else 0.0)


def save(con: duckdb.DuckDBPyConnection, f: Fit) -> None:
    con.register("new_ratings", f.ratings)
    try:
        con.execute("BEGIN")
        con.execute("DELETE FROM ratings WHERE season = ? AND as_of = ?", [f.season, f.as_of])
        con.execute("INSERT INTO ratings BY NAME SELECT * FROM new_ratings")
        con.execute("""INSERT OR REPLACE INTO rating_fits
                       (season, as_of, avg_eff, avg_tempo, hca, ridge_lambda, half_life_days,
                        n_games, prior_regress) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    [f.season, f.as_of, f.avg_eff, f.avg_tempo, f.hca, f.ridge_lambda,
                     f.half_life_days, f.n_games, f.prior_regress])
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise
    finally:
        con.unregister("new_ratings")
