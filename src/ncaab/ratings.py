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
season goes on. With ROSTER_SHARE, part of the starting value comes from the
teams this year's players were on last season (roster_start), or, with
ROSTER_CREDIT, from what each of them did in the last season they played
(player_start).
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

# Share of the starting point taken from where this year's players were last
# season (roster_start); the rest is the team's own last season. 0 = off.
# Set by backtest; see README "Preseason priors". Value in settings.json.
ROSTER_SHARE = _settings.roster_share
# Above 0, that share comes from player_start instead: points per 100 of net rating
# credited per point of game score per 40 minutes above the player's own team, and how
# many seasons back to look for one he played. Values in settings.json.
ROSTER_CREDIT = _settings.roster_credit
ROSTER_YEARS = _settings.roster_years
PLAYED_MINUTES = 100.0      # fewer than this in a season (hurt, redshirt) and an earlier season speaks for the player
CREDIT_SHRINK = 200.0       # minutes at which half of a player's production above his team counts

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


def roster_start(con: duckdb.DuckDBPyConnection, season: int, as_of: date, prior: pd.DataFrame,
                 share: float) -> pd.DataFrame:
    """`prior` with `share` of each team's row replaced by its players' teams of last season.

    Each player who has appeared by `as_of` brings the last-season rating of the team he played
    most minutes for then, weighted by his minutes so far this season. A player with no minutes
    last season (or no stored box scores) counts at his new team's own last-season rating, so a
    team that kept its players, and every team when box scores are missing, starts as before.
    """
    m = con.execute("""
        WITH past AS (SELECT athlete_id, team_id, sum(minutes) AS m FROM player_games
                      WHERE season = ? AND minutes > 0 GROUP BY ALL),
             main AS (SELECT athlete_id, team_id AS src FROM past
                      QUALIFY row_number() OVER (PARTITION BY athlete_id ORDER BY m DESC, team_id) = 1),
             now AS (SELECT athlete_id, team_id, sum(minutes) AS m FROM player_games
                     WHERE season = ? AND minutes > 0 AND start_date::DATE <= ? GROUP BY ALL)
        SELECT now.team_id, coalesce(main.src, now.team_id) AS src, sum(now.m) AS m
        FROM now LEFT JOIN main USING (athlete_id) GROUP BY ALL ORDER BY ALL
    """, [season - 1, season, as_of]).df()
    if m.empty:
        return prior
    # Teams with no D1 games last season sit at average, as in fit().
    came = prior.reindex(m["src"]).fillna(0.0).to_numpy() * m[["m"]].to_numpy()
    came = pd.DataFrame(came, columns=prior.columns).groupby(m["team_id"]).sum()
    came = came.div(m.groupby("team_id")["m"].sum(), axis=0)
    own = prior.reindex(prior.index.union(came.index)).fillna(0.0)
    return own * (1 - share) + came.reindex(own.index).fillna(own) * share


_season_ends: dict[tuple, pd.DataFrame | None] = {}


def _season_end(con: duckdb.DuckDBPyConnection, season: int) -> pd.DataFrame | None:
    """preseason_prior(con, season + 1), kept in memory: backtests refit a season many times, and
    each fit needs up to ROSTER_YEARS of these. The key changes when the season's games do."""
    sig = con.execute("""SELECT count(*), sum(game_id::HUGEINT), sum(pts), sum(poss), max(start_date)
                         FROM d1_team_games WHERE season = ?""", [season]).fetchall()[0]
    key = (season, past_hca(con, season), *sig)
    if key not in _season_ends:
        _season_ends[key] = preseason_prior(con, season + 1)
    return _season_ends[key]


def player_start(con: duckdb.DuckDBPyConnection, season: int, as_of: date, prior: pd.DataFrame,
                 share: float, credit: float, years: int) -> pd.DataFrame:
    """`prior` with `share` of each team's row replaced by what its players did when they last played.

    Like roster_start, with two differences. A player who missed last season (under PLAYED_MINUTES)
    is judged on the latest of the past `years` seasons he did play. And on top of that season's team
    rating he brings `credit` x his game score per 40 minutes above that team's average, shrunk for
    few minutes, half on offense and half on defense. A player with no such season (a freshman)
    counts at his new team's own last-season rating. Reads player_lines; without rows it returns `prior`.
    """
    now = con.execute("""SELECT athlete_id, team_id, sum(minutes) AS m FROM player_lines
                         WHERE season = ? AND start_date::DATE <= ? GROUP BY ALL ORDER BY ALL""", [season, as_of]).df()
    if now.empty:
        return prior
    cols = ["o", "d", "t"]
    came = pd.DataFrame(np.nan, index=now["athlete_id"].unique(), columns=cols)
    for back in range(1, years + 1):
        # One row per player: the team he played most minutes for, all his seasons' stops counted apart.
        past = con.execute("""
            WITH p AS (SELECT athlete_id, team_id, sum(minutes) AS m, sum(game_score) AS gs
                       FROM player_lines WHERE season = ? GROUP BY ALL),
                 t AS (SELECT team_id, sum(gs) / sum(m) AS rate FROM p GROUP BY 1)
            SELECT athlete_id, team_id, 40 * (gs / m - rate) * m / (m + ?) AS above
            FROM p JOIN t USING (team_id) WHERE m >= ?
            QUALIFY row_number() OVER (PARTITION BY athlete_id ORDER BY m DESC, team_id) = 1
        """, [season - back, CREDIT_SHRINK, PLAYED_MINUTES]).df().set_index("athlete_id")
        past = past[past.index.isin(came.index[came["o"].isna()])]
        end = None if past.empty else prior if back == 1 else _season_end(con, season - back)
        if end is None:
            continue
        v = end.reindex(past["team_id"])[cols].fillna(0.0).set_axis(past.index)    # unrated team: average
        v["o"] += credit * past["above"] / 2
        v["d"] -= credit * past["above"] / 2
        came.loc[v.index] = v
    own = prior.reindex(now["team_id"])[cols].fillna(0.0).to_numpy()
    v = came.reindex(now["athlete_id"]).to_numpy()
    v = np.where(np.isnan(v), own, v) * now[["m"]].to_numpy()
    team = pd.DataFrame(v, columns=cols).groupby(now["team_id"]).sum().div(now.groupby("team_id")["m"].sum(), axis=0)
    base = prior.reindex(prior.index.union(team.index)).fillna(0.0)
    return base * (1 - share) + team.reindex(base.index).fillna(base) * share


def fit(con: duckdb.DuckDBPyConnection, season: int, as_of: date | None = None,
        lam: float | None = None, half_life_days: float | None = None,
        prior_regress: float | None = None, prior: pd.DataFrame | None = None) -> Fit:
    """Fit ratings for `season` on games through `as_of`.

    lam: ridge strength. Default EFF_LAMBDA with a prior, EFF_LAMBDA_NO_PRIOR without.
    prior_regress: share of last season's relative rating each team starts
    from (default PRIOR_REGRESS; 0 = no prior). prior: a precomputed
    preseason_prior() result, to skip refitting last season in loops. ROSTER_SHARE of
    the starting point follows this year's players (roster_start or player_start), either way.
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
            if ROSTER_SHARE and ROSTER_CREDIT:
                prior = player_start(con, season, as_of, prior, ROSTER_SHARE, ROSTER_CREDIT, ROSTER_YEARS)
            elif ROSTER_SHARE:
                prior = roster_start(con, season, as_of, prior, ROSTER_SHARE)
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


def before_games(con: duckdb.DuckDBPyConnection, season: int, prior: pd.DataFrame | None = None) -> Fit:
    """Ratings for a season with no games yet: last season's, pulled toward average as fit() does.
    Teams come from the season's team list. Raises ValueError without last season's games."""
    prior = preseason_prior(con, season) if prior is None else prior
    t = con.execute("SELECT team_id, school AS team, conference FROM teams WHERE season = ?", [season]).df()
    if prior is None or t.empty:
        raise ValueError(f"no D1 games stored for season {season} or the one before")
    last = fit(con, season - 1, prior_regress=0.0, half_life_days=0)
    p = prior.reindex(t["team_id"]).fillna(0.0) * PRIOR_REGRESS
    r = t.assign(adj_o=last.avg_eff + p["o"].to_numpy(), adj_d=last.avg_eff + p["d"].to_numpy(),
                 adj_t=last.avg_tempo + p["t"].to_numpy(), games=0)
    r["adj_em"] = r["adj_o"] - r["adj_d"]
    r = r.sort_values("adj_em", ascending=False).reset_index(drop=True)
    r["rank"] = np.arange(1, len(r) + 1)
    return Fit(season, None, r, last.avg_eff, last.avg_tempo, last.hca, EFF_LAMBDA, HALF_LIFE_DAYS, 0, PRIOR_REGRESS)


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
