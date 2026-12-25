"""Backtests: how well do frozen ratings predict games played after the freeze?

Two evaluations, kept apart on purpose:

1. Tournament backtest (`tournament`): for each season, fit ratings on games
   through the day before the first NCAA tournament game (Selection Sunday plus
   the idle Monday), then predict every NCAA tournament game. This is the use
   case in March, so it is the report card. It is NOT used to pick settings:
   with ~67 games a season, tuning on it would fit noise.

2. Regular-season holdout (`holdout`): fit ratings at several cutoff dates
   and predict the games of the next 14 days. Thousands of games, so settings
   (ridge strength, recency half-life) are chosen here, then checked on (1).

3. Season to date (`season_to_date`): refit before every game day and predict
   that day's games, the way the dashboard does. This checks the current
   season while it is in progress. It is a check, not a tuning target.

Every prediction uses only games on or before the cutoff date. Earlier seasons
can still inform the home-court prior (ratings.past_hca), which is allowed:
those seasons are complete before the predicted games start.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, timedelta

import duckdb
import numpy as np
import pandas as pd

from . import blowout, lineratings, ratings
from .matchup import MARGIN_SD

HOLDOUT_CUTOFFS = [(1, 15), (2, 1), (2, 15), (3, 1)]   # (month, day) in the spring
# Early-season cutoffs, where a preseason prior matters most. Months from
# August on fall in the calendar year before the season label.
EARLY_CUTOFFS = [(11, 25), (12, 10), (12, 25), (1, 10)]
HOLDOUT_DAYS = 14


def cutoff_date(season: int, month: int, day: int) -> date:
    return date(season - 1 if month >= 8 else season, month, day)


def first_ncaa_date(con: duckdb.DuckDBPyConnection, season: int) -> date | None:
    v = con.execute("SELECT min(start_date::DATE) FROM team_games "
                    "WHERE season = ? AND tournament = 'NCAA'", [season]).fetchall()[0][0]
    return v


def pre_tournament_date(con: duckdb.DuckDBPyConnection, season: int) -> date:
    """Last day before the NCAA tournament starts. Ratings fit through this date."""
    d = first_ncaa_date(con, season)
    if d is None:
        raise ValueError(f"no NCAA tournament games stored for season {season}")
    return d - timedelta(days=1)


def predict_games(f: ratings.Fit, games: pd.DataFrame, margin_sd: float = MARGIN_SD) -> pd.DataFrame:
    """Predict `games` (one row per game, from d1_team_games) with fit `f`.

    Same formulas as matchup.predict, vectorized. Rows whose teams are missing
    from the fit are dropped.
    """
    r = f.ratings.set_index("team_id")
    g = games[games["team_id"].isin(r.index) & games["opponent_id"].isin(r.index)]
    a, b = r.loc[g["team_id"]], r.loc[g["opponent_id"]]
    site = np.where(g["neutral_site"], 0, np.where(g["is_home"], 1, -1))
    poss = a["adj_t"].to_numpy() + b["adj_t"].to_numpy() - f.avg_tempo
    eff_a = a["adj_o"].to_numpy() + b["adj_d"].to_numpy() - f.avg_eff + f.hca * site
    eff_b = b["adj_o"].to_numpy() + a["adj_d"].to_numpy() - f.avg_eff - f.hca * site
    pred = (eff_a - eff_b) * poss / 100
    out = pd.DataFrame({
        "game_id": g["game_id"].to_numpy(),
        "team_id": g["team_id"].to_numpy(), "opponent_id": g["opponent_id"].to_numpy(),
        "season": g["season"].to_numpy(),
        "date": g["start_date"].dt.date.to_numpy(),
        "team": a["team"].to_numpy(), "opponent": b["team"].to_numpy(),
        "rank": a["rank"].to_numpy(), "opp_rank": b["rank"].to_numpy(),
        "pred_margin": pred,
        "margin": (g["pts"] - g["opp_pts"]).to_numpy(),
        "pred_poss": poss, "poss": g["poss"].to_numpy(),
        "pred_total": (eff_a + eff_b) * poss / 100,
        "total": (g["pts"] + g["opp_pts"]).to_numpy(),
    })
    out["p_win"] = [0.5 * math.erfc(-m / margin_sd / math.sqrt(2)) for m in pred]
    out["won"] = (out["margin"] > 0).astype(int)
    return out


def add_shown(p: pd.DataFrame, games: pd.DataFrame, lf: lineratings.LineFit | None, league: str) -> pd.DataFrame:
    """Add the projection the site shows to `predict_games` output.

    Same steps as site.project (tests hold the two together): the stats margin
    averaged with the line-rating margin when both teams have one, then widened
    when lopsided. The win chance uses the margin before widening. Columns:
    shown_margin, shown_p_win, shown_total, from `team`'s side.
    """
    g = games.set_index(["game_id", "team_id"])
    margin, win, total = [], [], []
    for r in p.itertuples():
        site = g.loc[(r.game_id, r.team_id)]
        flip = not site["neutral_site"] and not site["is_home"]        # line margins are from the home side
        home, away = (r.opponent_id, r.team_id) if flip else (r.team_id, r.opponent_id)
        line = lineratings.line_margin(lf, home, away, bool(site["neutral_site"]))
        if line is None:
            m, w = r.pred_margin, r.p_win
        else:
            m = lineratings.blend(r.pred_margin, -line if flip else line)
            w = lineratings.win_prob(m)
        margin.append(blowout.widen(m, league))
        win.append(w)
        total.append(lineratings.blend_total(r.pred_total, lineratings.line_total(lf, home, away)))
    return p.assign(shown_margin=margin, shown_p_win=win, shown_total=total)


@dataclass
class Scores:
    n: int
    accuracy: float          # favorite won
    brier: float             # mean (p - outcome)^2; coin flip = 0.25
    log_loss: float          # mean -log p(outcome); coin flip = 0.693
    rmse: float              # predicted vs actual margin, points
    bias: float              # mean (actual - predicted) margin
    slope: float             # actual ~ slope * predicted; 1.0 = well scaled
    best_sd: float           # margin SD that minimizes log loss on these games


def score(p: pd.DataFrame) -> Scores:
    """Score predictions. Each game appears once, so the metrics are per game."""
    prob = p["p_win"].clip(1e-6, 1 - 1e-6).to_numpy()
    won = p["won"].to_numpy()
    pred, act = p["pred_margin"].to_numpy(), p["margin"].to_numpy()
    # The favorite is whoever has the positive predicted margin.
    acc = float(np.mean((pred > 0) == (act > 0)))
    res = act - pred
    return Scores(
        n=len(p), accuracy=acc,
        brier=float(np.mean((prob - won) ** 2)),
        log_loss=float(-np.mean(won * np.log(prob) + (1 - won) * np.log(1 - prob))),
        rmse=float(np.sqrt(np.mean(res ** 2))), bias=float(res.mean()),
        slope=float(np.polyfit(pred, act, 1)[0]) if len(p) > 2 else float("nan"),
        best_sd=_best_sd(pred, won),
    )


def _best_sd(pred: np.ndarray, won: np.ndarray) -> float:
    """Grid-search the SD in Phi(margin / SD) that minimizes log loss."""
    best, best_ll = float("nan"), float("inf")
    for sd in np.arange(6.0, 20.01, 0.1):
        p = np.clip(0.5 * np.vectorize(math.erfc)(-pred / sd / math.sqrt(2)), 1e-6, 1 - 1e-6)
        ll = -np.mean(won * np.log(p) + (1 - won) * np.log(1 - p))
        if ll < best_ll:
            best, best_ll = float(sd), ll
    return round(best, 1)


def calibration_table(p: pd.DataFrame, bins=(0.5, 0.6, 0.7, 0.8, 0.9, 1.0)) -> pd.DataFrame:
    """Favorite's predicted win probability vs how often the favorite won."""
    fav_p = np.maximum(p["p_win"], 1 - p["p_win"])
    fav_won = np.where(p["p_win"] >= 0.5, p["won"], 1 - p["won"])
    cut = pd.cut(fav_p, bins=list(bins), include_lowest=True)
    t = (pd.DataFrame({"bin": cut, "pred": fav_p, "won": fav_won})
         .groupby("bin", observed=True).agg(games=("won", "size"),
                                            predicted=("pred", "mean"), actual=("won", "mean")))
    return t.reset_index()


def tournament(con: duckdb.DuckDBPyConnection, seasons: list[int], lam: float | None = None,
               half_life_days: float | None = None, margin_sd: float = MARGIN_SD,
               prior_regress: float | None = None) -> pd.DataFrame:
    """Predict every NCAA tournament game from ratings frozen before the tournament."""
    out = []
    for s in seasons:
        if first_ncaa_date(con, s) is None:
            continue
        cutoff = pre_tournament_date(con, s)
        f = ratings.fit(con, s, as_of=cutoff, lam=lam, half_life_days=half_life_days,
                        prior_regress=prior_regress)
        g = con.execute("SELECT * FROM d1_team_games WHERE season = ? AND tournament = 'NCAA' "
                        "AND team_id < opponent_id", [s]).df()
        out.append(predict_games(f, g, margin_sd))
    if not out:
        raise ValueError("no NCAA tournament games stored for the requested seasons")
    return pd.concat(out, ignore_index=True)


def holdout(con: duckdb.DuckDBPyConnection, seasons: list[int], lam: float | None = None,
            half_life_days: float | None = None, margin_sd: float = MARGIN_SD,
            cutoffs=HOLDOUT_CUTOFFS, days: int = HOLDOUT_DAYS,
            prior_regress: float | None = None) -> pd.DataFrame:
    """Fit at each cutoff, predict non-NCAA-tournament games in the next `days` days."""
    if prior_regress is None:
        prior_regress = ratings.PRIOR_REGRESS
    out = []
    for s in seasons:
        prior = ratings.preseason_prior(con, s) if prior_regress else None
        for m, d in cutoffs:
            cutoff = cutoff_date(s, m, d)
            f = ratings.fit(con, s, as_of=cutoff, lam=lam, half_life_days=half_life_days,
                            prior_regress=prior_regress, prior=prior)
            g = con.execute("""
                SELECT * FROM d1_team_games
                WHERE season = ? AND team_id < opponent_id
                  AND start_date::DATE > ? AND start_date::DATE <= ?
                  AND coalesce(tournament, '') <> 'NCAA'
            """, [s, cutoff, cutoff + timedelta(days=days)]).df()
            if not g.empty:
                p = predict_games(f, g, margin_sd)
                p["cutoff"] = cutoff
                out.append(p)
    return pd.concat(out, ignore_index=True)


def season_to_date(con: duckdb.DuckDBPyConnection, season: int, start: date | None = None,
                   end: date | None = None, lam: float | None = None,
                   half_life_days: float | None = None, margin_sd: float = MARGIN_SD,
                   prior_regress: float | None = None, shown_for: str | None = None) -> pd.DataFrame:
    """Predict each game day's games from ratings fit on the days before it.

    With `shown_for` ("men" or "women"), also add the projection that league's site
    shows (`add_shown`), using line ratings fit on the lines of earlier days only.

    Days are UTC dates, as in `ratings.load_games`. `start` defaults to 14 days
    after the season's first game (earlier fits rest almost entirely on the
    preseason prior); `end` defaults to the last stored game.
    """
    if prior_regress is None:
        prior_regress = ratings.PRIOR_REGRESS
    games = con.execute("SELECT * FROM d1_team_games WHERE season = ? AND team_id < opponent_id",
                        [season]).df()
    if games.empty:
        raise ValueError(f"no D1 games stored for season {season}")
    days = games["start_date"].dt.date
    start = start or days.min() + timedelta(days=14)
    end = end or days.max()
    prior = ratings.preseason_prior(con, season) if prior_regress else None
    line_prior = lineratings.prior(con, season) if shown_for else None
    out = []
    for d in sorted(set(days[(days >= start) & (days <= end)])):
        if not (days < d).any():
            continue                                  # nothing to fit on yet
        f = ratings.fit(con, season, as_of=d - timedelta(days=1), lam=lam,
                        half_life_days=half_life_days, prior_regress=prior_regress, prior=prior)
        p = predict_games(f, games[days == d], margin_sd)
        if shown_for:
            lf = lineratings.fit(con, season, d - timedelta(days=1), start=line_prior)
            p = add_shown(p, games[days == d], lf, shown_for)
        out.append(p)
    if not out:
        raise ValueError(f"no games to predict for season {season} between {start} and {end}")
    return pd.concat(out, ignore_index=True)


def tune(con: duckdb.DuckDBPyConnection, seasons: list[int], ridges, half_lives,
         regresses=(None,), margin_sd: float = MARGIN_SD,
         cutoffs=EARLY_CUTOFFS + HOLDOUT_CUTOFFS) -> pd.DataFrame:
    """Score every (ridge, half-life, prior regress) setting on the regular-season holdout.

    Sorted by margin RMSE, which does not depend on margin_sd.
    """
    rows = []
    for lam in ridges:
        for hl in half_lives:
            for rg in regresses:
                sc = score(holdout(con, seasons, lam=lam, half_life_days=hl, margin_sd=margin_sd,
                                   cutoffs=cutoffs, prior_regress=rg))
                rows.append({"ridge": lam, "half_life": hl,
                             "prior": ratings.PRIOR_REGRESS if rg is None else rg, **sc.__dict__})
    return pd.DataFrame(rows).sort_values("rmse").reset_index(drop=True)
