"""Test the model against betting lines.

The model is refit every game day using only games before that day, then
compared with the consensus closing line (mean across sportsbooks) for the
same games. Questions answered:

- Is the model's error smaller or larger than the market's?
- Does the model add information the closing line lacks? Regress the line's
  miss (actual - line) on the gap (model - line). A slope near 0 means no.
- Betting the side the model prefers: how often does it cover, by gap size?
  At -110 odds you need 52.4% to break even.
"""

from __future__ import annotations

from datetime import timedelta

import duckdb
import numpy as np
import pandas as pd

from ncaab import lines, ratings
from ncaab.backtest import predict_games

BREAKEVEN = 110 / 210          # win rate needed at -110 odds
EDGE_BINS = (0, 1, 2, 3, 4, 6, np.inf)


def walk_forward(con: duckdb.DuckDBPyConnection, season: int) -> pd.DataFrame:
    """Predict every game of `season` from a fit on games before that day."""
    games = con.execute("SELECT * FROM d1_team_games WHERE season = ?", [season]).df()
    prior = ratings.preseason_prior(con, season) if ratings.PRIOR_REGRESS else None
    out = []
    for day in sorted(games["start_date"].dt.date.unique()):
        try:
            f = ratings.fit(con, season, as_of=day - timedelta(days=1), prior=prior)
        except ValueError:                      # no games yet this season
            continue
        p = predict_games(f, games[games["start_date"].dt.date == day])
        p["tournament"] = (games.set_index(["game_id", "team_id"])
                           .loc[list(zip(p["game_id"], p["team_id"])), "tournament"].to_numpy())
        out.append(p)
    return pd.concat(out, ignore_index=True)


def join(pred: pd.DataFrame, cons: pd.DataFrame) -> pd.DataFrame:
    """One row per game with a line, from the home side (the line's side)."""
    d = pred.merge(cons, left_on=["game_id", "team_id", "season"],
                   right_on=["game_id", "home_team_id", "season"], how="inner")
    d = d.rename(columns={"pred_margin": "model", "pred_total": "model_total"})
    d["market"] = -d["spread"]                  # home spread -5.5 = home by 5.5
    d["market_open"] = -d["spread_open"]
    d["phase"] = np.where(d["tournament"] == "NCAA", "NCAA tournament",
                          np.where(pd.to_datetime(d["date"]).dt.month.isin([11, 12]), "Nov-Dec", "Jan-Mar"))
    return d


def _info(actual, market, model) -> tuple[float, float]:
    """Slope of (actual - market) on (model - market), with its standard error."""
    x, y = model - market, actual - market
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    x, y = x - x.mean(), y - y.mean()
    b = (x @ y) / (x @ x)
    se = np.sqrt(((y - b * x) ** 2).sum() / (len(x) - 2) / (x @ x))
    return float(b), float(se)


def _cols(kind: str) -> tuple[str, str, str, str]:
    """(actual, model, closing line, opening line) column names."""
    if kind == "spread":
        return "margin", "model", "market", "market_open"
    return "total", "model_total", "over_under", "over_under_open"


def _rmse(e) -> float:
    return float(np.sqrt(np.mean(np.asarray(e, dtype=float) ** 2)))


def accuracy(d: pd.DataFrame, kind: str = "spread") -> pd.Series:
    """Model error vs closing-line error, and how much the model adds to the line."""
    act, mdl, mkt, _ = _cols(kind)
    d = d[d[mkt].notna()]
    b, se = _info(d[act].to_numpy(), d[mkt].to_numpy(), d[mdl].to_numpy())
    return pd.Series({
        "games": len(d), "model RMSE": _rmse(d[act] - d[mdl]), "line RMSE": _rmse(d[act] - d[mkt]),
        "model-line corr": float(np.corrcoef(d[mdl], d[mkt])[0, 1]),
        "info slope": b, "info se": se,
    })


def vs_open(d: pd.DataFrame, kind: str = "spread") -> pd.Series:
    """Games with an opening line only: the model against the opener, and line movement."""
    act, mdl, mkt, opn = _cols(kind)
    d = d[d[mkt].notna() & d[opn].notna()]
    if len(d) < 3:
        return pd.Series(dtype=float)
    b, se = _info(d[act].to_numpy(), d[opn].to_numpy(), d[mdl].to_numpy())
    mb, mse = _info(d[mkt].to_numpy(), d[opn].to_numpy(), d[mdl].to_numpy())
    return pd.Series({
        "games": len(d), "seasons": ",".join(str(x) for x in sorted(d["season"].unique())),
        "model RMSE": _rmse(d[act] - d[mdl]), "open RMSE": _rmse(d[act] - d[opn]),
        "close RMSE": _rmse(d[act] - d[mkt]),
        "info slope vs open": b, "info se": se, "move slope": mb, "move se": mse,
    })


def picks(d: pd.DataFrame, kind: str = "spread", line: str = "close") -> pd.DataFrame:
    """Bet the side the model prefers. Win rate by the size of the model's gap from the line.

    line: "close" or "open" (bet the opener; games without one are skipped).
    """
    act, mdl, mkt, opn = _cols(kind)
    ln = d[opn] if line == "open" else d[mkt]
    gap = d[mdl] - ln
    result = d[act] - ln                         # > 0: home covered / over
    ok = gap.notna() & result.notna()
    gap, result = gap[ok], result[ok]
    won = np.sign(gap) * np.sign(result)         # 1 win, -1 loss, 0 push
    t = pd.DataFrame({"edge": pd.cut(gap.abs(), EDGE_BINS, right=False), "won": won})
    g = t.groupby("edge", observed=True)["won"]
    r = pd.DataFrame({"bets": g.apply(lambda w: int((w != 0).sum())),
                      "wins": g.apply(lambda w: int((w == 1).sum())),
                      "pushes": g.apply(lambda w: int((w == 0).sum()))})
    r["win %"] = r["wins"] / r["bets"]
    r["± (2 se)"] = 2 * np.sqrt(BREAKEVEN * (1 - BREAKEVEN) / r["bets"])
    return r.reset_index()


def blend(d: pd.DataFrame, kind: str = "spread") -> pd.Series:
    """Leave-one-season-out: line + slope * (model - line). Does it beat the line alone?"""
    act, mdl, mkt, _ = _cols(kind)
    d = d[d[mkt].notna()]
    err_line, err_blend = [], []
    for s in sorted(d["season"].unique()):
        tr, te = d[d["season"] != s], d[d["season"] == s]
        b, _ = _info(tr[act].to_numpy(), tr[mkt].to_numpy(), tr[mdl].to_numpy())
        err_line.append(te[act] - te[mkt])
        err_blend.append(te[act] - (te[mkt] + b * (te[mdl] - te[mkt])))
    return pd.Series({"line RMSE": _rmse(pd.concat(err_line)), "blend RMSE": _rmse(pd.concat(err_blend))})


def run(con: duckdb.DuckDBPyConnection, seasons: list[int]) -> pd.DataFrame:
    pred = pd.concat([walk_forward(con, s) for s in seasons], ignore_index=True)
    return join(pred, lines.consensus(con, seasons))
