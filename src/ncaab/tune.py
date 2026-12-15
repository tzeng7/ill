"""Weekly self-tuning: search the rating settings, keep a change only if it clearly wins.

Signal: the regular-season holdout (backtest.holdout) on the last `N_SEASONS`
complete seasons, at early and late cutoffs, each predicting the next 14 days
from ratings fit on earlier games only. Lower margin RMSE is better.

A candidate replaces the current settings (settings.json) only when all hold:
1. holdout RMSE improves by at least MIN_RMSE_GAIN points,
2. holdout log loss is no worse,
3. it beats the current settings in at least MIN_SEASON_WINS of the seasons,
4. NCAA tournament log loss (never used to choose) is no worse by more than
   MAX_TOURNEY_LOSS: an independent check against overfitting the holdout.
The win-probability spread (margin_sd) is then re-chosen the same way, with its
own bars. Nothing here edits the backtest, the data or the tests: the job can
only propose a new settings.json, and a person merges it.

Every run appends a ledger entry (current vs best candidate, decision, why),
so the history of what was tried stays visible.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import asdict, replace
from datetime import date

import duckdb
import numpy as np
import pandas as pd

from . import backtest as bt, settings

N_SEASONS = 5
MIN_RMSE_GAIN = 0.02
MIN_SEASON_WINS = 4
MAX_TOURNEY_LOSS = 0.003
MIN_SD_LL_GAIN = 0.0005
MAX_SD_TOURNEY_LOSS = 0.002
CUTOFFS = bt.EARLY_CUTOFFS + bt.HOLDOUT_CUTOFFS


def grid(cur: settings.Settings) -> list[tuple[float, float, float]]:
    """Candidates around the current settings: ridge x0.67/x1/x1.5, half-life, prior."""
    ridges = sorted({round(cur.ridge * f) for f in (0.67, 1.0, 1.5)})
    halves = sorted({0, 60, 120, cur.half_life_days})
    priors = sorted({0.6, 0.8, 1.0, cur.prior_regress})
    return list(itertools.product(ridges, halves, priors))


def _eval(con, seasons, ridge, hl, prior, sd) -> dict:
    p = bt.holdout(con, seasons, lam=ridge, half_life_days=hl, margin_sd=sd, cutoffs=CUTOFFS,
                   prior_regress=prior)
    t = bt.tournament(con, seasons, lam=ridge, half_life_days=hl, margin_sd=sd, prior_regress=prior)
    sc, ts = bt.score(p), bt.score(t)
    return {"ridge": ridge, "half_life_days": hl, "prior_regress": prior, "rmse": sc.rmse, "log_loss": sc.log_loss,
            "best_sd": sc.best_sd, "tourney_log_loss": ts.log_loss, "tourney_rmse": ts.rmse,
            "season_rmse": {int(s): bt.score(g).rmse for s, g in p.groupby("season")}, "_pred": p, "_tourney": t}


def _ll(p: pd.DataFrame, sd: float) -> float:
    m = p["pred_margin"].to_numpy()
    q = np.clip(0.5 * np.vectorize(math.erfc)(-m / sd / math.sqrt(2)), 1e-6, 1 - 1e-6)
    w = p["won"].to_numpy()
    return float(-np.mean(w * np.log(q) + (1 - w) * np.log(1 - q)))


def decide(cur: dict, best: dict) -> tuple[bool, list[str]]:
    """Whether `best` should replace `cur`, and the reasons (all bars, pass or fail)."""
    wins = sum(best["season_rmse"][s] < cur["season_rmse"][s] for s in cur["season_rmse"])
    n = len(cur["season_rmse"])
    bars = [
        (cur["rmse"] - best["rmse"] >= MIN_RMSE_GAIN,
         f"holdout RMSE {cur['rmse']:.3f} -> {best['rmse']:.3f} (needs a gain of {MIN_RMSE_GAIN})"),
        (best["log_loss"] <= cur["log_loss"],
         f"holdout log loss {cur['log_loss']:.4f} -> {best['log_loss']:.4f} (must not rise)"),
        (wins >= min(MIN_SEASON_WINS, n), f"better in {wins} of {n} seasons (needs {min(MIN_SEASON_WINS, n)})"),
        (best["tourney_log_loss"] <= cur["tourney_log_loss"] + MAX_TOURNEY_LOSS,
         f"NCAA tournament log loss {cur['tourney_log_loss']:.4f} -> {best['tourney_log_loss']:.4f} "
         f"(may rise at most {MAX_TOURNEY_LOSS})"),
    ]
    return all(ok for ok, _ in bars), [("pass: " if ok else "FAIL: ") + why for ok, why in bars]


def run(con: duckdb.DuckDBPyConnection, league: str, last_season: int, apply: bool = False) -> dict:
    """Search, decide, and (with apply) write settings.json. Returns the ledger entry."""
    cur_s = settings.load(league)
    stored = {r[0] for r in con.execute("SELECT DISTINCT season FROM team_games").fetchall()}
    seasons = [s for s in range(last_season - N_SEASONS + 1, last_season + 1) if s in stored]
    if len(seasons) < 3:
        raise ValueError(f"{league}: only {len(seasons)} complete seasons stored; need at least 3")
    sd = cur_s.margin_sd
    cur = _eval(con, seasons, cur_s.ridge, cur_s.half_life_days, cur_s.prior_regress, sd)
    results = [cur] + [_eval(con, seasons, r, h, p, sd) for r, h, p in grid(cur_s)
                       if (r, h, p) != (cur_s.ridge, cur_s.half_life_days, cur_s.prior_regress)]
    best = min(results, key=lambda x: x["rmse"])
    accept, reasons = (False, ["the current settings are the best found"]) if best is cur else decide(cur, best)
    new = cur_s
    chosen = cur
    if accept:
        new = replace(new, ridge=float(best["ridge"]), half_life_days=float(best["half_life_days"]),
                      prior_regress=float(best["prior_regress"]))
        chosen = best
    # The spread, re-chosen for whichever settings stand.
    sd_new = chosen["best_sd"]
    ll_old, ll_new = _ll(chosen["_pred"], sd), _ll(chosen["_pred"], sd_new)
    t_old, t_new = _ll(chosen["_tourney"], sd), _ll(chosen["_tourney"], sd_new)
    sd_ok = sd_new != sd and ll_old - ll_new >= MIN_SD_LL_GAIN and t_new <= t_old + MAX_SD_TOURNEY_LOSS
    sd_reason = (f"margin_sd {sd} -> {sd_new}: holdout log loss {ll_old:.4f} -> {ll_new:.4f} "
                 f"(needs a gain of {MIN_SD_LL_GAIN}), tournament {t_old:.4f} -> {t_new:.4f} "
                 f"(may rise at most {MAX_SD_TOURNEY_LOSS})")
    if sd_ok:
        new = replace(new, margin_sd=float(sd_new))
    changed = new != cur_s
    if apply and changed:
        settings.save(league, new)
    strip = lambda d: {k: v for k, v in d.items() if not k.startswith("_")}
    return {"date": str(date.today()), "league": league, "seasons": seasons, "candidates": len(results),
            "current": {**asdict(cur_s), **strip(cur)}, "best": strip(best),
            "accepted": accept, "reasons": reasons, "margin_sd_changed": sd_ok, "margin_sd_reason": sd_reason,
            "new_settings": asdict(new), "changed": changed, "applied": apply and changed,
            "top": [strip(r) for r in sorted(results, key=lambda x: x["rmse"])[:5]]}


def ledger_text(e: dict) -> str:
    """One markdown ledger entry."""
    c, b = e["current"], e["best"]
    fmt = lambda r: f"ridge {r['ridge']:g}, half-life {r['half_life_days']:g}, prior {r['prior_regress']:g}"
    L = [f"## {e['date']} {e['league']}: {'CHANGE PROPOSED' if e['changed'] else 'no change'}", "",
         f"Seasons {e['seasons'][0]}-{e['seasons'][-1]}, {e['candidates']} settings tried.", "",
         "| | Settings | Holdout RMSE | Holdout log loss | Tournament log loss |", "|---|---|---|---|---|",
         f"| Current | {fmt(c)} | {c['rmse']:.3f} | {c['log_loss']:.4f} | {c['tourney_log_loss']:.4f} |",
         f"| Best found | {fmt(b)} | {b['rmse']:.3f} | {b['log_loss']:.4f} | {b['tourney_log_loss']:.4f} |", ""]
    L += [f"- {r}" for r in e["reasons"]]
    L.append(f"- {'pass' if e['margin_sd_changed'] else 'no change'}: {e['margin_sd_reason']}")
    if e["changed"]:
        L += ["", f"New settings: `{e['new_settings']}`"]
    return "\n".join(L) + "\n"
