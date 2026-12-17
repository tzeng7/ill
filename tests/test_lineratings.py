from datetime import date

import numpy as np
import pandas as pd
import pytest

from ncaab import lineratings as LR

TRUE = {1: 10.0, 2: 4.0, 3: 0.0, 4: -6.0}


def schedule(n_rounds=6, hca=3.0, neutral_every=4):
    rows, gid = [], 0
    pairs = [(a, b) for a in TRUE for b in TRUE if a != b]
    for r in range(n_rounds):
        for h, a in pairs:
            gid += 1
            neutral = gid % neutral_every == 0
            rows.append({"game_id": gid, "home_team_id": h, "away_team_id": a,
                         "date": pd.Timestamp(2027, 1, 1) + pd.Timedelta(days=r), "neutral_site": neutral,
                         "line": TRUE[h] - TRUE[a] + (0 if neutral else hca)})
    return pd.DataFrame(rows)


def test_solve_recovers_ratings_and_home_edge():
    r, hca = LR.solve(schedule(), date(2027, 1, 7), pd.Series(dtype=float), lam=1e-6, half_life=None)
    gaps = {t: r[t] - r[3] for t in TRUE}
    assert gaps == pytest.approx({t: v - TRUE[3] for t, v in TRUE.items()}, abs=1e-4)
    assert hca == pytest.approx(3.0, abs=1e-4)


def test_no_games_returns_the_prior_and_ridge_shrinks_toward_it():
    prior = pd.Series({1: 2.0, 2: -2.0})
    r, hca = LR.solve(schedule().iloc[0:0], date(2027, 1, 1), prior)
    assert r.to_dict() == {1: 2.0, 2: -2.0} and hca == 0.0
    one = schedule().iloc[:1]                       # a single game: strong pull toward the prior
    loose, _ = LR.solve(one, date(2027, 1, 2), prior.reindex(TRUE).fillna(0), lam=1e-3)
    tight, _ = LR.solve(one, date(2027, 1, 2), prior.reindex(TRUE).fillna(0), lam=100)
    assert abs(tight[3] - 0.0) < abs(loose[3] - 0.0) + 1e-9 and abs(tight[1] - 2.0) < 0.1


def test_blend_and_fallback():
    lf = LR.LineFit(2027, date(2027, 1, 1), pd.Series({1: 5.0, 2: 1.0}), 3.0, 10)
    assert LR.line_margin(lf, 1, 2, neutral=False) == 7.0
    assert LR.line_margin(lf, 1, 2, neutral=True) == 4.0
    assert LR.line_margin(lf, 1, 99, neutral=True) is None
    assert LR.line_margin(None, 1, 2, neutral=True) is None
    assert LR.blend(10.0, 4.0) == 7.0
    assert LR.blend(10.0, None) == 10.0
    assert LR.win_prob(0.0) == 0.5 and LR.win_prob(LR.BLEND_SD) == pytest.approx(0.8413, abs=1e-4)


TOT = {1: 6.0, 2: 2.0, 3: -1.0, 4: -7.0}


def test_solve_totals_recovers_ratings_and_average():
    df = schedule().drop(columns="line")
    df["line"] = [140.0 + TOT[h] + TOT[a] for h, a in zip(df.home_team_id, df.away_team_id)]
    r, mu = LR.solve_totals(df, date(2027, 1, 7), pd.Series(dtype=float), mu0=130.0, lam=1e-6, half_life=None)
    # mu and a shift of every rating trade off, so check gaps and predicted totals
    assert {t: r[t] - r[3] for t in TOT} == pytest.approx({t: v - TOT[3] for t, v in TOT.items()}, abs=0.01)
    pred = mu + r[df.home_team_id].to_numpy() + r[df.away_team_id].to_numpy()
    assert pred == pytest.approx(df["line"].to_numpy(), abs=0.02)
    r0, mu0 = LR.solve_totals(df.iloc[0:0], date(2027, 1, 1), pd.Series({1: 3.0}), mu0=135.0)
    assert r0.to_dict() == {1: 3.0} and mu0 == 135.0     # no games: the prior


def test_line_total_and_blend_total():
    lf = LR.LineFit(2027, date(2027, 1, 1), pd.Series({1: 5.0, 2: 1.0}), 3.0, 10,
                    tot=pd.Series({1: 4.0, 2: -2.0}), tot_mu=140.0)
    assert LR.line_total(lf, 1, 2) == 142.0
    assert LR.line_total(lf, 1, 99) is None
    assert LR.line_total(LR.LineFit(2027, date(2027, 1, 1), pd.Series({1: 5.0}), 3.0, 1), 1, 1) is None
    assert LR.blend_total(150.0, 142.0) == pytest.approx(146.0)
    assert LR.blend_total(150.0, None) == 150.0
