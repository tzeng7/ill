"""Preseason prior: last season's ratings as the starting point."""

from datetime import date, datetime

import numpy as np
import pandas as pd
import pytest

from ncaab import backtest as bt
from ncaab import db, ratings

from .test_ratings import K, TRUE_D, TRUE_O, TRUE_T, synthetic_rows


def load(c, df):
    c.register("syn", df)
    c.execute("INSERT INTO team_games BY NAME SELECT * FROM syn")
    c.unregister("syn")


@pytest.fixture
def con(tmp_path):
    """Season 2026: full noiseless league. Season 2027: only one week of games."""
    c = db.connect(tmp_path / "p.duckdb")
    last = synthetic_rows(season=2026, start=datetime(2025, 11, 3))
    last["game_id"] += 100_000
    load(c, last)
    load(c, synthetic_rows(season=2027, noise=8.0))
    yield c
    c.close()


def test_no_prior_without_last_season(con):
    assert ratings.preseason_prior(con, 2026) is None
    f = ratings.fit(con, 2026, prior_regress=0.8)
    assert f.prior_regress == 0.0
    assert f.ridge_lambda == ratings.EFF_LAMBDA_NO_PRIOR


def test_prior_is_last_season_relative_rating(con):
    p = ratings.preseason_prior(con, 2027).sort_index()
    last = ratings.fit(con, 2026, prior_regress=0.0)
    r = last.ratings.set_index("team_id").sort_index()
    np.testing.assert_allclose(p["o"], r["adj_o"] - last.avg_eff)
    np.testing.assert_allclose(p["d"], r["adj_d"] - last.avg_eff)
    np.testing.assert_allclose(p["t"], r["adj_t"] - last.avg_tempo)
    # And last season's noiseless league is recovered up to light shrinkage.
    assert np.corrcoef(p["o"], TRUE_O)[0, 1] > 0.999


def test_strong_prior_holds_ratings_at_last_season(con):
    early = date(2026, 11, 9)   # a week of 2027 games
    held = ratings.fit(con, 2027, as_of=early, lam=1e7, prior_regress=1.0)
    flat = ratings.fit(con, 2027, as_of=early, lam=1e7, prior_regress=0.0)
    r = held.ratings.set_index("team_id").sort_index()
    np.testing.assert_allclose(r["adj_o"] - held.avg_eff, TRUE_O - TRUE_O.mean(), atol=0.5)
    assert flat.ratings["adj_em"].abs().max() < 0.1     # no prior: everyone average
    half = ratings.fit(con, 2027, as_of=early, lam=1e7, prior_regress=0.5)
    assert half.ratings["adj_em"].std() == pytest.approx(0.5 * held.ratings["adj_em"].std(), rel=0.02)
    assert held.ridge_lambda == 1e7 and held.prior_regress == 1.0


def test_prior_fades_as_games_accumulate(con):
    early, late = date(2026, 11, 9), date(2027, 3, 1)
    def gap(as_of):
        a = ratings.fit(con, 2027, as_of=as_of, prior_regress=0.8).ratings.set_index("team_id")
        b = ratings.fit(con, 2027, as_of=as_of, prior_regress=0.0, lam=ratings.EFF_LAMBDA).ratings.set_index("team_id")
        return (a["adj_em"] - b["adj_em"]).abs().mean()
    assert gap(late) < 0.25 * gap(early)


def test_new_team_starts_at_average(con):
    """A team with no games last season is pulled toward average, not toward NaN."""
    g = synthetic_rows(season=2027).query("team_id in (0, 1) and opponent_id in (0, 1)").copy()
    g = g.replace({"team_id": {1: 999}, "opponent_id": {1: 999}})
    g["game_id"] += 500_000
    load(con, g)
    f = ratings.fit(con, 2027, as_of=date(2026, 11, 9), lam=1e7, prior_regress=1.0)
    r = f.ratings.set_index("team_id")
    assert not r[["adj_o", "adj_d", "adj_t"]].isna().any().any()
    assert abs(r.at[999, "adj_em"]) < 0.1                 # held at average
    assert abs(r.at[0, "adj_em"]) > 1.0                   # held at last season


def test_cutoff_date_crosses_new_year():
    assert bt.cutoff_date(2027, 11, 25) == date(2026, 11, 25)
    assert bt.cutoff_date(2027, 1, 10) == date(2027, 1, 10)
