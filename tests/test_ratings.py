"""Ratings recover known team strengths from a synthetic league."""

from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from ncaab import db, ratings

K = 30
RNG = np.random.default_rng(7)
TRUE_O = RNG.normal(0, 6, K)
TRUE_D = RNG.normal(0, 6, K)
TRUE_T = RNG.normal(0, 3, K)
MU, MU_T, H = 105.0, 68.0, 2.5


def synthetic_rows(season=2027, noise=0.0, start=datetime(2026, 11, 3)):
    """Double round robin: every pair plays home and away. Two rows per game."""
    rows, gid = [], 0
    for a in range(K):
        for b in range(K):
            if a == b:
                continue
            gid += 1
            day = start + timedelta(days=gid % 120)
            poss = MU_T + TRUE_T[a] + TRUE_T[b] + RNG.normal(0, noise)
            eff_a = MU + TRUE_O[a] + TRUE_D[b] + H + RNG.normal(0, noise)  # a is home
            eff_b = MU + TRUE_O[b] + TRUE_D[a] - H + RNG.normal(0, noise)
            for team, opp, eff, opp_eff, home in ((a, b, eff_a, eff_b, True),
                                                  (b, a, eff_b, eff_a, False)):
                rows.append({
                    "game_id": gid, "team_id": team, "season": season,
                    "season_type": "regular", "tournament": None, "start_date": day,
                    "team": f"T{team}", "conference": "C1", "opponent_id": opp,
                    "opponent": f"T{opp}", "opponent_conference": "C1",
                    "is_home": home, "neutral_site": False, "conference_game": True,
                    "game_minutes": 40.0, "poss": poss,
                    "pts": eff * poss / 100, "opp_pts": opp_eff * poss / 100,
                    "fgm": 25.0, "fga": 55.0, "fg3m": 8.0, "fg3a": 22.0, "ftm": 12.0,
                    "fta": 16.0, "oreb": 9.0, "dreb": 24.0, "tov": 12.0, "ast": 14.0,
                    "stl": 6.0, "blk": 3.0, "pf": 17.0, "opp_fgm": 24.0, "opp_fga": 56.0,
                    "opp_fg3m": 7.0, "opp_fg3a": 21.0, "opp_ftm": 11.0, "opp_fta": 15.0,
                    "opp_oreb": 10.0, "opp_dreb": 23.0, "opp_tov": 13.0, "opp_ast": 13.0,
                    "opp_stl": 5.0, "opp_blk": 4.0, "opp_pf": 18.0,
                })
    return pd.DataFrame(rows)


@pytest.fixture
def con(tmp_path):
    c = db.connect(tmp_path / "r.duckdb")
    df = synthetic_rows()
    c.register("syn", df)
    c.execute("INSERT INTO team_games BY NAME SELECT * FROM syn")
    c.unregister("syn")
    yield c
    c.close()


def test_noiseless_league_is_recovered(con, monkeypatch):
    monkeypatch.setattr(ratings, "TEMPO_LAMBDA", 1e-6)  # no shrinkage anywhere
    f = ratings.fit(con, 2027, lam=1e-6)
    r = f.ratings.set_index("team_id").sort_index()
    assert f.avg_eff == pytest.approx(MU + TRUE_O.mean() + TRUE_D.mean(), abs=1e-6)
    assert f.hca == pytest.approx(H, abs=1e-6)
    np.testing.assert_allclose(r["adj_o"] - f.avg_eff, TRUE_O - TRUE_O.mean(), atol=1e-6)
    np.testing.assert_allclose(r["adj_d"] - f.avg_eff, TRUE_D - TRUE_D.mean(), atol=1e-6)
    np.testing.assert_allclose(r["adj_t"] - f.avg_tempo, TRUE_T - TRUE_T.mean(), atol=1e-3)
    assert list(r.sort_values("rank")["adj_em"]) == sorted(r["adj_em"], reverse=True)


def test_ridge_shrinks_toward_average(con):
    loose = ratings.fit(con, 2027, lam=1e-6).ratings["adj_em"].std()
    tight = ratings.fit(con, 2027, lam=1e6).ratings["adj_em"].std()
    assert tight < 0.2 * loose


def test_hca_prior_pulls_toward_history():
    df = synthetic_rows()
    teams = np.arange(K)
    w = np.ones(len(df))
    *_, h_free = ratings.fit_efficiency(df, teams, w, lam=250)
    *_, h_prior = ratings.fit_efficiency(df, teams, w, lam=250, hca_prior=10.0)
    assert h_free == pytest.approx(H, abs=0.05)
    assert H < h_prior < 10.0


def test_as_of_limits_games_and_save_replaces(con):
    f = ratings.fit(con, 2027, as_of=date(2026, 12, 1))
    assert f.as_of == date(2026, 12, 1)
    n_all = ratings.fit(con, 2027).n_games
    assert 0 < f.n_games < n_all
    ratings.save(con, f)
    ratings.save(con, f)  # saving twice must not duplicate
    assert con.execute("SELECT count(*) FROM ratings").fetchall()[0][0] == K


def test_profile_view(con):
    p = con.execute("SELECT * FROM team_season_profile WHERE team_id = 0").df().iloc[0]
    assert p["games"] == 2 * (K - 1)
    assert p["efg"] == pytest.approx((25 + 0.5 * 8) / 55)
    assert p["orb_pct"] == pytest.approx(9 / (9 + 23))
    assert p["def_orb_pct"] == pytest.approx(10 / (10 + 24))
