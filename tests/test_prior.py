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


def play(c, rows):
    """rows: (season, day, team_id, athlete_id, minutes), one game each."""
    df = pd.DataFrame(rows, columns=["season", "start_date", "team_id", "athlete_id", "minutes"])
    df["game_id"] = range(900_000, 900_000 + len(df))
    c.register("pl", df)
    c.execute("INSERT INTO player_games BY NAME SELECT * FROM pl")
    c.unregister("pl")


OLD, NEW, LATER = datetime(2026, 1, 5), datetime(2026, 11, 5), datetime(2026, 12, 20)


@pytest.fixture
def rosters(con):
    """Team 1: one player from team 0 (30 min) and one with no past (10 min). Team 2 kept its player.
    Team 3's player from team 0 first plays after the cutoff."""
    play(con, [(2026, OLD, 0, 10, 35), (2026, OLD, 5, 10, 5), (2026, OLD, 2, 20, 30), (2026, OLD, 0, 30, 30),
               (2027, NEW, 1, 10, 30), (2027, NEW, 1, 11, 10), (2027, NEW, 2, 20, 30), (2027, LATER, 3, 30, 30)])
    return con


def test_roster_start_follows_the_players(rosters):
    p = ratings.preseason_prior(rosters, 2027)
    r = ratings.roster_start(rosters, 2027, date(2026, 11, 9), p, 1.0)
    # Player 10 counts for team 0, where he played most; player 11 counts at team 1's own rating.
    np.testing.assert_allclose(r.loc[1], 0.75 * p.loc[0] + 0.25 * p.loc[1])
    np.testing.assert_allclose(r.loc[2], p.loc[2])                  # kept its roster: unchanged
    np.testing.assert_allclose(r.loc[3], p.loc[3])                  # nobody has appeared by the cutoff
    later = ratings.roster_start(rosters, 2027, LATER.date(), p, 1.0)
    np.testing.assert_allclose(later.loc[3], p.loc[0])
    half = ratings.roster_start(rosters, 2027, date(2026, 11, 9), p, 0.5)
    np.testing.assert_allclose(half.loc[1], 0.5 * p.loc[1] + 0.5 * r.loc[1])


def test_roster_start_without_box_scores_is_last_season(con):
    p = ratings.preseason_prior(con, 2027)
    pd.testing.assert_frame_equal(ratings.roster_start(con, 2027, date(2026, 11, 9), p, 0.75), p)
    play(con, [(2027, NEW, 1, 10, 30)])                             # this season's only: still nobody's past
    np.testing.assert_allclose(ratings.roster_start(con, 2027, date(2026, 11, 9), p, 0.75).loc[p.index], p)


def test_roster_player_from_an_unrated_team_counts_as_average(con):
    play(con, [(2026, OLD, 777, 10, 30), (2027, NEW, 1, 10, 30)])
    p = ratings.preseason_prior(con, 2027)
    r = ratings.roster_start(con, 2027, date(2026, 11, 9), p, 1.0)
    np.testing.assert_allclose(r.loc[1], 0.0)


def test_fit_uses_the_roster_share_of_the_league(rosters, monkeypatch):
    early = date(2026, 11, 9)
    def em(share):
        monkeypatch.setattr(ratings, "ROSTER_SHARE", share)
        return ratings.fit(rosters, 2027, as_of=early, lam=1e7, prior_regress=1.0).ratings.set_index("team_id")["adj_em"]
    own, moved = em(0.0), em(1.0)
    p = ratings.preseason_prior(rosters, 2027)
    want = 0.75 * ((p.o - p.d)[0] - (p.o - p.d)[1])
    assert (moved - own)[1] - (moved - own)[2] == pytest.approx(want, abs=0.05)
    assert ratings.fit(rosters, 2027, as_of=early, prior_regress=0).prior_regress == 0     # no prior: no roster start


def lines(c, rows):
    """rows: (season, day, team_id, athlete_id, minutes, game score), one game each."""
    df = pd.DataFrame(rows, columns=["season", "start_date", "team_id", "athlete_id", "minutes", "game_score"])
    df["game_id"] = range(800_000, 800_000 + len(df))
    c.register("ln", df)
    c.execute("INSERT INTO player_lines BY NAME SELECT * FROM ln")
    c.unregister("ln")


EARLY, OLDER = date(2026, 11, 9), datetime(2025, 1, 5)


def test_player_start_credits_production_above_the_old_team(con):
    # Team 0 last season: player 10 at 40 per 40 minutes, player 11 at 20; the team's average is 30.
    lines(con, [(2026, OLD, 0, 10, 200, 200.0), (2026, OLD, 0, 11, 200, 100.0), (2027, NEW, 1, 10, 30, 1.0)])
    p = ratings.preseason_prior(con, 2027)
    r = ratings.player_start(con, 2027, EARLY, p, 1.0, 4.0, 1)
    # +10 above the team, halved for 200 minutes, x 4 = 20 net: 10 on offense, 10 on defense (lower is better).
    np.testing.assert_allclose(r.loc[1], p.loc[0] + [10.0, -10.0, 0.0])
    np.testing.assert_allclose(r.loc[5], p.loc[5])                  # nobody has played there: unchanged
    np.testing.assert_allclose(ratings.player_start(con, 2027, EARLY, p, 1.0, 0.0, 1).loc[1], p.loc[0])


def test_player_start_looks_back_past_a_missed_season(con):
    two_ago = synthetic_rows(season=2025, start=datetime(2024, 11, 4))
    two_ago["game_id"] += 200_000
    load(con, two_ago)
    lines(con, [(2025, OLDER, 3, 10, 300, 150.0), (2026, OLD, 4, 10, 20, 90.0),        # hurt after 20 minutes
                (2025, OLDER, 3, 11, 300, 150.0), (2026, OLD, 2, 11, 300, 150.0),      # played last season
                (2027, NEW, 1, 10, 30, 1.0), (2027, NEW, 6, 11, 30, 1.0)])
    p, older = ratings.preseason_prior(con, 2027), ratings.preseason_prior(con, 2026)
    r = ratings.player_start(con, 2027, EARLY, p, 1.0, 5.0, 3)
    np.testing.assert_allclose(r.loc[1], older.loc[3])              # judged on 2025, not the 20 minutes
    np.testing.assert_allclose(r.loc[6], p.loc[2])                  # the latest season counts, not the older one
    np.testing.assert_allclose(ratings.player_start(con, 2027, EARLY, p, 1.0, 5.0, 1).loc[1], p.loc[1])


def test_player_start_ignores_unrated_seasons_freshmen_and_later_games(con):
    lines(con, [(2024, datetime(2024, 1, 5), 3, 10, 300, 150.0), (2027, NEW, 1, 10, 30, 1.0),   # 2024: no games stored
                (2027, NEW, 2, 12, 30, 99.0),                                                    # freshman
                (2026, OLD, 0, 13, 300, 150.0), (2027, LATER, 5, 13, 30, 1.0)])                   # debuts later
    p = ratings.preseason_prior(con, 2027)
    r = ratings.player_start(con, 2027, EARLY, p, 1.0, 5.0, 3)
    np.testing.assert_allclose(r.loc[p.index], p)
    np.testing.assert_allclose(ratings.player_start(con, 2027, LATER.date(), p, 1.0, 5.0, 3).loc[5], p.loc[0])


def test_season_end_is_recomputed_when_the_games_change(con):
    a = ratings._season_end(con, 2026)
    pd.testing.assert_frame_equal(a, ratings.preseason_prior(con, 2027))
    assert ratings._season_end(con, 2026) is a
    con.execute("UPDATE team_games SET pts = pts + 30 WHERE season = 2026 AND team_id = 0")
    assert ratings._season_end(con, 2026).loc[0, "o"] > a.loc[0, "o"] + 5


def test_fit_uses_player_start_only_with_a_credit(con, monkeypatch):
    lines(con, [(2026, OLD, 0, 10, 200, 200.0), (2027, NEW, 1, 10, 30, 1.0)])
    monkeypatch.setattr(ratings, "ROSTER_SHARE", 1.0)
    def em(credit):
        monkeypatch.setattr(ratings, "ROSTER_CREDIT", credit)
        f = ratings.fit(con, 2027, as_of=EARLY, lam=1e7, prior_regress=1.0)
        return f.ratings.set_index("team_id")["adj_em"]
    p = ratings.preseason_prior(con, 2027)
    moved = (p.loc[0, "o"] - p.loc[0, "d"]) - (p.loc[1, "o"] - p.loc[1, "d"])
    assert abs((em(5.0) - em(0.0))[1] - moved) < 0.5              # player_games is empty: no credit, no move
