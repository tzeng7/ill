"""Opponent-adjusted profiles: recovery, percentile direction, matchup data."""

import json
from datetime import date

import numpy as np
import pytest

from ncaab import db, matchup, profile, ratings

from .test_ratings import K, synthetic_rows

RNG = np.random.default_rng(11)
TOV_OFF = RNG.normal(0, 0.025, K)   # turnover rate added by the offense (per possession)
TOV_DEF = RNG.normal(0, 0.025, K)   # turnover rate added by the defense


@pytest.fixture
def con(tmp_path):
    df = synthetic_rows()
    # Turnovers depend on both the offense and the defense; the row team is on offense.
    df["tov"] = df["poss"] * (0.18 + TOV_OFF[df["team_id"]] + TOV_DEF[df["opponent_id"]])
    opp = df.set_index(["game_id", "team_id"])["tov"]
    df["opp_tov"] = opp.loc[list(zip(df["game_id"], df["opponent_id"]))].to_numpy()
    c = db.connect(tmp_path / "f.duckdb")
    c.register("syn", df)
    c.execute("INSERT INTO team_games BY NAME SELECT * FROM syn")
    c.unregister("syn")
    ratings.save(c, ratings.fit(c, 2027))
    yield c
    c.close()


def test_adjusted_recovers_offense_and_defense_effects(con):
    t, mus = profile.adjusted(con, 2027, date(2027, 4, 1))
    t = t.sort_index()
    # Noiseless additive rates: recovered up to light ridge shrinkage.
    assert np.corrcoef(t["tov_pct_off"], TOV_OFF)[0, 1] > 0.999
    assert np.corrcoef(t["tov_pct_def"], TOV_DEF)[0, 1] > 0.999
    assert mus["tov_pct"] == pytest.approx(0.18 + TOV_OFF.mean() + TOV_DEF.mean(), abs=1e-3)


def test_percentile_direction(con):
    t, _ = profile.adjusted(con, 2027, date(2027, 4, 1))
    # Fewest turnovers committed = best offense; most forced = best defense.
    assert t["tov_pct_off_pct"].idxmax() == t["tov_pct_off"].idxmin()
    assert t["tov_pct_def_pct"].idxmax() == t["tov_pct_def"].idxmax()


def test_team_profile_lists_and_json(con):
    as_of = matchup.latest_as_of(con, 2027)
    p = profile.team_profile(con, 2027, as_of, 0)
    json.dumps(p)
    assert all(x["pctile"] >= profile.STRENGTH_PCT and x["kind"] == "strength" for x in p["strengths"])
    assert all(x["pctile"] <= profile.WEAKNESS_PCT for x in p["weaknesses"])
    assert all(1 <= x["pctile"] <= 100 for x in p["stats"])
    assert len(p["stats"]) == 2 * len(profile.STATS) + 1


def test_head_to_head_expected_is_additive(con):
    t, mus = profile.adjusted(con, 2027, date(2027, 4, 1))
    rows = profile.head_to_head(t, mus, 3, 7)
    assert len(rows) == 2 * len(profile.STATS)
    r = next(x for x in rows if x["offense_team_id"] == 3 and x["key"] == "tov_pct")
    assert r["expected"] == pytest.approx(t.at[3, "tov_pct_off"] + t.at[7, "tov_pct_def"] - mus["tov_pct"], abs=1e-4)


def test_matchup_data_is_json(con):
    m = matchup.matchup(con, "T1", "T2", 2027)
    d = matchup.matchup_data(con, m)
    s = json.dumps(d)
    assert d["a"]["team"] == "T1" and d["b"]["team"] == "T2"
    assert {r["offense"] for r in d["head_to_head"]} == {"T1", "T2"}
    assert d["projection"]["a"]["win_prob"] + d["projection"]["b"]["win_prob"] == pytest.approx(1, abs=1e-3)
