"""Report card: data checks catch bad rows; NET parsing and name matching; grading the shown projection."""

import json
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from ncaab import backtest as bt
from ncaab import db, lineratings, lines, ratings, report, site

from .test_ratings import synthetic_rows


def test_data_checks_pass_then_catch_a_score_mismatch(tmp_path):
    con = db.connect(tmp_path / "r.duckdb")
    df = synthetic_rows()
    con.register("syn", df)
    con.execute("INSERT INTO team_games BY NAME SELECT * FROM syn")
    ok = {c["check"]: c["ok"] for c in report.data_checks(con, 2027)}
    assert all(ok.values()), ok
    con.execute("UPDATE team_games SET pts = pts + 1 WHERE game_id = 1 AND team_id = 0")
    bad = {c["check"]: c for c in report.data_checks(con, 2027)}
    assert not bad["Scores that differ between the two sides"]["ok"]
    assert bad["Scores that differ between the two sides"]["value"] == 2      # both rows disagree


HTML = """<html><body><table class="sticky"><thead><tr><th>Rank</th><th>School</th><th>Record</th></tr></thead>
<tbody><tr><td>1</td><td>Michigan St.</td><td>9-1</td></tr>
<tr><td>2</td><td>Southern California</td><td>8-2</td></tr>
<tr><td>3</td><td>Miami (OH)</td><td>7-1</td></tr>
<tr><td>4</td><td>St. Thomas (MN)</td><td>5-5</td></tr></tbody></table>
<table><tr><td>not this one</td></tr></table></body></html>"""


def test_parse_net_and_match_names():
    net = report.parse_net(HTML)
    assert net["Rank"].tolist() == [1, 2, 3, 4] and net["School"].iloc[0] == "Michigan St."
    ours = pd.DataFrame({"team_id": [1, 2, 3, 4, 5],
                         "team": ["Michigan State", "USC", "Miami (OH)", "St. Thomas", "Miami"]})
    assert report.match_names(net["School"], ours).tolist() == [1, 2, 3, 4]   # not Miami (FL)


# --- Grading the shown projection -------------------------------------------------------

@pytest.fixture
def con(tmp_path):
    """Synthetic season with a noisy closing line on every game but game 5."""
    c = db.connect(tmp_path / "s.duckdb")
    df = synthetic_rows()
    df["neutral_site"] = df["game_id"] % 5 == 0
    c.register("syn", df)
    c.execute("INSERT INTO team_games BY NAME SELECT * FROM syn")
    home = df[df["is_home"] & (df["game_id"] != 5)]
    noise = np.random.default_rng(1).normal(0, 1.4, (2, len(home)))    # real lines scatter about this much
    ln = pd.DataFrame({"game_id": home["game_id"], "provider": "x", "season": 2027, "start_date": home["start_date"],
                       "home_team_id": home["team_id"], "away_team_id": home["opponent_id"],
                       "spread": -(home["pts"] - home["opp_pts"]) + noise[0],
                       "over_under": home["pts"] + home["opp_pts"] + noise[1]})
    c.register("ln", ln)
    c.execute("INSERT INTO lines BY NAME SELECT * FROM ln")
    yield c
    c.close()


@pytest.mark.parametrize("league", ["men", "women"])
def test_shown_projection_matches_the_site(con, league):
    d = date(2027, 1, 20)
    p = bt.season_to_date(con, 2027, start=d, end=d, prior_regress=0, shown_for=league)
    f = ratings.fit(con, 2027, as_of=d - timedelta(days=1), prior_regress=0)
    lf = lineratings.fit(con, 2027, d - timedelta(days=1))
    rt = f.ratings.set_index("team_id", drop=False)
    fit = {"avg_eff": f.avg_eff, "avg_tempo": f.avg_tempo, "hca": f.hca}
    games = con.execute("SELECT game_id, team_id, opponent_id, neutral_site FROM team_games WHERE is_home").df().set_index("game_id")
    sides = set()
    for r in p.itertuples():
        g = games.loc[r.game_id]
        want = site.project(rt.loc[g["team_id"]], rt.loc[g["opponent_id"]], fit, bool(g["neutral_site"]), lf, league=league)
        sign = 1 if g["team_id"] == r.team_id else -1
        sides.add((sign, bool(g["neutral_site"])))
        assert sign * r.shown_margin == pytest.approx(want["margin"], abs=0.051)      # the site rounds
        assert r.shown_total == pytest.approx(want["total"], abs=0.051)
        assert (r.shown_p_win if sign > 0 else 1 - r.shown_p_win) == pytest.approx(want["home_win"], abs=0.00051)
    assert {(1, False), (-1, False)} <= sides                 # both home and road rows were checked


def test_shown_projection_never_sees_the_days_own_lines(con):
    d = date(2027, 1, 20)
    run = lambda: bt.season_to_date(con, 2027, start=d, end=d, prior_regress=0, shown_for="men")["shown_margin"].tolist()
    before = run()
    con.execute("UPDATE lines SET spread = spread + 50, over_under = 300 WHERE start_date::DATE >= ?", [d])
    assert run() == pytest.approx(before, abs=1e-9)           # row order moves the last digit
    con.execute("UPDATE lines SET spread = spread + 50 WHERE start_date::DATE < ? AND home_team_id = 1", [d])
    assert run() != pytest.approx(before, abs=1e-3)           # earlier lines do count


def test_accuracy_compares_the_shown_projection_with_the_line(con):
    a = report.accuracy(con, 2027, "men", 11.4, date(2027, 2, 15))
    v = a["vs_line"]
    assert a["graded"] == "shown" and v["games"] <= a["all"]["games"]
    assert v["line_rmse"] == pytest.approx(1.4, abs=0.2)        # the line's planted noise: sides line up
    assert v["line_total_rmse"] == pytest.approx(1.4, abs=0.2)
    assert v["gap"] == pytest.approx(v["rmse"] - v["line_rmse"], abs=0.002)
    w, l, push = v["ats"]
    assert w + l + push == v["games"] and v["repaired"] == 0
    assert f"against the spread {w}-{l}-{push}" in report.text({"league": "men", "season": 2027, "run_at": "", "checks": [], "accuracy": a})
    assert "vs closing line" in report.text({"league": "men", "season": 2027, "run_at": "", "checks": [], "accuracy": a})


def test_no_lines_means_no_comparison(con):
    con.execute("DELETE FROM lines")
    a = report.accuracy(con, 2027, "women", 11.8, date(2027, 2, 15))
    assert a["vs_line"] is None and a["all"]["games"] > 100


def test_history_marks_reports_that_scored_the_stats_model(con):
    old = {"league": "men", "season": 2027, "checks": [],
           "accuracy": {"all": {"rmse": 12.3, "log_loss": 0.5, "favorite_won": 0.72}, "recent": None}}
    new = {**old, "accuracy": {**old["accuracy"], "graded": "shown", "vs_line": {"gap": 0.1}}}
    for day, rep in ((1, old), (2, new)):
        con.execute("INSERT INTO model_reports VALUES (?, 'men', 2027, ?)", [datetime(2027, 1, day), json.dumps(rep)])
    h = report.history(con, 2027)
    assert [x["stats_only"] for x in h] == [True, False] and [x["gap"] for x in h] == [None, 0.1]


def test_spread_record_counts_the_preferred_side():
    n = 24                                                       # we say +5, the line says +2: we take `team`
    p = pd.DataFrame({"pred_margin": 5.0, "line_margin": 2.0, "stats_margin": 5.0, "shown_total": 140.0, "total": 140.0,
                      "over_under": np.nan, "swapped": 0, "margin": [3.0] * 12 + [1.0] * 9 + [2.0] * 3}, index=range(n))
    assert report.vs_line(p)["ats"] == [12, 9, 3]
    away = p.assign(pred_margin=-5.0)                            # the other side: wins and losses trade places
    assert report.vs_line(away)["ats"] == [9, 12, 3]


def swap(con, game_id):
    con.execute("UPDATE lines SET spread = -spread WHERE game_id = ?", [game_id])


def biggest(con, neutral):
    return con.execute("""SELECT l.game_id, l.spread FROM lines l JOIN team_games g ON g.game_id = l.game_id AND g.is_home
                          WHERE g.neutral_site = ? ORDER BY abs(l.spread) DESC LIMIT 1""", [neutral]).fetchone()


@pytest.mark.parametrize("neutral", [True, False])
def test_a_swapped_line_is_turned_around_everywhere(con, neutral):
    gid, spread = biggest(con, neutral)
    assert not lineratings.repair(con, 2027)["swapped"].any()    # clean lines are left alone
    before = lineratings.fit(con, 2027, date(2027, 3, 1)).ratings
    swap(con, gid)
    b = lineratings.repair(con, 2027).set_index("game_id")
    assert b.index[b["swapped"]].tolist() == [gid] and b.at[gid, "line"] == pytest.approx(-spread)
    assert lineratings.fit(con, 2027, date(2027, 3, 1)).ratings.to_numpy() == pytest.approx(before.to_numpy())
    c = lines.consensus(con, [2027]).set_index("game_id")
    assert c.at[gid, "spread"] == pytest.approx(spread) and c["swapped"].sum() == 1
    assert con.execute("SELECT spread FROM lines WHERE game_id = ?", [gid]).fetchone()[0] == pytest.approx(-spread)   # stored data untouched


def test_repair_ignores_final_scores(con):
    swap(con, biggest(con, True)[0])
    before = lineratings.repair(con, 2027)
    con.execute("UPDATE team_games SET pts = 200 - pts, opp_pts = 200 - opp_pts")
    pd.testing.assert_frame_equal(before, lineratings.repair(con, 2027))
