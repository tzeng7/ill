"""Dashboard build: data files, projections at the real venue, per-team pages."""

import json
from datetime import date, datetime

import pandas as pd
import pytest

from ncaab import db, matchup, players, ratings, site

from .test_players import season as box_scores
from .test_ratings import K, synthetic_rows

NOW = datetime(2027, 3, 3, 12)     # synthetic games run Nov 3 - Mar 2


@pytest.fixture
def con(tmp_path):
    c = db.connect(tmp_path / "s.duckdb")
    df = synthetic_rows()
    c.register("syn", df)
    c.execute("INSERT INTO team_games BY NAME SELECT * FROM syn")
    c.unregister("syn")
    ratings.save(c, ratings.fit(c, 2027))
    sched = pd.DataFrame([
        # game_id, start (UTC), neutral, home, away
        (9001, datetime(2027, 3, 4, 0, 0), False, 0, 1),
        (9002, datetime(2027, 3, 5, 1, 0), True, 2, 3),
        (9003, datetime(2027, 3, 20, 23, 0), False, 1, 5),     # beyond 7 days: team page only
        (9004, datetime(2027, 3, 6, 18, 0), False, 4, 999),    # unrated opponent: no projection
    ], columns=["game_id", "start_date", "neutral_site", "home_team_id", "away_team_id"])
    sched["season"], sched["status"], sched["season_type"], sched["tournament"] = 2027, "scheduled", "regular", None
    sched["home_team"] = "T" + sched["home_team_id"].astype(str)
    sched["away_team"] = "T" + sched["away_team_id"].astype(str)
    sched["venue"], sched["city"], sched["state"] = "Arena", "City", "ST"
    c.register("sch", sched)
    c.execute("INSERT INTO schedule BY NAME SELECT * FROM sch")
    c.unregister("sch")
    players.store(c, [b.to_dict() for b in box_scores()])     # team 1's rotation
    yield c
    c.close()


def build(con, tmp_path):
    out = tmp_path / "site"
    summary = site.build(con, 2027, out, now=NOW, injuries=[], fetch_espn=False)
    strict = lambda p: json.loads(p.read_text(), parse_constant=lambda c: pytest.fail(f"{c} in {p.name}"))
    return out, summary, strict


def test_files_and_summary(con, tmp_path):
    out, summary, strict = build(con, tmp_path)
    for f in ("index.html", "app.js", "style.css", "data.json"):
        assert (out / f).exists(), f
    assert summary["teams"] == K and summary["games"] == 3
    data = strict(out / "data.json")
    assert len(data["teams"]) == K and len(list((out / "teams").glob("*.json"))) == K
    assert [t["rank"] for t in data["teams"]] == sorted(t["rank"] for t in data["teams"])
    assert data["espn_injuries"] == []
    assert all(isinstance(t["rank_change"], int) for t in data["teams"])   # a fit 7 days earlier exists


def test_projection_uses_the_venue(con, tmp_path):
    out, _, strict = build(con, tmp_path)
    games = {g["game_id"]: g for g in strict(out / "data.json")["games"]}
    as_of = matchup.latest_as_of(con, 2027)
    fit = con.execute("SELECT avg_eff, avg_tempo, hca FROM rating_fits WHERE season = 2027").fetchall()[0]
    for gid, home, away, site_a in ((9001, 0, 1, 1), (9002, 2, 3, 0)):
        h, a = matchup._side(con, 2027, as_of, home), matchup._side(con, 2027, as_of, away)
        _, margin = matchup.predict(h, a, *fit, site_a)
        p = games[gid]["projection"]
        assert p["margin"] == pytest.approx(margin, abs=0.051)
        assert p["home_win"] == pytest.approx(h.win_prob, abs=0.0006)
    assert games[9004]["projection"] is None
    assert 9003 not in games


def test_team_page(con, tmp_path):
    out, _, strict = build(con, tmp_path)
    t = strict(out / "teams" / "1.json")
    assert [g["game_id"] for g in t["upcoming"]] == [9001, 9003]
    h = [x["as_of"] for x in t["history"]]
    assert h == sorted(h) and h[-1] == str(matchup.latest_as_of(con, 2027))
    status = {p["name"]: p["status"] for p in t["rotation"]}
    assert status["Out Two"] == "out" and status["Steady"] is None
    assert "Bench" in status                      # 6 mpg: listed (over the 5 mpg floor), not flagged
    assert len(t["results"]) == 12 and t["profile"]["team_id"] == 1


def test_bracket_without_a_field_or_past_tournament(con, tmp_path):
    out, _, strict = build(con, tmp_path)
    assert strict(out / "bracket.json") is None          # no brackets/2027.csv, no 2026 NCAA games stored


def test_bad_bracket_file_fails_the_build(con, tmp_path):
    (tmp_path / "brackets").mkdir()
    (tmp_path / "brackets" / "2027.csv").write_text("region,seed,team\nEast,1,T1\nEast,16,Nowhere State\n")
    with pytest.raises(ValueError, match="2027.csv:3"):
        site.build(con, 2027, tmp_path / "site", now=NOW, injuries=[], fetch_espn=False,
                   brackets=tmp_path / "brackets")
