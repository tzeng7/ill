"""Dashboard build: data files, projections at the real venue, per-team pages."""

import json
from datetime import date, datetime

import pandas as pd
import pytest

from ncaab import db, matchup, players, ratings, site

from .test_players import last_season_box, season as box_scores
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
    summary = site.build(con, 2027, out, now=NOW, injuries=[], fetch_espn=False, fetch_odds=False)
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
        site.build(con, 2027, tmp_path / "site", now=NOW, injuries=[], fetch_espn=False, fetch_odds=False,
                   brackets=tmp_path / "brackets")


def test_stored_pinnacle_odds_reach_game_rows(con, tmp_path):
    from ncaab import odds
    from .test_odds import market, matchup as pm
    snap = odds.parse([pm(1, "T1", "T0", start="2027-03-04T00:00:00Z")],      # listed reversed
                      [market(1, "spread", [("home", -2.5, -110), ("away", 2.5, -110)]),
                       market(1, "total", [("over", 140.5, -105), ("under", 140.5, -115)])],
                      datetime(2027, 3, 3, 6))
    con.register("snap", snap)
    con.execute("INSERT INTO odds BY NAME SELECT * FROM snap")
    con.execute("INSERT INTO odds_fetches VALUES ('2027-03-03 06:00', true, 1)")
    out, summary, strict = build(con, tmp_path)
    data = strict(out / "data.json")
    games = {g["game_id"]: g for g in data["games"]}
    assert games[9001]["odds"]["spread"] == 2.5 and games[9001]["odds"]["total"] == 140.5
    assert games[9002]["odds"] is None
    assert data["odds"]["games"] == 1 and data["odds"]["fetched_at"].startswith("2027-03-03T06:00")
    team0 = strict(out / "teams" / "0.json")
    assert team0["upcoming"][0]["odds"]["spread"] == 2.5
    assert summary["odds"] == "off"


def test_projections_average_in_line_ratings_when_lines_exist(con, tmp_path):
    from ncaab import blowout, lineratings
    g = con.execute("SELECT game_id, season, start_date, team_id, opponent_id, pts - opp_pts AS m "
                    "FROM d1_team_games WHERE is_home").df()
    lines = pd.DataFrame({"game_id": g.game_id, "provider": "book", "season": g.season, "start_date": g.start_date,
                          "home_team_id": g.team_id, "away_team_id": g.opponent_id, "spread": -g.m * 0.5,
                          "over_under": 140.0 + g.team_id - g.opponent_id * 0.5})
    con.register("ln", lines)
    con.execute("INSERT INTO lines BY NAME SELECT * FROM ln")
    out, summary, strict = build(con, tmp_path)
    assert summary["line_games"] == len(lines)
    as_of = matchup.latest_as_of(con, 2027)
    lf = lineratings.fit(con, 2027, as_of)
    p = {x["game_id"]: x for x in strict(out / "data.json")["games"]}[9001]["projection"]
    line = lineratings.line_margin(lf, 0, 1, neutral=False)
    assert p["line_margin"] == pytest.approx(line, abs=0.051)
    raw = (p["stats_margin"] + line) / 2
    assert p["margin"] == pytest.approx(blowout.widen(raw, "men"), abs=0.07)
    assert p["home_win"] == pytest.approx(lineratings.win_prob(raw), abs=0.003)   # before widening
    assert p["home_pts"] - p["away_pts"] == pytest.approx(p["margin"], abs=0.11)
    tot = lineratings.line_total(lf, 0, 1)
    assert p["line_total"] == pytest.approx(tot, abs=0.051)
    assert p["total"] == pytest.approx((p["stats_total"] + tot) / 2, abs=0.06)
    assert p["home_pts"] + p["away_pts"] == pytest.approx(p["total"], abs=0.11)
    data = strict(out / "data.json")
    assert data["model"]["blend_sd"] == lineratings.BLEND_SD
    assert data["model"]["tot_weight"] == lineratings.TOT_WEIGHT and data["model"]["tot_mu"] is not None
    assert (data["model"]["stretch_c"], data["model"]["stretch_k"]) == blowout.STRETCH["men"]
    assert all(t["lr"] is not None and t["lt"] is not None for t in data["teams"])
    assert strict(out / "teams" / "0.json")["lt"] is not None      # the matchup page reads it from here


def test_assets_are_versioned_by_content(con, tmp_path):
    import hashlib
    out, _, _ = build(con, tmp_path)
    page = (out / "index.html").read_text()
    for name in site.ASSETS:
        v = hashlib.sha256((out / name).read_bytes()).hexdigest()[:10]
        assert f"{name}?v={v}" in page
    assert 'src="app.js"' not in page and 'href="style.css"' not in page


def test_team_pages_carry_player_cards_and_allowed_rates(con, tmp_path):
    out, _, strict = build(con, tmp_path)
    t = strict(out / "teams" / "1.json")
    names = [p["name"] for p in t["players"]]
    assert "Steady" in names
    assert "Bench" not in names and "Newcomer" not in names       # 6 minutes a game; 2 games
    for p in t["players"]:
        pcts = [s["pctile"] for s in p["specialties"]]
        assert pcts == sorted(pcts, reverse=True) and all(0 <= x <= 100 for x in pcts)
        assert p["regression"] is None                             # no last season
    assert set(t["allowed"]) == set(players.ALLOWED)
    assert all(v["f"] > 0 and 1 <= v["rank"] <= K for v in t["allowed"].values())
    m = strict(out / "data.json")["model"]
    assert m["pass_through"] == players.PASS_THROUGH and m["n_teams"] == K


def test_slow_start_shooter_is_due_to_heat_up(con, tmp_path):
    players.store(con, [last_season_box(8000 + i, i + 1).to_dict() for i in range(5)])   # 45% on 100 attempts
    out, _, strict = build(con, tmp_path)
    cards = {p["name"]: p for p in strict(out / "teams" / "1.json")["players"]}
    steady = cards["Steady"]                                       # 2 of 6 a game this season
    assert steady["prev_fg3_pct"] == 0.45 and steady["fg3_pct"] == pytest.approx(0.333, abs=1e-3)
    assert steady["fg3_pct_blend"] == pytest.approx((12 + 45) / (36 + 100), abs=1e-3)
    assert steady["regression"]["dir"] == "up" and steady["regression"]["label"] == "Cold start"
    assert steady["prev_fg3_pct"] > steady["regression"]["est"] > steady["fg3_pct"]           # between the seasons
    assert cards["Cut"]["regression"] is None                     # no last season
    luck = strict(out / "teams" / "1.json")["luck"]
    assert set(luck) == {"opp_fg3_pct", "d1_fg3_pct", "games", "lucky_pts"}
    assert (luck["lucky_pts"] > 0) == (luck["opp_fg3_pct"] < luck["d1_fg3_pct"])


def test_women_build_uses_its_own_spread_and_label(con, tmp_path):
    men, _, strict = build(con, tmp_path)
    out = tmp_path / "w"
    site.build(con, 2027, out, now=NOW, injuries=[], fetch_espn=False, fetch_odds=False,
               brackets=tmp_path / "no_brackets", league="women", margin_sd=20.0)
    d_m, d_w = strict(men / "data.json"), strict(out / "data.json")
    assert d_m["league"] == "men" and d_w["league"] == "women"
    assert d_w["model"]["margin_sd"] == 20.0
    g_m = {g["game_id"]: g["projection"] for g in d_m["games"]}
    g_w = {g["game_id"]: g["projection"] for g in d_w["games"]}
    p_m, p_w = g_m[9001], g_w[9001]
    assert p_w["margin"] == p_m["margin"]                   # same ratings, same margin
    z = p_m["margin"] / 20.0                                # wider spread: closer to a coin flip
    assert p_w["home_win"] == pytest.approx(0.5 * (1 + __import__("math").erf(z / 2 ** 0.5)), abs=0.0006)
    assert abs(p_w["home_win"] - 0.5) < abs(p_m["home_win"] - 0.5)


def test_recaps_are_built_and_linked_from_team_results(con, tmp_path):
    from ncaab import pbp, recap
    from .test_recap import AWAY, HOME, game as espn_game
    home, away, start = con.execute("""SELECT team_id, opponent_id, start_date FROM team_games
        WHERE season = 2027 AND is_home AND NOT neutral_site ORDER BY start_date DESC LIMIT 1""").fetchone()
    con.execute("INSERT INTO teams VALUES (2027, ?, 'Alpha', 'ALP', 'C'), (2027, ?, 'Beta', 'BET', 'C')", [away, home])
    g = espn_game()
    g["header"]["competitions"][0]["date"] = start.isoformat() + "Z"
    con.execute("""INSERT INTO lines (game_id, provider, season, start_date, home_team_id, away_team_id, spread)
                   VALUES (1, 'x', 2027, ?, ?, ?, -4.5)""", [start, home, away])
    head, rows = pbp._rows(g, 2027, start.date())
    pbp.store(con, [head, {**head, "espn_game_id": "bad"}], rows)
    recap.store(con, [("9", recap.extract(g)), ("bad", {"id": "bad", "teams": [], "shots": []})])
    out, summary, strict = build(con, tmp_path)
    assert (summary["recaps"], summary["recaps_failed"]) == (1, ["bad"])      # one bad game does not stop the site
    row, = strict(out / "recaps.json")
    assert row["id"] == "9" and [t["id"] for t in row["teams"]] == [away, home]
    r = strict(out / "recaps" / "9.json")
    assert r["line"] == -4.5 and r["complete"] and r["teams"][1]["takeaways"]
    assert sum(p["pts"] for p in r["sources"]) == pytest.approx(4)
    linked = [x for x in strict(out / "teams" / f"{home}.json")["results"] if x["recap"]]
    assert [(x["opp_id"], x["recap"]) for x in linked] == [(away, "9")]
