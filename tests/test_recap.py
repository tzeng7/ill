"""Game recaps: extraction from ESPN's summary, the margin split, game flow, and takeaways."""

import math
from datetime import date

import pytest

from ncaab import db, pbp, recap

from .test_pbp import play, shot

HOME, AWAY = "200", "100"


def scored(p, away, home, value=None):
    return {**p, "awayScore": away, "homeScore": home, "scoreValue": value or p.get("pointsAttempted", 0)}


def ft(seq, team, clock, away, home):
    return scored(play(seq, "MadeFreeThrow", team, clock, shootingPlay=True, scoringPlay=True, pointsAttempted=1), away, home, 1)


def who(p, athlete):
    return {**p, "participants": [{"athlete": {"id": athlete}}]}


PLAYS = [
    who(scored(shot(1, AWAY, "19:00", True, 2, 25, 2), 2, 0), "a1"),
    who(scored(shot(2, HOME, "18:30", False, 3, 25, 25), 2, 0), "h1"),
    play(3, "Offensive Rebound", HOME, "18:28"),
    who(scored(shot(4, HOME, "18:25", True, 3, 1, 3), 2, 3), "h1"),          # second-chance three
    play(5, "Lost Ball Turnover", AWAY, "18:00"),
    who(scored(shot(6, HOME, "17:40", True, 2, 25, 1), 2, 5), "h2"),
    ft(7, HOME, "17:00", 2, 6),
    who(scored(shot(8, AWAY, "10:00", False, 2, None, None), 2, 6), "a1"),
]


def team_stats(fg, th, ft_, oreb, dreb, tov):
    return [{"name": "x", "label": "FG", "displayValue": fg}, {"name": "x", "label": "3PT", "displayValue": th},
            {"name": "x", "label": "FT", "displayValue": ft_}, {"name": "offensiveRebounds", "displayValue": str(oreb)},
            {"name": "defensiveRebounds", "displayValue": str(dreb)}, {"name": "totalTurnovers", "displayValue": str(tov)}]


NAMES = ["MIN", "PTS", "FG", "3PT", "FT", "REB", "AST", "TO", "STL", "BLK", "OREB", "DREB", "PF"]


def athlete(i, stats, starter=True, dnp=False):
    return {"athlete": {"id": i, "displayName": f"Player {i}"}, "starter": starter, "didNotPlay": dnp, "stats": stats}


def game(plays=PLAYS):
    def comp(t, side, name, pts):
        return {"homeAway": side, "score": str(pts), "linescores": [{"displayValue": str(pts)}, {"displayValue": "0"}],
                "team": {"id": t, "location": name, "abbreviation": name[:3].upper()}}
    return {
        "header": {"id": "9", "competitions": [{"date": "2026-12-01T00:00Z", "neutralSite": False,
                                                "competitors": [comp(HOME, "home", "Beta", 6), comp(AWAY, "away", "Alpha", 2)]}]},
        "plays": plays,
        "boxscore": {
            "teams": [{"team": {"id": AWAY}, "statistics": team_stats("1-2", "0-0", "0-0", 0, 0, 1)},
                      {"team": {"id": HOME}, "statistics": team_stats("2-3", "1-2", "1-1", 1, 1, 0)}],
            "players": [
                {"team": {"id": AWAY}, "statistics": [{"names": NAMES, "athletes": [
                    athlete("a1", ["30", "2", "1-2", "0-0", "0-0", "0", "0", "1", "0", "0", "0", "0", "0"]),
                    athlete("a9", [], dnp=True)]}]},
                {"team": {"id": HOME}, "statistics": [{"names": NAMES, "athletes": [
                    athlete("h1", ["30", "3", "1-2", "1-2", "0-0", "1", "0", "0", "0", "0", "1", "0", "0"]),
                    athlete("h2", ["9", "3", "1-1", "0-0", "1-1", "1", "0", "0", "0", "0", "0", "1", "0"], starter=False)]}]}]},
        "format": {"regulation": {"periods": 2, "clock": 1200.0}, "overtime": {"clock": 300.0}},
    }


def test_extract_puts_away_first_and_reads_the_box_scores():
    sh = recap.extract(game())
    a, h = sh["teams"]
    assert (a["name"], a["pts"], h["name"], h["pts"]) == ("Alpha", 2, "Beta", 6)          # ESPN listed home first
    assert (h["box"]["fga"], h["box"]["fg3m"], h["box"]["oreb"], a["box"]["tov"]) == (3, 1, 1, 1)
    assert h["box"]["second_chance"] == 3 and a["box"]["second_chance"] == 0              # reset once the other team had the ball
    assert [p["id"] for p in a["players"]] == ["a1"]                                       # did-not-play is dropped
    assert len(sh["shots"]) == 5 and sh["shots"][-1][2] is None
    assert sh["score"] == [[0, 0, 0], [60, 2, 0], [95, 2, 3], [140, 2, 5], [180, 2, 6]]


def test_late_corrections_are_put_back_in_game_order():
    """ESPN numbers a corrected play late, and the score printed on it can be wrong."""
    moved = [{**p, "sequenceNumber": "99", "awayScore": 0, "homeScore": 0} if p["sequenceNumber"] == "1" else p for p in PLAYS]
    assert recap.extract(game(moved)) == recap.extract(game())


def test_extract_gives_up_without_plays_or_box():
    assert recap.extract(game(plays=[])) is None
    g = game()
    g["boxscore"]["teams"] = []
    assert recap.extract(g) is None


def big_sheet(**kw):
    """A sheet with uneven box scores, all shots located."""
    def side(name, pts, fgm, fga, fg3m, fg3a, ftm, fta, oreb, dreb, tov):
        return {"espn": name, "name": name, "abbr": name, "pts": pts, "by_period": [pts], "players": [],
                "box": dict(fgm=fgm, fga=fga, fg3m=fg3m, fg3a=fg3a, ftm=ftm, fta=fta, oreb=oreb, dreb=dreb, tov=tov)}
    A = side("A", 64, 21, 73, 7, 36, 15, 23, 26, 23, 17)
    H = side("H", 73, 22, 51, 7, 21, 22, 26, 6, 29, 19)
    shots = []
    for i, t in enumerate((A, H)):
        b = t["box"]
        shots += [[i, 10, 25, 25, 3, int(k < b["fg3m"]), None] for k in range(b["fg3a"])]
        shots += [[i, 10, 25, 2, 2, int(k < b["fgm"] - b["fg3m"]), None] for k in range(b["fga"] - b["fg3a"])]
    return {"id": "1", "start": None, "neutral": True, "venue": None, "periods": 2, "reg": [2, 1200, 300],
            "teams": [A, H], "shots": shots, "score": [[0, 0, 0], [2400, 64, 73]], **kw}


def test_margin_sources_add_up_exactly():
    sh = big_sheet()
    parts, shooting = recap.sources(sh, recap.FALLBACK_PPS)
    by = {p["key"]: p["pts"] for p in parts}
    assert set(by) == {"quality", "making", "tov", "oreb", "ft", "other"}
    assert sum(by.values()) == pytest.approx(73 - 64, abs=1e-9)
    assert by["oreb"] < 0 < by["making"] and by["tov"] < 0           # A's 26 offensive rebounds; H's 19 turnovers
    # Without shot locations the two shooting parts merge, and the sum still holds.
    blind = big_sheet(shots=[[s[0], s[1], None, None, *s[4:]] for s in sh["shots"]])
    parts, shooting = recap.sources(blind, recap.FALLBACK_PPS)
    assert "quality" not in {p["key"] for p in parts} and shooting[0]["expected"] is None
    assert sum(p["pts"] for p in parts) == pytest.approx(9, abs=1e-9)


def test_headline_names_the_winner_and_the_other_side_of_the_ledger():
    parts, _ = recap.sources(big_sheet(), recap.FALLBACK_PPS)
    text = recap.headline(big_sheet(), parts, recap.flow(big_sheet()))
    assert text.startswith("H won by 9 behind better shot making") and "A had the edge in offensive rebounding (+" in text
    late = big_sheet(score=[[0, 0, 0], [600, 9, 0], [2330, 64, 65], [2400, 64, 73]])
    assert recap.headline(late, parts, recap.flow(late)).endswith("H took the lead for good with 1:10 left.")


def test_clock_labels():
    sh = {"reg": [2, 1200, 300]}
    assert recap.clock(sh, 0) == "20:00 1st half" and recap.clock(sh, 1200) == "0:00 1st half"
    assert recap.clock(sh, 1201) == "19:59 2nd half" and recap.clock(sh, 2400) == "0:00 2nd half"
    assert recap.clock(sh, 2430) == "4:30 OT" and recap.clock(sh, 2701) == "4:59 2OT"


def test_flow_runs_leads_and_droughts():
    score = [[0, 0, 0], [60, 3, 0], [120, 3, 2], [180, 3, 5], [240, 3, 8], [300, 3, 10], [2200, 6, 10], [2300, 6, 12]]
    shots = [[0, 60, 25, 25, 3, 1, None], [1, 120, 25, 2, 2, 1, None], [1, 2300, 25, 2, 2, 1, None], [0, 2200, 25, 25, 3, 1, None]]
    f = recap.flow(big_sheet(score=score, shots=sorted(shots, key=lambda s: s[1])))
    assert f["runs"][1] == {"pts": 10, "from": 120, "to": 300, "gap": 3}
    assert (f["lead_changes"], f["largest_lead"], f["for_good"]) == (1, [3, 7], 180)
    assert f["led_s"] == [120, 2220]                               # A from 1:00 to 3:00, then H to the end
    assert f["drought"][0] == {"from": 60, "to": 2200, "gap": 3, "lost": 10}
    assert f["closing"] == {"from": [3, 10], "scored": [3, 2]}


def test_season_high_uses_earlier_games_only():
    games = [(str(k), f"2026-12-0{k}", 30, pts) for k, pts in enumerate([10, 12, 11, 9, 20, 30], start=1)]
    f = recap._form(games, "5", "2026-12-05")
    assert f["high"] == 12 and f["gp"] == 5                         # the 30 came later
    assert recap._form(games, "2", "2026-12-02")["high"] == math.inf    # too few earlier games to call a high


def test_refresh_backfills_recaps_for_games_stored_before(tmp_path):
    con = db.connect(tmp_path / "r.duckdb")
    con.execute("INSERT INTO pbp_games VALUES ('9', 2027, DATE '2026-11-20', 8), ('8', 2027, DATE '2026-11-20', 0)")
    calls = []

    def get(path):
        calls.append(path)
        return {"events": []} if path.startswith("scoreboard") else game()
    n, _ = pbp.refresh(con, 2027, date(2026, 12, 1), date(2026, 12, 1), get=get, workers=1)
    assert n == 1 and [c for c in calls if c.startswith("summary")] == ["summary?event=9"]     # 8 had no plays
    assert recap.missing(con, 2027) == []
    con.execute("UPDATE pbp_recaps SET version = 0")
    assert [r[0] for r in recap.missing(con, 2027)] == ["9"]        # an older sheet is fetched again
    con.close()


def test_headline_says_whose_shooting_mattered_when_it_is_known():
    sh = big_sheet()
    parts, _ = recap.sources(sh, recap.FALLBACK_PPS)
    fl = recap.flow(sh)
    assert "hot shooting (" in recap.headline(sh, parts, fl, [0.0, 12.0]) and "holding" not in recap.headline(sh, parts, fl, [0.0, 12.0])
    assert "holding A to" in recap.headline(sh, parts, fl, [-12.0, 0.0]) and "hot" not in recap.headline(sh, parts, fl, [-12.0, 0.0])
    even = [{**p, "pts": 0.0} for p in parts]
    assert "better shot" in recap.headline(sh, even, fl, [0.0, 1.0]) or "winning" in recap.headline(sh, even, fl, [0.0, 1.0])


def test_extract_keeps_who_scored_turned_it_over_and_fouled():
    sh = recap.extract(game())
    assert sh["scored"][0] == [0, 60, 2, "a1"] and sum(n for _, _, n, _ in sh["scored"]) == 8
    assert sh["tovs"] == [[0, 120, None]] and sh["fouls"] == []


def test_more_points_on_poor_shooting_is_not_stepping_up():
    form = {"gp": 8, "ppg": 6.0, "mpg": 30.0, "sd": 3.0, "high": 10}
    p = {"pts": 15, "min": 32, "fga": 12, "fg3m": 1}
    assert recap._surprise({**p, "fgm": 3}, form) is None
    assert recap._surprise({**p, "fgm": 6}, form) == pytest.approx(3.0)


def test_quoted_shots_never_favor_the_wrong_team():
    def box(m3, a3, m2, a2):
        return {"fgm": m3 + m2, "fga": a3 + a2, "fg3m": m3, "fg3a": a3}
    assert recap._shots(box(8, 22, 19, 33), box(3, 18, 25, 38), 1) == "27 of 55"          # hot on twos, but the loser was hotter
    assert recap._shots(box(10, 20, 15, 30), box(5, 20, 15, 30), 1) == "10 of 20 from three"
    assert recap._shots(box(4, 30, 21, 31), box(11, 24, 15, 35), -1) == "4 of 30 from three"
