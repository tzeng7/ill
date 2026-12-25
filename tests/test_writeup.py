"""The written recap: swings, bursts, who scored, absences, and the wording rules."""

from ncaab import recap, writeup

from .test_recap import big_sheet


def gain(*steps):
    """[[second, away, home]] from (second, team, points) steps."""
    out = [[0, 0, 0]]
    for t, i, n in steps:
        _, a, h = out[-1]
        out.append([t, a + n * (i == 0), h + n * (i == 1)])
    return out


# Away goes up 10, home answers with 22 straight, away gets 4 back.
SWINGS = gain(*[(60 * k, 0, 2) for k in range(1, 6)], *[(300 + 60 * k, 1, 2) for k in range(1, 12)], (2000, 0, 2), (2100, 0, 2))


def test_legs_are_the_turning_points_of_the_lead():
    assert [(SWINGS[a], SWINGS[b]) for a, b in writeup.legs(SWINGS)] == [
        ([0, 0, 0], [300, 10, 0]), ([300, 10, 0], [960, 10, 22])]           # the late 4 is too small to count
    assert writeup.legs(gain((60, 0, 2), (90, 1, 2), (120, 0, 3))) == []      # never a swing
    saw = gain(*[(20 * (10 * r + k), r % 2, 2) for r in range(9) for k in range(1, 6)])
    assert 0 < len(writeup.legs(saw)) <= writeup.MAX_LEGS


def test_burst_is_the_best_short_stretch():
    p, q = writeup.burst(SWINGS, 1, 5, 16)
    assert SWINGS[q][0] - SWINGS[p + 1][0] <= writeup.BURST_S and SWINGS[q][2] - SWINGS[p][2] == 14
    assert writeup.burst(SWINGS, 0, 5, 16) is None


def sheet(**kw):
    scored = [[1 if b[2] > a[2] else 0, b[0], b[2] - a[2] + b[1] - a[1], "h1" if b[2] > a[2] else "a1"] for a, b in zip(SWINGS, SWINGS[1:])]
    sh = big_sheet(score=SWINGS, scored=scored, tovs=[], fouls=[], shots=[])
    for t, p, n in zip(sh["teams"], ("a1", "h1"), (14, 22)):
        t["pts"], t["by_period"] = n, [10, n - 10] if p == "a1" else [n, 0]
        t["players"] = [player(p, n)]
    return sh | kw


def player(pid, pts, **kw):
    return {"id": pid, "name": f"Player {pid}", "st": True, "min": 30, "pts": pts, "fgm": pts // 2, "fga": pts, "fg3m": 0, "fg3a": 0,
            "ftm": 0, "fta": 0, "oreb": 0, "reb": 3, "ast": 1, "stl": 0, "blk": 0, "tov": 0, "pf": 1} | kw


def test_story_follows_the_lead_and_credits_the_scorer():
    sh = sheet()
    text = writeup.unfolded(sh, recap.flow(sh), 3.5)
    assert text.startswith("H was a 3.5-point underdog and won by 8.")
    assert "A built a 10–0 lead with 15:00 left in the first half." in text
    assert "Down 10, H outscored A 22–0 to lead 22–10 with 4:00 left in the first half." in text
    assert "Player h1 scored 14 of those 14" in text or "Player h1 scored 22 of those 22" in text
    assert "favored by 3.5" in writeup.unfolded(sh, recap.flow(sh), -3.5)


def test_player_lines_split_halves_only_when_the_plays_add_up():
    p = player("a", 12, reb=9)
    assert writeup._line(p, [0, 12], False) == "Player a had 12 (6 of 12; all after halftime) with 9 rebounds"
    assert writeup._line(p, [9, 3], True) == "Player a had a season-high 12 (6 of 12; 9 before halftime) with 9 rebounds"
    assert "halftime" not in writeup._line(p, [0, 10], False)                  # two points missing from the plays


def test_foul_trouble_and_absences_are_reported():
    sh = sheet(start="2026-12-05")
    sh["teams"][1]["players"].append(player("h2", 2, min=12, pf=4))
    form = {"h2": {"gp": 6, "ppg": 9.0, "mpg": 28.0, "sd": 3.0, "high": 15}}
    text = writeup.players(sh, 1, form, [{"name": "Star", "ppg": 18.0, "mpg": 33.0}])
    assert "H played without Star (18.0 points in 33 minutes a game)." in text
    assert "Player h2 played 12 minutes with four fouls (usually 28 minutes)." in text


def test_absences_need_a_recent_regular_of_this_team():
    sh = sheet(start="2026-12-05")
    games = [(f"2026-11-{d:02d}", f"g{d}") for d in (10, 14, 18, 22, 26)]
    log = lambda ids, team, mins: [(g, s, mins, 15, team, "Star") for s, g in games if g in ids]
    team = sh["teams"][1]["espn"]
    every = {g for _, g in games}
    out = recap.absences(sh, 1, {"star": log(every, team, 32), "sub": log(every, team, 9), "gone": log({"g10", "g14"}, team, 32),
                                 "other": log(every, "elsewhere", 32), "h1": log(every, team, 32)}, games)
    assert [a["mpg"] for a in out] == [32.0]
    assert recap.absences(sh, 1, {"star": log(every, team, 32)}, games[:2]) == []


def test_carries_over_states_the_margin_at_expected_shooting():
    sh = sheet()
    assert "fair picture" in writeup.carries(sh, 1, [1.0, 2.0])
    assert writeup.carries(sh, 1, [-3.0, 12.0]).endswith("the same game is A by about 7.")
    assert writeup.carries(sh, 1, [None, 2.0]) == ""


def test_small_wording_rules():
    assert [writeup.an(n) for n in (7, 8.5, 11.5, 18, 81, 12)] == ["a 7", "an 8.5", "an 11.5", "an 18", "an 81", "a 12"]
    assert [writeup.nth(n) for n in (1, 2, 3, 11, 12, 21, 113)] == ["1st", "2nd", "3rd", "11th", "12th", "21st", "113th"]
    assert writeup.poss_name("Kansas") == "Kansas'"


def test_a_volume_edge_from_three_is_not_called_accuracy():
    x, y = {"fg3m": 14, "fg3a": 42}, {"fg3m": 5, "fg3a": 16}
    assert writeup._arc(x, y) == "42 points from three to 15, on 42 attempts to 16"
    assert writeup._arc({"fg3m": 11, "fg3a": 24}, {"fg3m": 4, "fg3a": 30}) == "11 of 24 from three to 4 of 30"


def test_a_regular_who_barely_played_is_not_just_quiet():
    sh = sheet(start="2026-12-05")
    sh["teams"][1]["players"].append(player("h2", 2, min=11))
    form = {"h2": {"gp": 6, "ppg": 18.0, "mpg": 30.0, "sd": 3.0, "high": 25}}
    assert "Player h2, who averages 18.0 in 30 minutes otherwise, played only 11 and had 2 on 1 of 2" in writeup.players(sh, 1, form, [])


def test_the_half_is_called_halftime():
    sh = sheet()
    assert writeup.when(sh, 1200) == "at halftime" and writeup.when(sh, 1199) == "with 0:01 left in the first half"
