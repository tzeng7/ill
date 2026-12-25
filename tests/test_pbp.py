"""ESPN play-by-play: parsing, storage, and team style numbers."""

from datetime import date

import pandas as pd
import pytest

from ncaab import db, pbp

from .test_ratings import K, synthetic_rows


def play(seq, typ, team, clock, **kw):
    return {"sequenceNumber": str(seq), "type": {"text": typ}, "team": {"id": team},
            "period": {"number": 1}, "clock": {"displayValue": clock}, **kw}


def shot(seq, team, clock, made, pts, x, y):
    return play(seq, "JumpShot", team, clock, shootingPlay=True, scoringPlay=made, pointsAttempted=pts,
                coordinate={"x": x, "y": y})


def summary(gid, plays, a="100", b="200", la="Alpha", lb="Beta"):
    return {"header": {"id": gid, "competitions": [{"competitors": [
        {"team": {"id": a, "location": la}}, {"team": {"id": b, "location": lb}}]}]}, "plays": plays}


GAME = [
    play(1, "Defensive Rebound", "100", "19:50"),       # A gets a live ball
    shot(2, "100", "19:45", True, 2, 25, 2),           # A: rim, transition (5 s), first action 5 s
    shot(3, "200", "19:25", False, 3, 25, 25),         # B after inbound: above-break three, 20 s
    play(4, "Offensive Rebound", "200", "19:24"),
    shot(5, "200", "19:22", True, 2, 25, 3),           # B: putback at the rim
    play(6, "Lost Ball Turnover", "100", "19:15"),     # A turns it over 7 s after B's make: B pressure
    play(7, "Steal", "200", "19:15"),
    shot(8, "200", "19:10", True, 3, 1, 3),            # B: corner three in transition, 5 s
    shot(9, "100", "19:00", False, 2, -214748340, -214748365),   # A: no location; 10 s after inbound
]


def test_parse_counts_zones_transition_and_pace():
    S = pbp.parse(summary("1", GAME))
    a, b = S["100"], S["200"]
    assert (a["fga"], a["fga_xy"], a["rim_a"], a["trans_a"], a["trans_m"], a["tov"]) == (2, 1, 1, 1, 1, 1)
    assert (a["first_action_n"], a["first_action_sec"]) == (3, 5 + 7 + 10)
    assert (b["fga"], b["fga_xy"], b["above3_a"], b["rim_a"], b["corner3_a"]) == (3, 3, 1, 1, 1)
    assert (b["oreb"], b["putback_a"], b["press_tov"], b["trans_a"]) == (1, 1, 1, 1)
    assert (b["first_action_n"], b["first_action_sec"]) == (2, 20 + 5)


def test_zones():
    assert pbp.zone(3.0, 2, 2) == "rim" and pbp.zone(8.0, 5, 2) == "short" and pbp.zone(15.0, 10, 2) == "mid"
    assert pbp.zone(22.5, 3, 3) == "corner3" and pbp.zone(24.0, 20, 3) == "above3"


@pytest.fixture
def con(tmp_path):
    c = db.connect(tmp_path / "p.duckdb")
    yield c
    c.close()


def test_refresh_stores_each_game_once(con):
    calls = []

    def get(path):
        calls.append(path)
        if path.startswith("scoreboard"):
            done = {"type": {"completed": True}}
            return {"events": [{"id": "1", "status": done}, {"id": "2", "status": done},
                               {"id": "3", "status": {"type": {"completed": False}}}]} if "20261201" in path else {"events": []}
        return summary(path.split("=")[1], GAME if path.endswith("=1") else [])

    n, days = pbp.refresh(con, 2027, date(2026, 12, 1), date(2026, 12, 2), get=get, workers=1)
    assert (n, days) == (2, 2)
    assert con.execute("SELECT espn_game_id, n_plays FROM pbp_games ORDER BY 1").fetchall() == [("1", len(GAME)), ("2", 0)]
    assert con.execute("SELECT count(*) FROM pbp_team_games").fetchone()[0] == 2     # game 2 had no plays
    calls.clear()
    n, _ = pbp.refresh(con, 2027, date(2026, 12, 1), date(2026, 12, 2), get=get, workers=1)
    assert n == 0 and not any(c.startswith("summary") for c in calls)                 # nothing fetched again
    assert pbp.catch_up_from(con, 2027, date(2026, 11, 3)) == date(2026, 11, 29)


def test_team_style_maps_teams_and_ranks(con):
    rows = synthetic_rows()
    con.register("syn", rows)
    con.execute("INSERT INTO team_games BY NAME SELECT * FROM syn")
    con.unregister("syn")
    con.execute("INSERT INTO teams SELECT 2027, t, 'Team ' || t, 'T', 'C' FROM range(?) r(t)", [K])
    recs = []
    for g in range(pbp.MIN_GAMES):              # team i plays team i+1; more rim shots for higher i
        for i in range(K - 1):
            gid = f"{g}-{i}"
            for me, opp in ((i, i + 1), (i + 1, i)):
                recs.append({"espn_game_id": gid, "espn_team_id": f"e{me}", "season": 2027, "game_date": date(2026, 12, 1),
                             "team_name": f"Team {me}", "opp_espn_id": f"e{opp}", **dict.fromkeys(pbp.COUNTS, 10.0),
                             "rim_a": float(me), "first_action_sec": 150.0})
    pbp.store(con, [], recs)
    st = pbp.team_style(con, 2027, date(2026, 12, 2))
    assert set(st) == set(range(K))
    rim = {t: v["offense"]["rim"] for t, v in st.items()}
    assert rim[K - 1]["pctile"] == 100 and rim[0]["pctile"] < rim[K // 2]["pctile"]
    assert rim[3]["value"] == pytest.approx(30.0) and rim[3]["unit"] == "%"
    assert st[0]["offense"]["secs"]["value"] == 15.0
    assert st[0]["defense"]["rim"]["value"] == pytest.approx(10.0)     # team 0 only faced team 1
    assert pbp.team_style(con, 2027, date(2026, 11, 30)) == {}         # nothing before as_of


def test_opening_night_is_the_eastern_day_before_the_first_utc_date(con):
    first = date(2026, 11, 3)
    assert pbp.opening_night(con, 2027, first) == date(2026, 11, 2)
    get = lambda path: {"events": [{"id": "9", "status": {"type": {"completed": True}}}]} if path.startswith("scoreboard") else summary("9", GAME)
    pbp.refresh(con, 2027, date(2026, 11, 2), date(2026, 11, 2), get=get, workers=1)
    assert pbp.opening_night(con, 2027, first) is None                                # stored: not scanned again
