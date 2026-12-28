"""Player box scores: storage, fetch windows, and availability flags."""

import copy
import json
from datetime import date
from pathlib import Path

import cbbd
import pytest

from ncaab import db, players

TEMPLATE = json.loads((Path(__file__).parent / "fixtures" / "box_players.json").read_text())


def box(gid, day, team_id, lineup):
    """A real box-score payload with its players swapped, validated by the cbbd model.

    lineup: (athlete_id, name, minutes) for each player who appeared.
    """
    d = copy.deepcopy(TEMPLATE)
    d.update(gameId=gid, teamId=team_id, team=f"T{team_id}", season=2027,
             startDate=f"2026-12-{day:02d}T00:00:00+00:00")
    base = d["players"][0]
    d["players"] = [{**copy.deepcopy(base), "athleteId": a, "name": n, "minutes": m, "starter": m >= 25}
                    for a, n, m in lineup]
    return cbbd.GameBoxScorePlayers.from_dict(d)


def season():
    """Team 1 plays games 1-6 on Dec 1-6. Each player's minutes per game (None = did not play)."""
    mins = {
        (10, "Steady"):     [30, 30, 30, 30, 30, 30],
        (11, "Out Two"):    [25, 25, 25, 25, None, None],
        (12, "Missed Last"): [20, 20, 20, 20, 20, None],
        (13, "Cut"):        [30, 30, 30, 8, 8, 8],
        (14, "Bench"):      [6, 6, 6, 6, None, None],
        (15, "Newcomer"):   [None, None, None, None, 30, 30],
        (16, "Gone Early"): [16, 16, 16, None, None, None],
    }
    return [box(g, g, 1, [(a, n, m[g - 1]) for (a, n), m in mins.items() if m[g - 1] is not None])
            for g in range(1, 7)]


def last_season_box(gid, day):
    """Team 1's 2025-26 game where Steady (athlete 10) goes 9 of 20 from three."""
    d = copy.deepcopy(TEMPLATE)
    d.update(gameId=gid, teamId=1, team="T1", season=2026, startDate=f"2026-02-{day:02d}T00:00:00+00:00")
    p = copy.deepcopy(d["players"][0])
    p.update(athleteId=10, name="Steady", minutes=30, threePointFieldGoals={"made": 9, "attempted": 20, "pct": 45.0})
    d["players"] = [p]
    return cbbd.GameBoxScorePlayers.from_dict(d)


class FakeApi:
    def __init__(self, boxes):
        self.boxes, self.calls = boxes, 0

    def get_game_players(self, lo, hi):
        self.calls += 1
        return [b for b in self.boxes if lo <= b.start_date < hi]


@pytest.fixture
def con(tmp_path):
    c = db.connect(tmp_path / "p.duckdb")
    yield c
    c.close()


def test_fetch_stores_every_window_and_logs_calls(con):
    api = FakeApi(season())
    n = players.fetch(api, con, date(2026, 11, 20), date(2026, 12, 10))
    assert n == sum(len(b.players) for b in api.boxes)
    assert api.calls == players.planned_calls(date(2026, 11, 20), date(2026, 12, 10)) == 3
    logged = con.execute("SELECT count(*) FROM api_calls WHERE endpoint = 'games/players'").fetchall()[0][0]
    assert logged == api.calls


def test_corrected_box_score_replaces_old_rows(con):
    players.store(con, [b.to_dict() for b in season()])
    fixed = box(1, 1, 1, [(10, "Steady", 30)])           # game 1 re-issued without the others
    players.store(con, [fixed.to_dict()])
    who = con.execute("SELECT athlete_id FROM player_games WHERE game_id = 1").fetchall()
    assert who == [(10,)]


def test_availability_flags(con):
    players.store(con, [b.to_dict() for b in season()])
    a = players.availability(con, 2027).set_index("name")
    assert a.loc["Out Two", "status"] == "out" and a.loc["Out Two", "missed"] == 2
    assert a.loc["Gone Early", "status"] == "out" and a.loc["Gone Early", "missed"] == 3
    assert a.loc["Missed Last", "status"] == "missed last"
    assert a.loc["Cut", "status"] == "minutes down" and a.loc["Cut", "recent_min"] == 8
    # Not flagged: full-time player, bench player under 15 mpg, newcomer with under 3 games.
    assert not {"Steady", "Bench", "Newcomer"} & set(a.index)
    # Minute share = minutes played / minutes available (team games x 40).
    assert a.loc["Out Two", "minute_share"] == pytest.approx(100 / (6 * 40), abs=0.002)


def test_availability_as_of_ignores_later_games(con):
    players.store(con, [b.to_dict() for b in season()])
    a = players.availability(con, 2027, as_of=date(2026, 12, 4)).set_index("name")
    assert "Out Two" not in a.index                       # had played every game through Dec 4
    assert a.loc["Gone Early", "status"] == "missed last"


def test_missing_shares_counts_absent_rotation_players(con):
    from ncaab import absence
    players.store(con, [b.to_dict() for b in season()])
    m = absence.missing_shares(con, 2027, date(2026, 12, 6))
    gm = con.execute("SELECT sum(g) FROM (SELECT DISTINCT game_id, coalesce(game_minutes, 40) g "
                     "FROM player_games WHERE start_date < '2026-12-06')").fetchall()[0][0]
    # Rotation before Dec 6 (15+ min/g over 5 games): Steady, Out Two, Missed Last, Cut.
    # Absent on Dec 6: Out Two (100 min) and Missed Last (100 min). Bench, Newcomer and
    # Gone Early are under 15 min/g, so their absences don't count.
    assert m.to_dict("records") == [{"game_id": 6, "team_id": 1, "missing": pytest.approx(200 / gm)}]


def test_player_listed_under_both_teams_is_stored_once(con):
    """Seen in the API's 2022 and 2025 seasons: it used to stop the whole load."""
    a, b = box(1, 1, 1, [(10, "Twice", 12), (11, "Home", 30)]), box(1, 1, 2, [(10, "Twice", 32), (12, "Away", 30)])
    assert players.store(con, [a.to_dict(), b.to_dict()]) == 3
    assert con.execute("SELECT team_id, minutes FROM player_games WHERE athlete_id = 10").fetchall() == [(2, 32.0)]
