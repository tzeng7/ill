"""Schedule: refresh, replacement, next-meeting lookup, venue orientation."""

from datetime import date, datetime, timezone

import cbbd
import pytest

from ncaab import db, schedule


def game(gid, when, home, away, neutral=False, venue="Arena"):
    """A payload validated through the real cbbd GameInfo model."""
    names = {1: "Illinois", 2: "Missouri", 3: "Duke", 4: "North Carolina"}
    d = {"id": gid, "sourceId": str(gid), "seasonLabel": "20262027", "season": 2027,
         "seasonType": "regular", "startDate": when, "startTimeTbd": False,
         "neutralSite": neutral, "conferenceGame": False, "gameType": "STD", "status": "scheduled",
         "homeTeamId": home, "homeTeam": names[home], "awayTeamId": away, "awayTeam": names[away],
         "venue": venue, "city": "City", "state": "ST"}
    return cbbd.GameInfo.from_dict(d)


class FakeApi:
    def __init__(self, games):
        self.games, self.calls = games, 0

    def get_games(self, lo, hi):
        self.calls += 1
        return [g for g in self.games if lo <= g.start_date <= hi]


TODAY = date(2026, 12, 14)


@pytest.fixture
def con(tmp_path):
    c = db.connect(tmp_path / "s.duckdb")
    yield c
    c.close()


def test_windows_cover_rest_of_season():
    w = schedule._windows(2027, TODAY)
    assert w[0][0] == TODAY and w[-1][1] == date(2027, 4, 15)
    assert all((b - a).days < schedule.WINDOW_DAYS for a, b in w)
    assert len(w) == schedule.planned_calls(2027, TODAY) == 5


def test_refresh_stores_logs_and_replaces(con):
    api = FakeApi([game(10, "2026-12-21T00:30:00Z", 2, 1, neutral=True, venue="Enterprise Center"),
                   game(11, "2027-02-13T22:30:00Z", 3, 4)])
    assert schedule.refresh(api, con, 2027, TODAY) == 2
    assert api.calls == schedule.planned_calls(2027, TODAY)
    assert con.execute("SELECT count(*) FROM api_calls WHERE endpoint = 'games'").fetchall()[0][0] == api.calls
    # Game 11 is cancelled: the next refresh drops it.
    api.games = api.games[:1]
    schedule.refresh(api, con, 2027, TODAY)
    assert [r[0] for r in con.execute("SELECT game_id FROM schedule").fetchall()] == [10]
    assert schedule.age_days(con, 2027) < 0.01


def test_next_meeting_venue_orientation(con):
    api = FakeApi([game(10, "2026-12-21T00:30:00Z", 2, 1, neutral=True, venue="Enterprise Center"),
                   game(11, "2027-02-13T22:30:00Z", 3, 4),
                   game(12, "2027-03-07T23:00:00Z", 4, 3)])
    schedule.refresh(api, con, 2027, TODAY)
    g = schedule.next_meeting(con, 2027, 1, 2, TODAY)
    assert g["neutral_site"] and g["home"] is None and g["venue"] == "Enterprise Center"
    assert g["date_et"] == "Sun Dec 20, 2026" and g["time_et"] == "7:30 PM ET"   # UTC -> ET
    assert schedule.next_meeting(con, 2027, 3, 4, TODAY)["home"] == "a"      # Duke home, Duke = a
    assert schedule.next_meeting(con, 2027, 4, 3, TODAY)["home"] == "b"      # same game, order swapped
    later = schedule.next_meeting(con, 2027, 3, 4, date(2027, 2, 14))         # first game has passed
    assert later["game_id"] == 12 and later["home"] == "b"
    assert schedule.next_meeting(con, 2027, 1, 3, TODAY) is None


def test_describe_and_upcoming(con):
    schedule.refresh(FakeApi([game(10, "2026-12-21T00:30:00Z", 2, 1, neutral=True, venue="Enterprise Center"),
                              game(11, "2027-02-13T22:30:00Z", 3, 4)]), con, 2027, TODAY)
    g = schedule.next_meeting(con, 2027, 1, 2, TODAY)
    assert schedule.describe(g) == ("Sun Dec 20, 2026, 7:30 PM ET: Illinois vs Missouri at "
                                    "Enterprise Center, City, ST (neutral site)")
    assert "(Duke home game)" in schedule.describe(schedule.next_meeting(con, 2027, 3, 4, TODAY))
    assert [x["game_id"] for x in schedule.upcoming(con, 2027, 1, today=TODAY)] == [10]
