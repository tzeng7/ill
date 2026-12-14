from datetime import date, datetime, timedelta, timezone

import pytest
from cbbd.models import GameBoxScoreTeam, TeamInfo

from ncaab import db, ingest
from ncaab.cli import current_season
from ncaab.flatten import flatten_game_team, possessions, box


def side(pts, fgm, fga, fg3m, fg3a, ftm, fta, oreb, dreb, tov):
    fg = lambda m, a: {"made": m, "attempted": a, "pct": round(100 * m / a, 1) if a else None}
    return {
        "fieldGoals": fg(fgm, fga),
        "twoPointFieldGoals": fg(fgm - fg3m, fga - fg3a),
        "threePointFieldGoals": fg(fg3m, fg3a),
        "freeThrows": fg(ftm, fta),
        "rebounds": {"total": oreb + dreb, "offensive": oreb, "defensive": dreb},
        "turnovers": {"total": tov, "teamTotal": 1},
        "fouls": {"total": 17, "technical": 0, "flagrant": 0},
        "points": {"total": pts, "inPaint": 30, "fastBreak": 8, "offTurnovers": 12,
                   "byPeriod": [pts // 2, pts - pts // 2], "largestLead": 10},
        "fourFactors": {"effectiveFieldGoalPct": 50.0, "turnoverRatio": 0.15,
                        "offensiveReboundPct": 30.0, "freeThrowRate": 30.0},
        "assists": 14, "blocks": 3, "steals": 6,
        "possessions": 68, "rating": 110.0, "trueShooting": 55.0, "gameScore": 60.0,
    }


A = side(75, 27, 60, 8, 22, 13, 18, 10, 25, 12)
B = side(68, 25, 58, 6, 20, 12, 16, 8, 24, 13)


def payload(game_id, team_id, opp_id, team_stats, opp_stats, start="2026-12-01T19:00:00.000Z",
            is_home=True):
    """A payload shaped like the API's response, validated by the real cbbd model."""
    raw = {
        "gameId": game_id, "season": 2027, "seasonLabel": "20262027",
        "seasonType": "regular", "tournament": None, "startDate": start,
        "startTimeTbd": False, "teamId": team_id, "team": f"Team {team_id}",
        "conference": "Big Ten", "teamSeed": None, "opponentId": opp_id,
        "opponent": f"Team {opp_id}", "opponentConference": "SEC", "opponentSeed": None,
        "neutralSite": False, "isHome": is_home, "conferenceGame": False,
        "gameType": "STD", "notes": None, "gameMinutes": 40, "pace": 68.0,
        "teamStats": team_stats, "opponentStats": opp_stats,
    }
    return GameBoxScoreTeam.from_dict(raw)  # raises if our field names are wrong


def game(game_id, home, away, **kw):
    return [payload(game_id, home, away, A, B, is_home=True, **kw),
            payload(game_id, away, home, B, A, is_home=False, **kw)]


class FakeApi:
    def __init__(self, rows):
        self.rows = rows
        self.calls = []

    def get_game_teams(self, start_date_range, end_date_range):
        self.calls.append((start_date_range, end_date_range))
        return [r for r in self.rows
                if start_date_range <= r.start_date.astimezone(timezone.utc) < end_date_range]

    def get_teams(self, season):
        return [TeamInfo.from_dict({"id": 1, "sourceId": "1", "school": "Purdue",
                                    "abbreviation": "PUR", "conference": "Big Ten",
                                    "displayName": "Purdue", "shortDisplayName": "Purdue",
                                    "mascot": None, "primaryColor": None, "secondaryColor": None,
                                    "currentVenueId": None, "currentVenue": None,
                                    "currentCity": None, "currentState": None,
                                    "conferenceId": None, "logos": None})]


@pytest.fixture
def con(tmp_path):
    c = db.connect(tmp_path / "t.duckdb")
    yield c
    c.close()


def test_possessions_formula():
    # 60 - 10 + 12 + 0.475 * 18 = 70.55
    assert possessions(box(A)) == pytest.approx(70.55)


def test_flatten_averages_both_sides_and_keeps_opponent():
    row = flatten_game_team(payload(1, 10, 20, A, B).to_dict())
    # B: 58 - 8 + 13 + 0.475 * 16 = 70.6 ; mean with 70.55
    assert row["poss"] == pytest.approx((70.55 + 70.6) / 2)
    assert row["pts"] == 75 and row["opp_pts"] == 68
    assert row["oreb"] == 10 and row["opp_dreb"] == 24
    assert row["api_poss"] == 68


def test_store_is_idempotent_and_skips_unfinished(con):
    unfinished = side(0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    unfinished["points"]["total"] = None
    rows = [r.to_dict() for r in game(1, 10, 20)]
    rows.append(payload(2, 30, 40, unfinished, unfinished).to_dict())

    stored, skipped = ingest.store_game_teams(con, rows)
    assert (stored, skipped) == (2, 1)
    ingest.store_game_teams(con, rows)  # same data again: replaces, does not duplicate
    assert con.execute("SELECT count(*) FROM team_games").fetchone()[0] == 2
    assert con.execute("SELECT count(*) FROM raw_game_teams").fetchone()[0] == 2
    both = con.execute("SELECT DISTINCT poss FROM team_games").fetchall()
    assert len(both) == 1  # both rows of a game agree on possessions


def test_windows_cover_range_exactly():
    ws = list(ingest.windows(date(2026, 11, 1), date(2026, 11, 20), days=7))
    assert ws[0][0] == date(2026, 11, 1) and ws[-1][1] == date(2026, 11, 20)
    assert all(a[1] == b[0] for a, b in zip(ws, ws[1:]))


def test_ingest_range_and_logging(con):
    rows = game(1, 10, 20, start="2026-11-05T19:00:00.000Z") + \
           game(2, 30, 40, start="2026-11-12T01:00:00.000Z")
    api = FakeApi(rows)
    r = ingest.ingest_range(api, con, date(2026, 11, 1), date(2026, 11, 15))
    assert r.calls == 2 and r.rows_stored == 4
    assert ingest.calls_this_month(con) == 2


def test_capped_window_is_split(con, monkeypatch):
    monkeypatch.setattr(ingest, "ROW_GUARD", 3)
    rows = game(1, 10, 20, start="2026-11-02T19:00:00.000Z") + \
           game(2, 30, 40, start="2026-11-06T19:00:00.000Z")
    api = FakeApi(rows)
    r = ingest.fetch_window(api, con, date(2026, 11, 1), date(2026, 11, 8))
    assert r.calls == 3  # first call hit the guard, then two halves
    assert con.execute("SELECT count(*) FROM team_games").fetchone()[0] == 4


def test_ingest_teams(con):
    assert ingest.ingest_teams(FakeApi([]), con, 2027) == 1
    assert con.execute("SELECT school, conference FROM teams").fetchone() == ("Purdue", "Big Ten")


def test_season_helpers():
    assert ingest.season_window(2027) == (date(2026, 11, 1), date(2027, 4, 15))
    assert current_season(date(2026, 12, 13)) == 2027
    assert current_season(date(2027, 3, 20)) == 2027
