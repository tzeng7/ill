"""`ncaab daily`: first run bootstraps everything; later runs fetch only what is new."""

from datetime import date, datetime, timezone

import cbbd
import pytest

from ncaab import cli, db

from . import test_ingest, test_players, test_schedule

TODAY = date(2026, 12, 7)     # the fake season's latest games are Dec 1-6


class FixedDate(date):
    @classmethod
    def today(cls):
        return TODAY


def team_rows():
    """A 4-team double round robin in each of the 2026 and 2027 seasons."""
    rows, gid = [], 0
    for season, month, year in ((2026, 1, 2026), (2027, 12, 2026)):
        for a in range(1, 5):
            for b in range(1, 5):
                if a == b:
                    continue
                gid += 1
                day = (gid % 25) + 2 if season == 2026 else (gid % 6) + 1
                start = f"{year}-{month:02d}-{day:02d}T19:00:00.000Z"
                for r in test_ingest.game(gid, a, b, start=start):
                    d = r.to_dict()
                    d["season"] = season
                    rows.append(cbbd.GameBoxScoreTeam.from_dict(d))
    return rows


class FakeSource(test_ingest.FakeApi):
    def __init__(self):
        super().__init__(team_rows())
        self.boxes = test_players.season() + [test_players.last_season_box(8000, 1)]
        self.sched = [test_schedule.game(10, "2026-12-21T00:30:00Z", 2, 1, neutral=True)]

    def get_game_players(self, lo, hi):
        return [b for b in self.boxes if lo <= b.start_date < hi]

    def get_games(self, lo, hi):
        return [g for g in self.sched if lo <= g.start_date <= hi]

    def get_lines(self, start_date_range, end_date_range):
        return [{"gameId": r.game_id, "season": r.season, "startDate": r.start_date.isoformat(),
                 "homeTeamId": r.team_id, "awayTeamId": r.opponent_id,
                 "lines": [{"provider": "book", "spread": -2.0, "overUnder": 140.0}]}
                for r in self.rows if r.is_home and start_date_range <= r.start_date < end_date_range]


def calls(con):
    return con.execute("SELECT count(*) FROM api_calls").fetchall()[0][0]


def test_bootstrap_then_incremental(tmp_path, monkeypatch, capsys):
    path = tmp_path / "d.duckdb"
    monkeypatch.setenv("NCAAB_DB", str(path))
    monkeypatch.setattr(cli, "date", FixedDate)
    monkeypatch.setattr(cli, "_source", FakeSource)
    from ncaab import pbp
    monkeypatch.setattr(pbp, "_get", lambda path: {"events": []})    # no ESPN in tests

    cli.main(["daily", "--season", "2027"])
    con = db.connect(path)
    seasons = dict(con.execute("SELECT season, count(*) FROM team_games GROUP BY 1").fetchall())
    assert seasons == {2026: 24, 2027: 24}
    assert {r[0] for r in con.execute("SELECT season FROM rating_fits").fetchall()} == {2026, 2027}
    assert dict(con.execute("SELECT season, count(*) > 0 FROM player_games GROUP BY 1").fetchall()) == {2026: True, 2027: True}
    assert con.execute("SELECT count(*) FROM schedule").fetchall()[0][0] == 1
    assert dict(con.execute("SELECT season, count(*) FROM lines GROUP BY 1").fetchall()) == {2026: 12, 2027: 12}
    first = calls(con)
    con.close()

    cli.main(["daily", "--season", "2027"])        # same day again: games, players, lines
    con = db.connect(path)
    assert calls(con) - first == 3
    con.close()
    out = capsys.readouterr().out
    assert "bootstrap season 2026" in out and out.count("ratings through") == 2


def test_history_box_scores_load_once_and_resume(tmp_path, monkeypatch, capsys):
    """--history loads older box scores once; a season cut short continues from where it stopped."""
    monkeypatch.setenv("NCAAB_DB", str(tmp_path / "h.duckdb"))
    monkeypatch.setattr(cli, "date", FixedDate)
    from ncaab import pbp
    monkeypatch.setattr(pbp, "_get", lambda path: {"events": []})
    asked = []

    class Source(FakeSource):
        def __init__(self):
            super().__init__()
            old = []
            for r in self.rows:
                if r.season == 2026:
                    d = r.to_dict()
                    d.update(season=2025, gameId=r.game_id + 500,
                             startDate=d["startDate"].replace(year=2025) if hasattr(d["startDate"], "replace") and
                             not isinstance(d["startDate"], str) else d["startDate"].replace("2026-", "2025-"))
                    old.append(cbbd.GameBoxScoreTeam.from_dict(d))
            self.rows = old + self.rows
            for gid, day in ((8001, 2), (8002, 26)):
                d = test_players.last_season_box(gid, 1).to_dict()
                d.update(season=2025, startDate=f"2025-01-{day:02d}T00:00:00+00:00")
                self.boxes.append(cbbd.GameBoxScorePlayers.from_dict(d))

        def get_game_players(self, lo, hi):
            asked.append(lo.date())
            return super().get_game_players(lo, hi)

    monkeypatch.setattr(cli, "_source", Source)
    run = lambda: (asked.clear(), cli.main(["daily", "--season", "2027", "--history", "2025"]))
    def days():
        con = db.connect(tmp_path / "h.duckdb")
        try:
            return [r[0].day for r in con.execute("SELECT start_date FROM player_games WHERE season = 2025 ORDER BY 1").fetchall()]
        finally:
            con.close()
    run()
    assert days() == [2, 26] and any(d.year == 2024 for d in asked)
    run()
    assert all(d >= date(2026, 11, 1) for d in asked)               # past seasons are not asked for again
    con = db.connect(tmp_path / "h.duckdb")
    con.execute("DELETE FROM player_games WHERE season = 2025 AND start_date > '2025-01-10'")
    con.close()
    run()
    assert days() == [2, 26]
    assert min(d for d in asked) == date(2024, 12, 31)              # two days before the last stored one
