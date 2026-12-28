"""Women's season files: mapping into team_games."""

import duckdb
import pandas as pd

from ncaab import db, settings, women


def box(gid, tid, opp, loc, opp_loc, home_away, score, opp_score, fga=60, oreb=10, tov=15, fta=20):
    return dict(game_id=gid, season=2026, season_type=2, game_date=pd.Timestamp("2026-01-10").date(),
                game_date_time=pd.Timestamp("2026-01-10 19:00", tz="UTC"), team_id=tid,
                team_location=loc, team_abbreviation=loc[:3].upper(), team_home_away=home_away,
                team_score=score, assists=12, blocks=3, defensive_rebounds=25,
                fast_break_points="8", field_goals_made=25, field_goals_attempted=fga, fouls=15,
                free_throws_made=14, free_throws_attempted=fta, offensive_rebounds=oreb,
                points_in_paint="30", steals=7, team_turnovers=1, three_point_field_goals_made=6,
                three_point_field_goals_attempted=20, total_turnovers=tov, turnovers=tov - 1,
                opponent_team_id=opp, opponent_team_location=opp_loc, opponent_team_score=opp_score)


def sched(gid, home, away, hc, ac, neutral=False, period=4, headline=None, done=True, conf=True):
    return dict(game_id=gid, game_date_time=pd.Timestamp("2026-01-10 19:00", tz="UTC"),
                status_type_name="STATUS_FINAL" if done else "STATUS_SCHEDULED",
                home_location=f"Home {home}", away_location=f"Away {away}",
                venue_full_name="Arena", venue_address_city="City", venue_address_state="ST", home_id=home, away_id=away, home_conference_id=hc, away_conference_id=ac,
                neutral_site=neutral, conference_competition=conf, season_type=2, notes_headline=headline,
                status_period=period, status_type_completed=done,
                groups_id=hc if conf else None, groups_name={1: "Big Ten Conference"}.get(hc),
                groups_short_name={1: "Big Ten", 2: "SEC"}.get(hc),
                groups_is_conference=conf)


def write(tmp_path, boxes, scheds):
    tb, sc = tmp_path / "tb.parquet", tmp_path / "sc.parquet"
    con = duckdb.connect()
    for path, rows in ((tb, boxes), (sc, scheds)):
        df = pd.DataFrame(rows)
        con.register("df", df)
        con.execute(f"COPY df TO '{path}' (FORMAT parquet)")
        con.unregister("df")
    return tb, sc


def test_load_season_maps_sites_minutes_tournament_and_d1(tmp_path):
    boxes = [
        box(1, 10, 20, "Iowa", "Ohio State", "home", 80, 70), box(1, 20, 10, "Ohio State", "Iowa", "away", 70, 80),
        box(2, 10, 30, "Iowa", "LSU", "home", 75, 77), box(2, 30, 10, "LSU", "Iowa", "away", 77, 75),
        box(3, 20, 99, "Ohio State", "Small College", "home", 90, 40),
        box(3, 99, 20, "Small College", "Ohio State", "away", 40, 90),
    ]
    scheds = [
        sched(1, 10, 20, 1, 1),                                   # conference home game
        sched(2, 10, 30, 1, 2, neutral=True, period=5, conf=False,
              headline="NCAA Women's Basketball Championship - Final Four"),
        sched(3, 20, 99, 1, None, conf=False),                     # non-D1 opponent
        sched(4, 10, 30, 1, 2, done=False),                        # not played yet
    ]
    con = db.connect(":memory:")
    n = women.load_season(con, 2026, *write(tmp_path, boxes, scheds))
    assert n == 6

    g = con.execute("SELECT * FROM d1_team_games ORDER BY game_id, team_id").df()
    assert sorted(g["game_id"].unique()) == [1, 2]                 # game 3 dropped: non-D1 opponent
    iowa_home = g[(g.game_id == 1) & (g.team_id == 10)].iloc[0]
    assert iowa_home["is_home"] and not iowa_home["neutral_site"] and iowa_home["conference_game"]
    assert iowa_home["conference"] == "Big Ten" and iowa_home["opp_pts"] == 70
    # Possessions: 60 - 10 + 15 + 0.475 * 20 = 74.5 for each side, averaged.
    assert iowa_home["poss"] == 74.5 and iowa_home["game_minutes"] == 40
    final = g[g.game_id == 2]
    assert final["tournament"].eq("NCAA").all() and final["neutral_site"].all()
    assert not final["is_home"].any()                              # neutral: nobody is home
    assert final["game_minutes"].eq(45).all()                      # one overtime
    assert final.loc[final.team_id == 30, "opponent_conference"].iloc[0] == "Big Ten"
    # LSU's conference has no conference game in the file: still D1, placeholder name.
    assert final.loc[final.team_id == 30, "conference"].iloc[0] == "Conference 2"

    # Reloading replaces the season instead of adding to it.
    women.load_season(con, 2026, *write(tmp_path, boxes, scheds))
    assert con.execute("SELECT count(*) FROM team_games").fetchone()[0] == 6
    assert con.execute("SELECT count(*) FROM teams WHERE season = 2026").fetchone()[0] == 4


def test_schedule_keeps_upcoming_games_in_utc(tmp_path):
    rows = [sched(1, 10, 20, 1, 1), sched(4, 10, 30, 1, 2, done=False, neutral=True)]
    rows[1]["game_date_time"] = pd.Timestamp("2027-01-05 18:00", tz="America/Los_Angeles")
    _, sc = write(tmp_path, [box(1, 10, 20, "A", "B", "home", 1, 0)], rows)
    con = db.connect(":memory:")
    assert women.load_schedule(con, 2027, sc) == 2
    g = con.execute("SELECT * FROM schedule WHERE game_id = 4").df().iloc[0]
    assert str(g["start_date"]) == "2027-01-06 02:00:00"          # 6 PM Pacific = 2 AM UTC next day
    assert g["neutral_site"] and g["status"] == "STATUS_SCHEDULED" and g["home_team_id"] == 10
    assert women.load_schedule(con, 2027, sc) == 2                 # reload replaces


def test_load_history_skips_stored_seasons(tmp_path, monkeypatch):
    con = db.connect(tmp_path / "h.duckdb")
    got = []
    monkeypatch.setattr(women, "download", lambda s, d: {"team_box": s, "schedule": s})
    def load(c, season, tb, sc):
        got.append(season)
        from .test_ratings import synthetic_rows
        c.register("one", synthetic_rows(season=season).iloc[:1].assign(game_id=season))
        c.execute("INSERT INTO team_games BY NAME SELECT * FROM one")
        c.unregister("one")
        return 2
    monkeypatch.setattr(women, "load_season", load)
    players = []
    monkeypatch.setattr(women, "download_players", lambda s, d: player_file(tmp_path / "p.parquet", [player(s, 1, 5, 30.0)]))
    real = women.load_players
    monkeypatch.setattr(women, "load_players", lambda c, s, f: players.append(s) or real(c, s, f))
    assert women.load_history(con, 2022, 2024, tmp_path) == {2022: 2, 2023: 2, 2024: 2}
    assert women.load_history(con, 2022, 2025, tmp_path) == {2025: 2}          # only the new one
    assert got == players == [2022, 2023, 2024, 2025]
    con.execute("DELETE FROM player_lines WHERE season = 2023")            # a database from before player rows
    assert women.load_history(con, 2022, 2025, tmp_path) == {} and players[4:] == [2023]


def player(gid, tid, aid, minutes, **k):
    z = dict.fromkeys(["points", "field_goals_made", "field_goals_attempted", "free_throws_made", "free_throws_attempted",
                       "offensive_rebounds", "defensive_rebounds", "steals", "assists", "blocks", "fouls", "turnovers"], 0.0)
    return dict(game_id=gid, team_id=tid, athlete_id=aid, athlete_display_name=f"P{aid}", minutes=minutes,
                game_date_time=pd.Timestamp("2026-01-10 20:00", tz="America/New_York")) | z | k


def player_file(path, rows):
    df = pd.DataFrame(rows)
    con = duckdb.connect()
    con.register("df", df)
    con.execute(f"COPY df TO '{path}' (FORMAT parquet)")
    return path


def test_load_players_scores_games_and_replaces_the_season(tmp_path):
    con = db.connect(":memory:")
    f = player_file(tmp_path / "p.parquet", [
        player(1, 10, 5, 30.0, points=20, field_goals_made=8, field_goals_attempted=15, free_throws_made=3,
               free_throws_attempted=4, offensive_rebounds=2, defensive_rebounds=5, steals=1, assists=4, blocks=1,
               fouls=2, turnovers=3),
        player(1, 10, 6, 0.0), player(1, 10, 7, None),              # did not play
        player(1, 10, 8, 12.0, assists=None)])                      # a missing stat counts as none
    assert women.load_players(con, 2026, f) == 2
    assert women.load_players(con, 2026, f) == 2                    # reload replaces
    gs, when = con.execute("SELECT game_score, start_date FROM player_lines WHERE athlete_id = 5").fetchone()
    assert abs(gs - (20 + 3.2 - 10.5 - 0.4 + 1.4 + 1.5 + 1 + 2.8 + 0.7 - 0.8 - 3)) < 1e-9
    assert str(when) == "2026-01-11 01:00:00"                       # UTC, like team_games
    assert con.execute("SELECT count(*) FROM player_games").fetchone()[0] == 0      # the site's player pages stay off


def daily_setup(monkeypatch, players):
    from .test_ratings import synthetic_rows
    settings.activate("women")
    def load(c, season, tb, sc):
        c.execute("DELETE FROM team_games WHERE season = ?", [season])
        c.register("one", synthetic_rows(season=season).assign(game_id=lambda d: d.game_id + season * 100_000))
        c.execute("INSERT INTO team_games BY NAME SELECT * FROM one")
        c.unregister("one")
        return 1
    monkeypatch.setattr(women, "download", lambda s, d: {"team_box": s, "schedule": s})
    monkeypatch.setattr(women, "load_season", load)
    monkeypatch.setattr(women, "load_schedule", lambda c, s, f: 0)
    monkeypatch.setattr(women, "download_players", players)


def test_daily_loads_every_season_the_ratings_start_from(tmp_path, monkeypatch):
    got = []
    def players(s, d):
        got.append(s)
        return player_file(tmp_path / f"{s}.parquet", [player(s, 1, 5, 30.0, points=9)])
    try:
        daily_setup(monkeypatch, players)
        con = db.connect(":memory:")
        r = women.daily(con, 2027, tmp_path)
        assert r["player_rows"] == 1 and r["prev_rows"] == 1 and "players_failed" not in r
        assert got == [2024, 2025, 2026, 2027]
        women.daily(con, 2027, tmp_path)
        assert got == [2024, 2025, 2026, 2027, 2027]                # past seasons once, this one every run
    finally:
        settings.activate("men")


def test_daily_still_rates_when_the_player_file_fails(tmp_path, monkeypatch):
    def broken(s, d):
        raise OSError("HTTP 500")
    try:
        daily_setup(monkeypatch, broken)
        con = db.connect(":memory:")
        r = women.daily(con, 2027, tmp_path)
        assert r["players_failed"] == "HTTP 500" and r["games"] > 0
    finally:
        settings.activate("men")
