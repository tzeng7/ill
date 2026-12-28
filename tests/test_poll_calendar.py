"""The edges of the poll season: the preseason poll, the last weekly poll, and the final one."""

from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from ncaab import db, futures as fu, kalshi, pollahead as pa, polls, pollproj as pp, ratings, site


@pytest.fixture
def con(tmp_path):
    c = db.connect(tmp_path / "c.duckdb")
    yield c
    c.close()


def play(con, season, days, teams=80, first=datetime(2025, 11, 3, 20)):
    """A round of games a day, better (lower) ids winning."""
    rng, rows = np.random.default_rng(season), []
    for d in days:
        ids = rng.permutation(np.arange(1, teams + 1))
        for a, b in zip(ids[::2], ids[1::2]):
            t, gid = first + timedelta(days=int(d)), int(season * 1_000_000 + d * 1000 + a)
            for me, you, home in ((a, b, True), (b, a, False)):
                rows.append({"game_id": gid, "team_id": int(me), "season": season, "start_date": t, "team": f"T{me}", "conference": "C",
                             "opponent_id": int(you), "opponent": f"T{you}", "opponent_conference": "C", "is_home": home,
                             "neutral_site": False, "conference_game": False, "game_minutes": 40, "season_type": "regular",
                             "pts": 70 + int(you - me) // 2, "opp_pts": 70 + int(me - you) // 2, "poss": 68.0})
    df = pd.DataFrame(rows)                                             # noqa: F841 (read by DuckDB)
    con.execute("INSERT INTO team_games BY NAME SELECT * FROM df")


def add_teams(con, season, n=80):
    con.executemany("INSERT INTO teams VALUES (?, ?, ?, ?, 'C')", [(season, i, f"T{i}", f"T{i}") for i in range(1, n + 1)])


def add_poll(con, season, week, day, kind=2, n=30):
    con.executemany("INSERT INTO polls VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    [(season, kind, week, day, str(i), i, i if i <= 25 else 0, 25.0 * 60 * max(1 - i / 28, 0.01), 60 if i == 1 else 0)
                     for i in range(1, n + 1)])


@pytest.mark.parametrize("season,first,want", [(2022, (2021, 11, 9), (2021, 11, 15)), (2023, (2022, 11, 7), (2022, 11, 14)),
                                               (2025, (2024, 11, 4), (2024, 11, 11)), (2027, (2026, 11, 1), (2026, 11, 9))])
def test_the_preseason_poll_stands_until_a_week_of_games(con, season, first, want):
    con.execute("INSERT INTO schedule (game_id, season, start_date, neutral_site, fetched_at) VALUES (1, ?, ?, false, now())", [season, datetime(*first, 20)])
    assert pp.next_poll(con, season, datetime(season - 1, 10, 17, 7)).date() == date(*want)


def test_weekly_polls_stop_before_the_tournament(con):
    assert pp.next_poll(con, 2027, datetime(2026, 12, 21, 8)) == datetime(2026, 12, 28, 8)
    assert pp.next_poll(con, 2027, datetime(2027, 3, 8, 7)).date() == date(2027, 3, 15)
    for d in (datetime(2027, 3, 15, 7), datetime(2027, 4, 6, 7)):
        assert pp.next_poll(con, 2027, d) is None


def season_pair(con):
    """2025-26 complete with weekly polls, and 2026-27 up to its preseason poll."""
    for s in (2026, 2027):
        add_teams(con, s)
    play(con, 2026, range(0, 60, 2))
    add_poll(con, 2026, 1, datetime(2025, 10, 13, 7))
    for w in range(6):
        add_poll(con, 2026, w + 2, datetime(2025, 11, 10, 8) + timedelta(days=7 * w))
    add_poll(con, 2027, 1, datetime(2026, 10, 19, 7))
    con.execute("INSERT INTO schedule (game_id, season, start_date, home_team_id, away_team_id, neutral_site, fetched_at) "
                "VALUES (9, 2027, '2026-11-02 20:00:00', 1, 30, false, now()), (10, 2027, '2026-11-12 20:00:00', 2, 31, false, now())")


def test_projections_start_with_the_preseason_poll(con):
    season_pair(con)
    now = datetime(2026, 10, 25, 12)
    p = pp.project(con, 2027, 11.4, now=now, n=200)
    assert p["next_poll"].date() == date(2026, 11, 9) and p["sim"]["p_top25"].sum() == pytest.approx(25)
    assert set(p["games"]["game_id"]) == {9}                            # the game after Nov 9 is not in this poll
    later = pa.project(con, 2027, 11.4, now, n=100, rows=p["rows"])
    assert {k: v["date"] for k, v in later.items()} == {2: date(2026, 11, 16), 3: date(2026, 11, 23), 4: date(2026, 11, 30)}


def test_nothing_is_projected_once_the_weekly_polls_are_over(con):
    season_pair(con)
    add_poll(con, 2026, 20, datetime(2026, 3, 16, 7))
    add_poll(con, 2026, 3, datetime(2026, 4, 7, 7), kind=3)
    for now in (datetime(2026, 3, 20), datetime(2026, 4, 9)):
        assert pp.project(con, 2026, 11.4, now=now) is None and pa.project(con, 2026, 11.4, now) == {}


def test_last_seasons_ratings_stand_in_until_everyone_has_played(con):
    season_pair(con)
    early = pp.ratings_at(con, 2027, date(2026, 11, 1))
    assert len(early.ratings) == 80 and early.n_games == 0 and abs(early.ratings["adj_em"].mean()) < 1
    assert early.ratings.set_index("team_id")["adj_em"].loc[[1, 2, 3]].mean() > early.ratings.set_index("team_id")["adj_em"].loc[[78, 79, 80]].mean()
    play(con, 2027, [0], teams=10, first=datetime(2026, 11, 2, 20))      # 10 of 80 teams have played
    assert pp.ratings_at(con, 2027, date(2026, 11, 3)).n_games == 0
    play(con, 2027, [2, 4], first=datetime(2026, 11, 2, 20))
    assert pp.ratings_at(con, 2027, date(2026, 11, 8)).n_games > 0


def test_a_week_without_games_does_not_crash():
    c = pd.DataFrame({"share": [0.9, 0.5], "rating": [3.0, 2.0], "in_poll": 1.0}, index=[1, 2])
    g = pd.DataFrame({"team_id": [], "opponent_id": [], "pred_margin": [], "opp_share": []}, dtype=float)
    assert pp.features(c, g, np.array([]), 11.4)[:, pp.FEATURES.index("no_loss")].tolist() == [1, 1]


def test_the_final_poll_is_never_kept_as_a_regular_week(tmp_path, monkeypatch):
    con = db.connect(tmp_path / "p.duckdb")
    add_teams(con, 2026, 2)
    add_poll(con, 2026, 2, datetime(2026, 4, 7, 7), n=2)                 # stored before the fix
    add_poll(con, 2026, 3, datetime(2025, 11, 17, 8), n=2)
    con.close()
    con = db.connect(tmp_path / "p.duckdb")
    assert con.execute("SELECT DISTINCT week FROM polls").fetchall() == [(3,)]
    refs = [f"http://x/seasons/2026/types/{t}/weeks/{w}/rankings/1" for t, w in ((2, 2), (3, 3))]
    page = {"date": "2026-04-07T07:00Z", "ranks": [{"current": 1, "points": 50, "firstPlaceVotes": 2, "team": {"$ref": "x/teams/1?l"}}]}
    monkeypatch.setattr(polls, "_get", lambda u: {"rankings": [{"$ref": r} for r in refs]} if "/types/" not in u else page)
    polls.refresh(con, "women", 2026)
    assert con.execute("SELECT DISTINCT season_type, week FROM polls ORDER BY 1").fetchall() == [(2, 3), (3, 3)]


def test_the_poll_page_gives_the_real_date_and_says_when_it_is_over(con):
    from ncaab import report
    season_pair(con)
    report.save_projection(con, 2027, pp.project(con, 2027, 11.4, now=datetime(2026, 10, 25), n=50))
    p = site.polls_page(con, 2027, date(2026, 10, 25))
    assert p["due"] == date(2026, 11, 9) and not p["over"]
    add_poll(con, 2027, 20, datetime(2027, 3, 15, 7))
    assert site.polls_page(con, 2027, date(2026, 10, 25))["over"]


def test_replay_of_later_polls_uses_the_day_after_and_runs_once(con, monkeypatch):
    days = [datetime(2026, 12, 7, 8), datetime(2026, 12, 14, 8), datetime(2026, 12, 21, 8)]
    for i, d in enumerate(days):
        add_poll(con, 2027, 6 + i, d, n=2)
    seen = []

    def project(con_, season, sd, now, rows=None, released_before=None):
        seen.append((now, released_before))
        c = pd.DataFrame([{"team_id": 1, "kind": "top", "n": 10, "model_p": 0.5, "model_lo": 0.4, "model_hi": 0.6}])
        return {2: {"date": date(2026, 12, 21), "chances": c}}
    monkeypatch.setattr(pa, "project", project)
    t = int(pd.Timestamp("2026-12-08 12:00", tz="UTC").timestamp())
    get = lambda path: ({"markets": [{"market_ticker": "Z", "candlesticks": [{"end_period_ts": t - 60, "yes_bid": {"close_dollars": "0.3"},
                         "yes_ask": {"close_dollars": "0.4"}}]}]} if "candlesticks" in path else
                        {"markets": [{"ticker": "Z", "yes_sub_title": "T1", "status": "finalized", "result": "yes"}]})
    listed = [{"event_ticker": "K-T10", "title": "Top 10 on Dec 21 AP Poll"}]
    args = (con, 2027, 11.4, days, listed, {"t1": 1}, pd.DataFrame(), get, lambda s: None)
    assert fu._replay_later(*args) == 1 and seen == [(datetime(2026, 12, 8, 12), datetime(2026, 12, 7, 9))]
    assert fu._replay_later(*args) == 0 and len(seen) == 1
    e = fu.evaluate(con)
    assert list(e) == ["replay_ahead"] and e["replay_ahead"]["all"]["contracts"] == 1
    fu._drop_old_replay(con)
    assert con.execute("SELECT count(*) FROM kalshi_quotes").fetchone()[0] == 0


def test_lower_division_teams_do_not_hold_back_this_seasons_ratings(con):
    # The women's team list has about 250 teams without a conference or a rating. Counting them kept
    # last season's ratings in use all year.
    season_pair(con)
    play(con, 2027, [0, 2, 4], first=datetime(2026, 11, 2, 20))
    con.execute("INSERT INTO teams BY NAME SELECT * REPLACE (team_id + 5000 AS team_id, NULL AS conference) FROM teams WHERE season = 2027")
    assert pp.ratings_at(con, 2027, date(2026, 11, 8)).n_games > 0
