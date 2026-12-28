"""Player of the year: names, the fit, the three numbers, and pricing Kalshi's award markets."""

import json
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from ncaab import db, futures, kalshi, poy

NOW = datetime(2026, 12, 25, 12)
DAY = date(2026, 12, 24)


@pytest.fixture
def con(tmp_path):
    c = db.connect(tmp_path / "p.duckdb")
    yield c
    c.close()


def play(con, stars, games=6, teams=6, skip_last=(), last=DAY):
    """A round of games between `teams` teams. stars: {name: (team, game score)}; team 0 wins by most."""
    rows = []
    for n in range(games):
        when = datetime.combine(last - timedelta(days=3 * (games - 1 - n)), datetime.min.time())
        for a in range(0, teams, 2):
            b = (a + 1 + 2 * n) % teams
            for t, o in ((a, b), (b, a)):
                people = [(k, gs) for k, (tm, gs) in stars.items() if tm == t and not (k in skip_last and n == games - 1)]
                for i, (name, gs) in enumerate([*people, (f"Bench {t}", 2.0)]):
                    rows.append((f"{n}{a}", t, o, 2027, when, f"Team {t}", 100 * t + (i if name.startswith("Bench") else 10 + sorted(stars).index(name)),
                                 name, 30.0, (80 - 3 * t) / (len(people) + 1), json.dumps({"gameScore": gs})))
    d = pd.DataFrame(rows, columns=["game_id", "team_id", "opponent_id", "season", "start_date", "team", "athlete_id", "name", "minutes", "points", "payload"])
    d["game_id"] = d["game_id"].astype(int)
    d = d.drop_duplicates(["game_id", "team_id", "athlete_id"])
    d["game_minutes"] = 40.0
    con.register("d", d)
    con.execute("INSERT INTO player_games BY NAME SELECT * FROM d")
    con.unregister("d")


def test_names_match_across_sources():
    assert poy.norm("R. J. Davis") == poy.norm("RJ Davis") == poy.norm("R.J. Davis")
    assert poy.norm("Jeremy Fears Jr.") == "jeremy fears" and poy.norm("Frank Mason III") == "frank mason"
    assert poy.norm("David Mirković") == poy.norm("David Mirkovic")
    assert poy.norm("Trey Kaufman-Renn") == "trey kaufman renn"
    assert poy.norm("Al B. Smith") != poy.norm("Al Smith")


def test_history_has_one_winner_a_season_and_no_future_features():
    h = poy.history()
    w = h[h["tier"] == 4]
    assert w.groupby("season")["name"].nunique().eq(1).all() and w["season"].nunique() == 14
    assert not h.duplicated(["season", "as_of", "name", "team"]).any()
    assert (h["as_of"] <= pd.to_datetime(h["season"].astype(str) + "-03-14")).all()


def test_history_holds_only_players_who_were_in_the_pool_that_day():
    """A later All-American outside the pool must not be added: that leaks the future into the weights."""
    h = poy.history()
    size = h[h["preseason"] == 0].groupby(["season", "as_of"]).size()
    assert size.max() <= poy.POOL
    for _, g in h.groupby(["season", "as_of"]):
        rest = g[g["preseason"] == 0]
        cut = g["game_score"].nlargest(poy.POOL).min()
        assert (rest["game_score"] >= cut - .011).all()             # stored to two decimals


def test_fit_is_at_its_minimum_and_chances_add_to_one():
    h = poy.history()
    b = poy.fit(h)
    assert b[0] > 0 and b[1] > 0                                    # better play and a better team both help
    b1 = poy.backtest()
    assert b1.groupby(["season", "as_of"])["model_p"].sum().to_numpy() == pytest.approx(1)
    assert (b1["model_lo"] <= b1["model_p"] + 1e-12).all() and (b1["model_p"] <= b1["model_hi"] + 1e-12).all()


def test_backtest_beats_guessing_and_leaves_the_season_out():
    s = poy.summarize(poy.backtest())
    assert (s["log_loss"] < np.log(60)).all() and s.loc["Feb 05", "log_loss"] < s.loc["Dec 01", "log_loss"]
    full, without = poy._weights(None)[poy.FEATURES], poy._weights(2024)[poy.FEATURES]
    assert np.abs(full - without).max() > 1e-3


def test_better_player_on_better_team_leads(con):
    play(con, {"Ace One": (0, 24), "Ace Six": (5, 24), "Mid One": (0, 14)})
    c = poy.chances(con, 2027, DAY).set_index("name")["model_p"]
    assert c.idxmax() == "Ace One" and c["Ace One"] > c["Ace Six"] and c["Ace One"] > c["Mid One"]
    assert c.sum() == pytest.approx(1)


def test_later_games_never_count(con):
    play(con, {"Ace One": (0, 24), "Mid One": (0, 14)})
    before = poy.candidates(con, 2027, DAY - timedelta(days=4))
    con.execute("UPDATE player_games SET payload = '{\"gameScore\": 90}' WHERE start_date > ?", [datetime(2026, 12, 23)])
    pd.testing.assert_frame_equal(before, poy.candidates(con, 2027, DAY - timedelta(days=4)))


def test_preseason_team_moves_the_range_and_an_unknown_season_goes_without(con, monkeypatch):
    play(con, {"Ace One": (0, 22), "Ace Two": (0, 22)})
    monkeypatch.setitem(poy.PRESEASON, 2027, ("Ace Two",))
    c = poy.chances(con, 2027, DAY).set_index("name")
    assert c.loc["Ace Two", "model_hi"] > c.loc["Ace Two", "model_p"] > c.loc["Ace One", "model_p"]
    monkeypatch.delitem(poy.PRESEASON, 2027)
    c = poy.chances(con, 2027, DAY).set_index("name")
    assert c.loc["Ace Two", "model_p"] == pytest.approx(c.loc["Ace One", "model_p"])
    assert (c["model_lo"] == c["model_hi"]).all()


def market(name, bid, ask, size=500, status="active"):
    return {"ticker": f"T-{name}", "yes_sub_title": name, "yes_bid_dollars": bid, "yes_ask_dollars": ask, "yes_bid_size_fp": size,
            "yes_ask_size_fp": size, "volume_fp": 0, "status": status}


def fake(markets):
    def get(path):
        if "WOODEN" in path and path.startswith("/markets?"):
            return {"markets": markets}
        return {"markets": [], "trades": []}
    return get


def test_prices_are_stored_shown_and_held_back(con, monkeypatch):
    monkeypatch.setattr(poy.matchup, "latest_as_of", lambda *a: DAY)
    play(con, {"Ace One": (0, 24), "Hurt Star": (0, 24), "No Market": (0, 24)}, skip_last=("Hurt Star",))
    r = poy.update(con, 2027, DAY, NOW, fake([market("Ace One", 0.01, 0.05), market("Hurt Star", 0.01, 0.05), market("Never Played", 0.2, 0.3),
                                              market("Bench 0", 0.0, 0.5)]))
    assert r == {"stored": 2, "unmatched": ["Never Played"]}
    p = poy.page(con, 2027)
    by = {x["player"]: x for x in p["markets"][0]["teams"]}
    assert by["Ace One"]["value"] and by["Ace One"]["side"] == "Yes" and by["Ace One"]["size"] == pytest.approx(25)
    assert not by["Hurt Star"]["value"] and by["Hurt Star"]["skip"] == "player"
    assert [x["player"] for x in p["unlisted"]] == ["No Market"]
    assert "UNPROVEN" in poy.text(p) and "No Market" in poy.text(p)
    e = futures.evaluate(con)
    assert list(e) == ["awards"] and e["awards"]["bets"]["bets"] == 1        # the held-back value is not a bet


def test_a_price_nobody_can_use_is_held_back(con, monkeypatch):
    monkeypatch.setattr(poy.matchup, "latest_as_of", lambda *a: DAY)
    play(con, {"Ace One": (0, 24)})
    poy.update(con, 2027, DAY, NOW, fake([market("Ace One", 0.01, 0.05, size=2)]))
    t = poy.page(con, 2027)["markets"][0]["teams"][0]
    assert t["skip"] == "size" and not t["value"]


def test_awards_of_one_season_count_as_one_event(con):
    rows = [{"ticker": f"K{i}", "event_ticker": e, "season": 2027, "kind": "poy", "n": None, "conference": None, "target_date": None,
             "team_name": "A", "team_id": 1, "settle_value": 1.0, "yes_bid": 0.4, "yes_ask": 0.45, "volume": 1.0, "model_p": 0.6,
             "model_lo": 0.6, "model_hi": 0.6} for i, e in enumerate(("X-WOODEN", "X-NAISPOY"))]
    kalshi.save(con, pd.DataFrame(rows), NOW, "awards")
    a = futures.evaluate(con)["awards"]["all"]
    assert a["contracts"] == 2 and a["events"] == 1 and a["gap_se"] is None


def test_no_season_yet_prices_nothing(con):
    assert poy.update(con, 2027, DAY, NOW, fake([])) == {"stored": 0, "unmatched": []}
    assert poy.page(con, 2027) is None and "no prices" in poy.text(None)
