"""Women's Kalshi futures: title simulation, missing regulars, and which values are held back."""

from datetime import date, datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from ncaab import db, futures, kalshi, ratings, women_futures as wf

NOW = datetime(2026, 12, 28, 12)
AS_OF = date(2026, 12, 23)


@pytest.fixture
def con(tmp_path):
    c = db.connect(tmp_path / "w.duckdb")
    yield c
    c.close()


def lines(con, team, players, games=10):
    """players: {name: (minutes, [games ago she played])}; 0 = the latest game."""
    rows = [{"game_id": team * 100 + ago, "team_id": team, "athlete_id": team * 100 + i, "season": 2027,
             "start_date": datetime(2026, 12, 20) - timedelta(days=3 * ago), "name": n, "minutes": float(m), "game_score": 5.0}
            for i, (n, (m, played)) in enumerate(players.items()) for ago in played]
    con.register("ln", pd.DataFrame(rows))
    con.execute("INSERT INTO player_lines BY NAME SELECT * FROM ln")
    con.unregister("ln")


def contract(ticker, team, p, bid, ask, bid_size=1000.0, ask_size=1000.0, **kw):
    return {"ticker": ticker, "event_ticker": "KXWMARMAD-27", "season": 2027, "kind": "title", "n": None, "conference": None,
            "target_date": None, "team_name": f"T{team}", "team_id": team, "settle_value": None, "yes_bid": bid, "yes_ask": ask,
            "yes_bid_size": bid_size, "yes_ask_size": ask_size, "volume": 100.0, "model_p": p, "model_lo": p, "model_hi": p, "skip": None} | kw


def rate(con, teams):
    con.execute("INSERT INTO rating_fits BY NAME SELECT 2027 AS season, ?::DATE AS as_of, 100 AS avg_eff, 70 AS avg_tempo, "
                "1.5 AS hca, 200 AS ridge_lambda, 10 AS n_games", [AS_OF])
    for i, t in enumerate(teams):
        con.execute("INSERT INTO ratings BY NAME SELECT 2027 AS season, ?::DATE AS as_of, ? AS team_id, ? AS team, 'SEC' AS conference, "
                    "10 AS games, 110 AS adj_o, 90 AS adj_d, 70 AS adj_t, ? AS adj_em, ? AS rank", [AS_OF, t, f"T{t}", 30.0 - 10 * i, i + 1])


# --- Title simulation ------------------------------------------------------------

def test_even_teams_share_the_title():
    p = wf.simulate_title(np.zeros(64), 0.0, 11.8, 0.0, n=20_000)
    assert p.sum() == pytest.approx(1) and p.max() < 0.03 and p.min() > 0.005


def test_strength_wins_and_uncertainty_flattens():
    x = np.r_[25.0, np.zeros(79)]
    sure, unsure = (wf.simulate_title(x, 3.0, 11.8, d, n=5000)[0] for d in (0.0, 12.0))
    assert sure > 0.75 and unsure < sure - 0.1


def test_title_is_not_priced_once_the_bracket_is_known():
    assert wf.price_title({}, 2027, date(2027, 3, 14), 11.8).empty


# --- Regulars ----------------------------------------------------------------------

def test_regulars_out_and_back(con):
    always = list(range(10))
    lines(con, 1, {"Iron": (35, always), "Hurt": (30, always[2:]), "Bench": (8, always[2:]), "Gone": (30, always[7:]),
                   "Returned": (32, [0, 1, 2, 8, 9]), "Late start": (30, [0, 1]), "Rested": (28, [0, 1, 2, 4, 5, 6, 7, 8, 9]),
                   "Long back": (30, [0, 1, 2, 3, 4, 5])})
    r = wf.regulars(con, 2027, AS_OF).set_index("name")
    assert dict(zip(r.index, zip(r["status"], r["games"]))) == {
        "Hurt": ("out", 2), "Returned": ("back", 3), "Late start": ("back", 2)}
    assert wf.warning(r.reset_index(), 1).startswith("Returned (32 minutes a game) has played only 3 since missing time.")
    assert wf.warning(r.reset_index(), 2) is None


def test_values_are_held_back_only_on_the_side_a_player_threatens():
    reg = pd.DataFrame({"team_id": [1, 2], "name": ["A", "B"], "mpg": [30.0, 30.0], "status": ["out", "back"], "games": [2, 2]})
    r = lambda **k: SimpleNamespace(**contract("X", **k))
    assert wf.skip_reason(r(team=1, p=0.6, bid=0.3, ask=0.32), reg) == "player"         # Yes, but a regular is out
    assert wf.skip_reason(r(team=1, p=0.1, bid=0.3, ask=0.32), reg) is None             # No: her absence only helps
    assert wf.skip_reason(r(team=2, p=0.1, bid=0.3, ask=0.32), reg) == "player"         # No, but one is just back
    assert wf.skip_reason(r(team=3, p=0.6, bid=0.3, ask=0.32, ask_size=20), reg) == "size"      # $6.40
    assert wf.skip_reason(r(team=3, p=0.1, bid=0.3, ask=0.32, ask_size=0, bid_size=20), reg) is None    # No fills the $14 bid


# --- Storage, page and record ----------------------------------------------------------

def test_page_lists_and_holds_back_and_bets_follow(con):
    assert wf.page(con, 2027) is None
    rate(con, [1, 2, 3])
    lines(con, 2, {"Star": (33, range(1, 10)), "Iron": (30, range(10))})
    kalshi.save(con, pd.DataFrame([contract("A", 1, 0.6, 0.3, 0.32), contract("B", 2, 0.3, 0.1, 0.12, skip="player"),
                                   contract("C", 3, 0.1, 0.3, 0.32)]), NOW, "live")
    p = wf.page(con, 2027)
    a, b, c = p["markets"][0]["teams"]
    assert (a["value"], b["value"], b["skip"], c["value"]) == (True, False, "player", True)
    assert b["warn"] == "Star (33 minutes a game) missed the last game."
    assert c["side"] == "No" and c["rivals"] == ["T2"] and a["rivals"] == []           # the No leans on T2 being strong
    assert a["size"] == 320 and a["why"] == "We rate them No. 1 in the country, 7.0 points ahead of T2."
    assert p["markets"][0]["thin"] and p["evals"]["live"]["bets"]["bets"] == 2          # the held-back one is no bet
    assert "HELD BACK: Star" in wf.text(p)


def test_both_pages_describe_a_contract_the_same_way(con):
    rate(con, [1, 2, 3])
    kalshi.save(con, pd.DataFrame([contract("A", 1, 0.6, 0.3, 0.32)]), NOW, "live")
    m = wf.page(con, 2027)["markets"][0]
    con.execute("UPDATE kalshi_markets SET kind = 'tourney', conference = 'SEC'")
    n = futures.page(con, 2027)["markets"][0]
    shared = n["teams"][0].keys() - {"why"}
    assert {"size", "volume", "traded", "last_at", "last_price", "edge", "value"} <= shared
    assert {k: m["teams"][0][k] for k in shared - {"team"}} == {k: n["teams"][0][k] for k in shared - {"team"}}
    assert (m["volume"], m["thin"]) == (n["volume"], n["thin"])


def test_an_unknown_amount_for_sale_is_not_shown_as_zero(con):
    r = contract("A", 1, 0.6, 0.3, 0.32)
    r.pop("yes_ask_size")
    rate(con, [1, 2])
    kalshi.save(con, pd.DataFrame([r]), NOW, "live")
    assert wf.page(con, 2027)["markets"][0]["teams"][0]["size"] is None


def test_old_prices_without_sizes_still_store(con):
    r = contract("A", 1, 0.6, 0.3, 0.32)
    for k in ("yes_bid_size", "yes_ask_size", "skip"):
        r.pop(k)
    assert kalshi.save(con, pd.DataFrame([r]), NOW, "live") == 1
    assert con.execute("SELECT yes_ask_size, skip FROM kalshi_quotes").fetchall()[0][1] is None


def test_one_dead_market_leaves_the_others(con, monkeypatch):
    monkeypatch.setattr(kalshi, "team_ids", lambda *a: {"t1": 1})
    monkeypatch.setattr(wf, "fits", lambda *a: {})
    monkeypatch.setattr(wf, "price_title", lambda *a: pd.DataFrame({"team_id": [1], "model_p": 0.5, "model_lo": 0.5, "model_hi": 0.5}))
    monkeypatch.setattr(wf, "price_conf", lambda *a: (_ for _ in ()).throw(ValueError("boom")))
    m = {"ticker": "K", "yes_sub_title": "T1", "status": "active", "yes_bid_dollars": "0.3", "yes_ask_dollars": "0.32",
         "yes_bid_size_fp": "50", "yes_ask_size_fp": "50", "volume_fp": "9"}
    r = wf.update(con, 2027, 11.8, AS_OF, NOW, get=lambda path: {"markets": [m] if "KXWMARMAD" in path else []})
    assert r["stored"] == 1 and len(r["errors"]) == 5 and all("boom" in e for e in r["errors"])


def test_last_season_start_restores_the_setting(con, monkeypatch):
    seen = []
    monkeypatch.setattr(ratings, "ROSTER_SHARE", 0.8)
    monkeypatch.setattr(ratings, "preseason_prior", lambda *a: None)
    monkeypatch.setattr(ratings, "fit", lambda *a, **k: seen.append((ratings.ROSTER_SHARE, k.get("prior_regress"))))
    wf.fits(con, 2027, AS_OF)
    assert seen == [(0.8, None), (0.0, None), (0.8, 0.0)] and ratings.ROSTER_SHARE == 0.8


def test_summary_scores_each_date_apart():
    b = pd.DataFrame([{"kind": "title", "conference": None, "season": 2026, "date": date(2026, 2, d), "team_id": t, "model_p": p, "y": y}
                      for d in (5, 25) for t, p, y in ((1, 0.5, 1.0), (2, 0.5, 0.0))])
    s = wf.summarize(b)
    assert s["races"].iloc[0] == 2 and s["ours"].iloc[0] == pytest.approx(np.log(2)) == pytest.approx(s["even"].iloc[0])
