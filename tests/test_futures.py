"""Kalshi futures: reading markets, conference simulation, value after fees, and honest scoring."""

from datetime import date, datetime

import numpy as np
import pandas as pd
import pytest

from ncaab import db, futures as fu, kalshi

NOW = datetime(2026, 12, 25, 12)
DAY = date(2026, 12, 28)


@pytest.fixture
def con(tmp_path):
    c = db.connect(tmp_path / "f.duckdb")
    yield c
    c.close()


def contract(ticker="K-1", p=0.5, bid=0.4, ask=0.45, lo=None, hi=None, settle=None, event="E-1", team=1, **kw):
    return {"ticker": ticker, "event_ticker": event, "season": 2027, "kind": "top", "n": 5, "conference": None,
            "target_date": DAY, "team_name": f"T{team}", "team_id": team, "settle_value": settle, "yes_bid": bid,
            "yes_ask": ask, "volume": 10.0, "model_p": p, "model_lo": p if lo is None else lo,
            "model_hi": p if hi is None else hi} | kw


def store(con, rows, when=NOW, source="live"):
    return kalshi.save(con, pd.DataFrame(rows), when, source)


# --- Reading Kalshi -------------------------------------------------------------

def test_poll_events_are_picked_by_date_and_kind():
    ev = [{"event_ticker": "KXNCAAMBTOPAPRANK-26DEC28T10", "title": "Top 10 Ranked Teams on Dec 28 AP Poll"},
          {"event_ticker": "KXNCAAMBAPRANK-27W9R1", "title": "#1 Ranked Team on Dec 28 AP Poll"},
          {"event_ticker": "KXNCAAMBAPRANK-26W1RK2", "title": "#2 Ranked Team on Dec 28 AP Poll"},
          {"event_ticker": "KXNCAAMBTOPAPRANK-26DEC21T5", "title": "Top 5 Ranked Teams on Dec 21 AP Poll"},
          {"event_ticker": "KXNCAAMBTOPAPRANK-X2T5", "title": "Top 5 Ranked Teams on Dec 2 AP Poll"}]
    assert [(e["kind"], e["n"]) for e in kalshi.poll_events(ev, DAY)] == [("top", 10), ("rank", 1), ("rank", 2)]
    assert [e["event_ticker"][-4:] for e in kalshi.poll_events(ev, date(2026, 12, 2))] == ["X2T5"]   # not Dec 21 or 28


def test_settle_value_handles_ties_and_open_markets():
    assert kalshi.settle_value({"status": "active", "result": ""}) is None
    assert kalshi.settle_value({"status": "finalized", "result": "yes"}) == 1.0
    assert kalshi.settle_value({"status": "finalized", "result": "no", "settlement_value_dollars": "0.0000"}) == 0.0
    assert kalshi.settle_value({"status": "finalized", "result": "scalar", "settlement_value_dollars": "0.5000"}) == 0.5


def test_old_prices_never_come_from_after_the_moment():
    t = int(pd.Timestamp(NOW, tz="UTC").timestamp())
    candle = lambda end, bid: {"end_period_ts": end, "yes_bid": {"close_dollars": bid}, "yes_ask": {"close_dollars": "0.9"}}
    get = lambda path: {"markets": [{"market_ticker": "A", "candlesticks": [
        candle(t - 7200, "0.10"), candle(t, "0.20"), candle(t + 3600, "0.80")]}, {"market_ticker": "B", "candlesticks": []}]}
    assert kalshi.prices_at(["A", "B"], NOW, get) == {"A": (0.20, 0.90)}


# --- Conference simulation -------------------------------------------------------

def schedule(k, margin=np.nan):
    return pd.DataFrame([(a, b, 0, margin) for a in range(k) for b in range(a + 1, k)], columns=["a", "b", "site", "margin"])


@pytest.mark.parametrize("k,field", [(10, 10), (11, 11), (14, 14), (16, 16), (18, 18), (18, 15)])
def test_even_teams_share_the_title_and_someone_always_wins(k, field):
    reg, champ = fu.simulate_conf(np.zeros(k), schedule(k), field, 3.0, 10.7, 1.0, n=6000)
    assert reg.sum() == pytest.approx(1) and champ.sum() == pytest.approx(1)
    assert reg == pytest.approx(np.full(k, 1 / k), abs=0.03) and champ == pytest.approx(np.full(k, 1 / k), abs=0.03)


def test_strong_team_wins_and_missing_the_field_means_no_title():
    x = np.zeros(18)
    x[3], x[7] = 60.0, -60.0
    reg, champ = fu.simulate_conf(x, schedule(18), 15, 3.0, 10.7, 0.0, n=1000)
    assert reg[3] == 1.0 and champ[3] > 0.99 and champ[7] == 0.0


def test_played_games_count_and_co_champions_split():
    g = schedule(10, margin=5.0)                       # the lower position won every game: 0 finishes unbeaten
    reg, _ = fu.simulate_conf(np.zeros(10), g, 10, 3.0, 10.7, 0.0, n=200)
    assert reg[0] == 1.0
    g.loc[(g.a == 0) & (g.b == 1), "margin"] = -5.0    # 1 beats 0, and 2 beats 1: three teams with one loss
    g.loc[(g.a == 1) & (g.b == 2), "margin"] = -5.0
    reg, _ = fu.simulate_conf(np.zeros(10), g, 10, 3.0, 10.7, 0.0, n=200)
    assert reg[:4] == pytest.approx([1 / 3, 1 / 3, 1 / 3, 0])


def test_top_seeds_skip_rounds():
    # Seeds are fixed by results (0 best ... 17 worst) and every tournament game is a coin flip:
    # seeds 1-4 need 3 wins, 5-8 four, 9-14 five, 15-18 six.
    _, champ = fu.simulate_conf(np.zeros(18), schedule(18, 5.0), 18, 0.0, 10.7, 0.0, n=60_000)
    want = [1 / 8] * 4 + [1 / 16] * 4 + [1 / 32] * 6 + [1 / 64] * 4
    assert champ == pytest.approx(want, abs=0.006)


def test_acc_field_is_fifteen():
    assert fu.field_size("ACC", 2027, 18) == 15 and fu.field_size("ACC", 2024, 15) == 15
    assert fu.field_size("Big Ten", 2025, 18) == 15 and fu.field_size("Big Ten", 2027, 18) == 18
    assert fu.field_size("SEC", 2027, 16) == 16


# --- Chances and value ----------------------------------------------------------------

def test_poll_chances_split_exact_ranks():
    sim = pd.DataFrame({"p_1": [0.7, 0.3], "p_top2": [0.9, 0.6], "p_top3": [1.0, 0.8], "p_top5": 1.0, "p_top10": 1.0,
                        "p_top25": 1.0}, index=[11, 12])
    p = fu.price_polls(sim).set_index(["kind", "n", "team_id"])["model_p"]
    assert p["rank", 1, 11] == 0.7 and p["rank", 2, 12] == pytest.approx(0.3) and p["rank", 3, 11] == pytest.approx(0.1)
    assert p["top", 5, 12] == 1.0


def test_poll_range_covers_the_refits_and_our_chance():
    sim = lambda p: pd.DataFrame({c: [p] for c in fu.POLL_COLS.values()}, index=[11])
    d = fu.price_polls(sim(0.9), [sim(p) for p in np.linspace(0.5, 0.7, 41)]).set_index(["kind", "n"])
    assert d.loc[("top", 5), "model_lo"] == pytest.approx(0.51) and d.loc[("top", 5), "model_hi"] == 0.9
    d = fu.price_polls(sim(0.4)).set_index(["kind", "n"])
    assert d.loc[("top", 5), "model_lo"] == d.loc[("top", 5), "model_hi"] == 0.4


def test_value_picks_the_better_side_after_the_fee():
    v = fu.value(0.60, 0.48, 0.50)
    assert v["side"] == "Yes" and v["edge"] == pytest.approx(0.60 - 0.50 - 0.07 * 0.25)
    v = fu.value(0.10, 0.30, 0.35)
    assert v["side"] == "No" and v["price"] == pytest.approx(0.70) and v["edge"] == pytest.approx(0.20 - 0.07 * 0.21)
    assert fu.value(0.5, None, None) is None
    assert fu.value(0.5, 0.0, 1.0) is None                     # nobody is offering either side


def test_unmatched_team_is_not_priced_but_an_unsimulated_one_is_zero():
    c = pd.DataFrame([contract("A", team=1), contract("B", team=2), contract("C", team=None)]).drop(
        columns=["model_p", "model_lo", "model_hi"])
    probs = pd.DataFrame([{"team_id": 1, "kind": "top", "n": 5, "model_p": 0.4, "model_lo": 0.3, "model_hi": 0.5}])
    d = fu.attach(c, probs, ["kind", "n"]).set_index("ticker")
    assert d.loc["A", "model_p"] == 0.4 and d.loc["B", "model_p"] == 0.0 and np.isnan(d.loc["C", "model_p"])


# --- Scoring --------------------------------------------------------------------------------

def test_paper_bet_is_the_first_qualifying_price_and_only_one(con):
    store(con, [contract(p=0.46)], datetime(2026, 12, 22))                 # 46 vs 45 + fee: no value
    store(con, [contract(p=0.60)], datetime(2026, 12, 23))                 # value: bought at 45
    store(con, [contract(p=0.80, bid=0.60, ask=0.62, settle=1.0)], datetime(2026, 12, 24))
    b = fu.paper_bets(fu._priced(con, "live"))
    assert len(b) == 1 and b.iloc[0]["price"] == 0.45 and b.iloc[0]["side"] == "Yes"
    cost = 0.45 + kalshi.fee(0.45)
    assert b.iloc[0]["profit"] == pytest.approx(1 - cost) and b.iloc[0]["moved"] == pytest.approx(0.61 - 0.425)


def test_bets_need_every_version_and_a_real_price(con):
    store(con, [contract("A", p=0.60, lo=0.40), contract("B", p=0.60, bid=0.10, ask=0.45), contract("C", p=0.60)])
    assert fu.paper_bets(fu._priced(con, "live"))["ticker"].tolist() == ["C"]


def test_a_no_bet_on_a_tie_gets_the_other_half(con):
    store(con, [contract(p=0.10, bid=0.60, ask=0.65, settle=0.5)])
    b = fu.paper_bets(fu._priced(con, "live")).iloc[0]
    assert b["side"] == "No" and b["pays"] == 0.5


def test_accuracy_uses_the_last_price_and_keeps_confident_markets(con):
    store(con, [contract("A", p=0.9, settle=0.0)], datetime(2026, 12, 20))
    store(con, [contract("A", p=0.30, bid=0.0, ask=0.07, settle=0.0)], datetime(2026, 12, 21))   # no bid still counts
    a = fu.accuracy(fu._priced(con, "live"))
    assert a["contracts"] == 1 and a["brier"] == pytest.approx(0.09) and a["market_brier"] == pytest.approx(0.0012, abs=1e-4)
    assert a["gap"] > 0 and a["gap_se"] is None                       # one event: no standard error


def test_live_and_replay_are_scored_apart(con):
    store(con, [contract("A", p=0.6, settle=1.0)])
    store(con, [contract("B", p=0.6, settle=0.0, event="E-2")], source="replay")
    e = fu.evaluate(con)
    assert e["live"]["bets"]["won"] == 1 and e["replay"]["bets"]["won"] == 0


def test_settle_fills_results_once(con):
    store(con, [contract("A"), contract("B", team=2)])
    get = lambda path: {"markets": [{"ticker": "A", "status": "finalized", "result": "yes"}, {"ticker": "B", "status": "active"}]}
    assert kalshi.settle(con, get) == 1 and kalshi.settle(con, get) == 0


def test_page_marks_value_and_survives_a_dead_kalshi(con):
    assert fu.page(con, 2027) is None
    store(con, [contract("A", p=0.6), contract("B", p=0.44, team=2)])
    p = fu.page(con, 2027)
    assert [(t["team"], t["value"]) for t in p["markets"][0]["teams"]] == [("T1", True), ("T2", False)]
    assert "T1" in fu.text(p)
    r = fu.update(con, 2027, 11.4, date(2026, 12, 24), NOW)            # network is off in tests
    assert r["stored"] == 0 and r["settled"] == 0 and any("results" in e for e in r["errors"])


def test_a_new_model_version_rebuilds_the_replay_but_never_live_rows(con):
    store(con, [contract("L", settle=1.0)])
    store(con, [contract("R", settle=1.0, event="E-2")], source="replay")
    count = lambda: dict(con.execute("SELECT source, count(*) FROM kalshi_quotes GROUP BY 1").fetchall())
    fu._drop_old_replay(con)                                      # rows from before versions were stored
    assert count() == {"live": 1}
    store(con, [contract("R", settle=1.0, event="E-2")], source="replay")
    fu._drop_old_replay(con)                                      # same version: kept
    assert count() == {"live": 1, "replay": 1}
