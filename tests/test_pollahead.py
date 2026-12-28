"""AP polls 2 to 4 weeks out: chances that add up, no peeking, brackets, and marked apart from the next poll."""

from datetime import date, datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from ncaab import db, futures as fu, futures_why, kalshi, pollahead as pa, pollproj as pp

DAY = datetime(2027, 1, 4, 8)
IDS = range(1, 81)


def fit(rating=None, conf=None):
    """80 teams, best first."""
    r = pd.DataFrame({"team_id": list(IDS), "adj_em": [40 - i / 2 for i in IDS], "adj_t": 68.0,
                      "conference": [conf(i) if conf else f"C{i % 8}" for i in IDS]})
    if rating:
        r["adj_em"] = r["team_id"].map(rating).fillna(r["adj_em"])
    return SimpleNamespace(ratings=r, hca=1.5, avg_tempo=68.0, avg_eff=105.0)


def poll():
    t = pd.DataFrame({"team_id": list(range(1, 31))})
    t["share"] = np.clip(1 - (t["team_id"] - 1) / 27, 0.005, None)
    t["rank"] = t["team_id"].where(t["team_id"] <= 25, 0)
    return t.set_index("team_id")


def learned(walk=0.0, carry=0.0, noise=1e-4):
    """Votes only fall, by 0.3 a loss; the direct model reads the current rank."""
    coef = np.zeros((2, len(pp.FEATURES) + 1))
    coef[:, 1 + pp.FEATURES.index("share")] = 1.0
    coef[:, 1 + pp.FEATURES.index("losses")] = -0.3
    m = pp.Model(coef, [np.array([-noise, noise])] * pp.N_GROUPS, 0)
    w = np.r_[0.0, np.zeros(7)]
    w[3] = -3.0                                             # log(place)
    d = {k: {n: (np.zeros(7), np.ones(7), w) for n in pa.TOPS} for k in range(1, pa.LAST)}
    return pa.Learned(m, np.full(pa.SEASON_WEEKS, walk), carry, d)


def games(rows):
    """(id, days after the poll, a, b, margin)"""
    d = pd.DataFrame([{"game_id": i, "start_date": DAY + timedelta(days=d), "a": a, "b": b, "ca": "X", "cb": "Y", "site": 0,
                       "cg": False, "margin": m} for i, d, a, b, m in rows],
                     columns=["game_id", "start_date", "a", "b", "ca", "cb", "site", "cg", "margin"])
    return d.astype({"margin": float, "start_date": "datetime64[us]"})


def run(L, done=(), todo=(), n=300, **kw):
    f = kw.pop("f", None) or fit()
    return pa.simulate(L, 2027, poll(), kw.pop("day", DAY), f, kw.pop("now", f), games(done), games(todo).drop(columns="margin"),
                       kw.pop("ends", {}), 11.4, n, **kw)


def test_chances_add_up_and_are_in_order():
    sim = run(learned(walk=1.0, carry=0.2, noise=0.05), todo=[(i, i % 28 + 0.5, i, i + 30, np.nan) for i in range(1, 31)])
    for k in (2, 3, 4):
        for how in ("path", "direct"):
            for n in pa.TOPS:
                assert sim[k][f"{how}_{n}"].sum() == pytest.approx(n, abs=0.05)
            for small, big in zip(pa.TOPS, pa.TOPS[1:]):
                assert (sim[k][f"{how}_{small}"] <= sim[k][f"{how}_{big}"] + 1e-9).all()
        c = pa.chances(sim[k], k)
        assert (c["model_lo"] <= c["model_p"] + 1e-9).all() and (c["model_p"] <= c["model_hi"] + 1e-9).all()
        assert c[(c["kind"] == "rank") & (c["n"] == 2)]["model_p"].sum() == pytest.approx(1, abs=0.05)


def test_a_finished_loss_counts_and_later_games_reach_later_polls_only():
    sim = run(learned(), done=[(1, 2, 1, 40, -5.0)])                     # No. 1 lost this week
    assert sim[1].loc[1, "path_1"] == 0 and sim[2].loc[1, "path_1"] == 0 and sim[2].loc[2, "path_1"] > 0.95
    f = fit({1: -60.0, 70: 200.0})                                       # No. 1 cannot win its game in week 3
    sim = run(learned(), todo=[(1, 17, 1, 70, np.nan)], f=f)
    assert sim[2].loc[1, "path_1"] > 0.95 and sim[3].loc[1, "path_1"] == 0


def test_more_uncertain_ratings_spread_the_later_polls():
    todo = [(i, 7 * w + i % 6 + 0.5, i, i + 30, np.nan) for w in range(4) for i in range(1, 31)]
    calm, wild = (run(learned(walk=w), todo=todo, n=1500)[4]["path_5"] for w in (0.0, 6.0))
    assert ((wild * (1 - wild)).sum()) > ((calm * (1 - calm)).sum())


def test_tournament_brackets_play_out_only_before_they_begin():
    seen = []
    order = np.tile(np.arange(18), (5, 1))
    pa._bracket(order, lambda a, b, on: seen.append((a, b)) or np.minimum(a, b))       # better seed always wins
    assert len(seen) == 17                                               # 18 teams, one champion
    assert set(seen[-1][0]) | set(seen[-1][1]) == {0, 1}
    day = pa.last_poll(2027) - timedelta(days=7)
    f = fit(conf=lambda i: "Big" if i <= 10 else "Rest")
    L = learned()
    assert run(L, f=f, day=day, ends={"Big": 0}, weeks=1)[1].loc[1, "path_1"] < 1        # may lose in the bracket
    assert run(L, f=f, day=day, weeks=1)[1].loc[1, "path_1"] == 1                        # nothing to play


def test_known_pairings_stop_at_each_teams_next_game():
    g = pd.DataFrame({"start_date": [datetime(2027, 3, d) for d in (10, 10, 11, 12)], "a": [1, 3, 1, 1], "b": [2, 4, 3, 9],
                      "ca": ["X", "X", "X", "X"], "cb": ["X", "X", "X", "Y"], "site": 0})
    assert pa._hide_pairings(g).index.tolist() == [0, 1, 3]              # the final gives away who won


@pytest.mark.parametrize("season,day", [(2022, 14), (2023, 13), (2024, 18), (2025, 17), (2026, 16), (2027, 15)])
def test_last_poll_is_the_monday_after_selection_sunday(season, day):
    assert pa.last_poll(season).date() == date(season, 3, day)


def test_logistic_recovers_a_known_curve_and_survives_separation():
    rng = np.random.default_rng(0)
    X = np.c_[np.ones(20_000), rng.normal(size=20_000)]
    y = (rng.random(20_000) < 1 / (1 + np.exp(1 - 2 * X[:, 1]))).astype(float)
    assert pa._logistic(X, y) == pytest.approx([-1, 2], abs=0.1)
    w = pa._logistic(X, (X[:, 1] > 1).astype(float))                    # perfectly separable
    assert np.isfinite(w).all() and w[1] > 5


# --- Kept apart from the next poll ------------------------------------------------------------

@pytest.fixture
def con(tmp_path):
    c = db.connect(tmp_path / "a.duckdb")
    c.execute("INSERT INTO polls (season, season_type, week, poll_date, espn_id, team_id, rank, points, first_place) "
              "VALUES (2027, 2, 8, '2026-12-21 08:00:00', 1, 1, 8, 900, 0)")
    yield c
    c.close()


def contract(ticker, day, p=0.6, **kw):
    return {"ticker": ticker, "event_ticker": f"E-{day}", "season": 2027, "kind": "top", "n": 10, "conference": None,
            "target_date": day, "team_name": "T1", "team_id": 1, "settle_value": None, "yes_bid": 0.40, "yes_ask": 0.45,
            "volume": 10.0, "model_p": p, "model_lo": p, "model_hi": p} | kw


def test_later_polls_are_listed_and_scored_apart(con):
    now = datetime(2026, 12, 25, 12)
    kalshi.save(con, pd.DataFrame([contract("A", date(2026, 12, 28))]), now, "live")
    kalshi.save(con, pd.DataFrame([contract("B", date(2027, 1, 11), model_hi=0.7), contract("C", date(2027, 1, 4), model_lo=0.3)]), now, "ahead")
    p = fu.page(con, 2027)
    assert [(m["date"], m.get("ahead")) for m in p["markets"]] == [("2026-12-28", None), ("2027-01-04", 2), ("2027-01-11", 3)]
    assert [m["teams"][0]["value"] for m in p["markets"]] == [True, False, True]       # C fails in one of the methods
    why = p["markets"][2]["teams"][0]["why"]
    assert why.startswith("Unproven. Ranked No. 8 now.") and "60% and 70%" in why
    assert p["evals"]["live"]["bets"]["bets"] == 1 and p["evals"]["ahead"]["bets"]["bets"] == 1
    out = fu.text(p)
    assert out.index("UNPROVEN") > out.index("Value at the current price") and "AP top 10, Jan 11" in out


def test_update_prices_later_polls_but_not_the_final_one(con, monkeypatch):
    now = datetime(2026, 12, 25, 12)
    sim = pd.DataFrame({c: [0.5] for c in fu.POLL_COLS.values()}, index=[1])
    monkeypatch.setattr(pp, "project", lambda *a, **k: {"next_poll": datetime(2026, 12, 28, 8), "sim": sim, "rows": None, "cands": None, "games": None, "sd": 11.4})
    monkeypatch.setattr(pp, "refits", lambda *a, **k: [])
    ch = pd.DataFrame([{"team_id": 1, "kind": "top", "n": 10, "model_p": 0.5, "model_lo": 0.4, "model_hi": 0.6}])
    monkeypatch.setattr(pa, "project", lambda *a, **k: {2: {"date": date(2027, 1, 4), "chances": ch}})
    monkeypatch.setattr(kalshi, "team_ids", lambda *a: {"t1": 1, "t2": 2})
    days = {"DEC28": "Dec 28", "JAN04": "Jan 4", "APR06": "Apr 6"}

    def get(path):
        if path.startswith("/events?series_ticker=KXNCAAMBTOPAPRANK"):
            return {"events": [{"event_ticker": f"K-{k}T10", "title": f"Top 10 on {d} AP Poll"} for k, d in days.items()]}
        if "event_ticker=K-" in path:
            e = path.split("event_ticker=")[1].split("&")[0]
            return {"markets": [{"ticker": f"{e}-{t}", "yes_sub_title": t, "status": "active", "yes_bid_dollars": bid,
                                 "yes_ask_dollars": "0.5"} for t, bid in (("T1", "0.4"), ("T2", "0.0"))]}
        return {}
    r = fu.update(con, 2027, 11.4, date(2026, 12, 24), now, get)
    assert r["later"] == 1                                                # T2: no chance and no bid
    got = con.execute("SELECT source, ticker FROM kalshi_quotes ORDER BY 1, 2").fetchall()
    assert got == [("ahead", "K-JAN04T10-T1"), ("live", "K-DEC28T10-T1"), ("live", "K-DEC28T10-T2")]


def test_a_failure_in_later_polls_leaves_the_next_one(con, monkeypatch):
    sim = pd.DataFrame({c: [0.5] for c in fu.POLL_COLS.values()}, index=[1])
    monkeypatch.setattr(pp, "project", lambda *a, **k: {"next_poll": datetime(2026, 12, 28, 8), "sim": sim, "rows": None, "cands": None, "games": None, "sd": 11.4})
    monkeypatch.setattr(pp, "refits", lambda *a, **k: [])
    monkeypatch.setattr(kalshi, "team_ids", lambda *a: {"t1": 1})
    monkeypatch.setattr(pa, "project", lambda *a, **k: 1 / 0)
    get = lambda path: ({"events": [{"event_ticker": "K-T10", "title": "Top 10 on Dec 28 AP Poll"}]} if "TOPAPRANK&" in path else
                        {"markets": [{"ticker": "Z", "yes_sub_title": "T1", "status": "active", "yes_bid_dollars": "0.4", "yes_ask_dollars": "0.5"}]}
                        if "event_ticker=K-T10" in path else {})
    r = fu.update(con, 2027, 11.4, date(2026, 12, 24), datetime(2026, 12, 25, 12), get)
    assert r["stored"] == 1 and r["later"] == 0 and any(e.startswith("later AP polls: ZeroDivisionError") for e in r["errors"])


def test_later_reason_reads_from_the_side_of_the_bet():
    w = futures_why.Week(poll().assign(points=100), {1: ["beat X by 5"]}, {}, {})
    assert "put No at 30% and 40%" in futures_why.later_reason(w, 1, 2, "No", 0.6, 0.7)


def test_keeping_order_matches_the_next_poll_model_with_big_wins():
    rng = np.random.default_rng(3)
    n, t = 60, 45
    new = rng.random((n, t)) * (rng.random((n, t)) < 0.8) + 1e-9 * rng.random((n, t))
    rank = np.array([rng.permutation(np.r_[np.arange(1, 26), np.zeros(t - 25)]) for _ in range(n)])
    losses, big = rng.integers(0, 2, (n, t)), rng.random((n, t)) < 0.15
    want = np.array([pp._keep_order(new[i], rank[i], losses[i], big[i]) for i in range(n)])
    np.testing.assert_allclose(pa._keep_order(new, rank, losses, big), want)
    assert not np.allclose(want, [pp._keep_order(new[i], rank[i], losses[i]) for i in range(n)])      # the rule does something


def test_later_polls_use_the_early_weight_of_the_poll_each_week_starts_from(monkeypatch):
    seen = []
    real = pp.columns
    monkeypatch.setattr(pp, "columns", lambda *a: seen.append(a[-1]) or real(*a))
    day = datetime(2026, 11, 9, 8)
    run(learned(), day=day, weeks=3, n=20)
    assert seen == pytest.approx([pp.early_weight(2027, day + timedelta(days=7 * k)) for k in range(3)])
    assert seen[0] > seen[1] > seen[2]
