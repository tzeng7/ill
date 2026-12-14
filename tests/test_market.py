import numpy as np
import pandas as pd
import pytest

from ncaab import db, lines, market


def payload(game_id, books):
    return {"gameId": game_id, "season": 2026, "startDate": "2026-02-01T00:00:00Z",
            "homeTeamId": 1, "awayTeamId": 2, "lines": books}


def test_store_is_idempotent_and_consensus_averages_books():
    con = db.connect(":memory:")
    p = [payload(10, [{"provider": "A", "spread": -4, "overUnder": 140, "spreadOpen": -3, "overUnderOpen": 141},
                      {"provider": "B", "spread": -5, "overUnder": 142, "spreadOpen": None, "overUnderOpen": None}]),
         payload(11, [{"provider": "A", "spread": None, "overUnder": None}]),   # no line: skipped
         payload(12, [])]
    assert lines.store(con, p) == 2
    assert lines.store(con, p) == 2
    assert con.execute("SELECT count(*) FROM lines").fetchone()[0] == 2
    c = lines.consensus(con, [2026])
    assert len(c) == 1
    row = c.iloc[0]
    assert (row.books, row.spread, row.over_under, row.spread_open) == (2, -4.5, 141.0, -3.0)


def test_fetch_window_splits_a_capped_response(monkeypatch):
    con = db.connect(":memory:")
    monkeypatch.setattr(lines, "ROW_GUARD", 3)

    class Api:
        calls = []

        def get_lines(self, start_date_range, end_date_range):
            self.calls.append((start_date_range, end_date_range))
            n = 3 if len(self.calls) == 1 else 1
            return [payload(100 * len(self.calls) + i, [{"provider": "A", "spread": 1, "overUnder": 140}])
                    for i in range(n)]

    from datetime import date
    calls, rows = lines.fetch_window(Api(), con, date(2026, 1, 1), date(2026, 1, 9))
    assert calls == 3 and rows == 2
    assert con.execute("SELECT count(*) FROM api_calls WHERE endpoint = 'lines'").fetchone()[0] == 3


def frame(model, market, actual):
    n = len(model)
    return pd.DataFrame({"season": np.arange(n) % 3 + 2022, "model": model, "market": market,
                         "market_open": market, "margin": actual,
                         "model_total": np.full(n, 140.0), "over_under": np.full(n, 140.0),
                         "over_under_open": np.full(n, 140.0), "total": np.full(n, 140.0)})


def test_picks_count_wins_losses_and_pushes():
    # home side: model says +3 vs line +1 -> bet home; actual +2 covers (win)
    # model -1 vs line +1 -> bet away; actual +4 -> home covered (loss)
    # model +5 vs line +1 -> bet home; actual +1 -> push
    d = frame([3.0, -1.0, 5.0], [1.0, 1.0, 1.0], [2.0, 4.0, 1.0])
    r = market.picks(d, "spread").set_index("edge")
    assert r["bets"].sum() == 2 and r["wins"].sum() == 1 and r["pushes"].sum() == 1


def test_info_slope_finds_signal_only_when_it_exists():
    rng = np.random.default_rng(0)
    n = 20000
    truth = rng.normal(0, 10, n)
    mkt = truth + rng.normal(0, 2, n)
    useful = truth + rng.normal(0, 2, n)            # independent view of the truth
    useless = mkt + rng.normal(0, 2, n)             # line plus noise
    actual = truth + rng.normal(0, 11, n)
    b_useful, _ = market._info(actual, mkt, useful)
    b_useless, se = market._info(actual, mkt, useless)
    assert b_useful == pytest.approx(0.5, abs=0.08)
    assert abs(b_useless) < 3 * se
    d = frame(useful, mkt, actual)
    bl = market.blend(d, "spread")
    assert bl["blend RMSE"] < bl["line RMSE"]


def test_vs_open_uses_only_games_with_an_opener():
    d = frame([3.0, -1.0, 5.0, 2.0], [1.0, 1.0, 1.0, 0.0], [2.0, 4.0, 1.0, 3.0])
    d["market_open"] = [0.0, np.nan, 2.0, 1.0]
    v = market.vs_open(d, "spread")
    assert v["games"] == 3
    assert v["open RMSE"] == pytest.approx(np.sqrt((4 + 1 + 4) / 3))
    assert market.picks(d, "spread", line="open")["bets"].sum() == 3
