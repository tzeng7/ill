"""When and at what price each contract last traded."""

from datetime import date, datetime

import pandas as pd
import pytest

from ncaab import db, futures as fu, kalshi

NOW = datetime(2026, 12, 25, 21)


@pytest.fixture
def con(tmp_path):
    c = db.connect(tmp_path / "t.duckdb")
    yield c
    c.close()


def contracts(**volume):
    return pd.DataFrame([{"ticker": t, "event_ticker": "E", "season": 2027, "kind": "top", "n": 10, "conference": None,
                          "target_date": date(2026, 12, 28), "team_name": t, "team_id": i, "settle_value": None, "yes_bid": 0.4,
                          "yes_ask": 0.45, "volume": float(v), "model_p": 0.6, "model_lo": 0.6, "model_hi": 0.6}
                         for i, (t, v) in enumerate(volume.items(), 1)])


def test_last_trades_are_looked_up_only_when_volume_changed(con):
    asked = []

    def get(path):
        t = path.split("ticker=")[1].split("&")[0]
        asked.append(t)
        if t == "BAD":
            raise OSError("down")
        return {"trades": [{"created_time": "2026-12-25T07:15:30.123Z", "yes_price_dollars": "0.6000"}]}
    d = kalshi.add_last_trades(con, contracts(A=10, NONE=0, BAD=5), get).set_index("ticker")
    assert sorted(asked) == ["A", "BAD"]
    assert d.loc["A", "last_price"] == 0.6 and d.loc["A", "last_trade_at"] == pd.Timestamp("2026-12-25 07:15:30.123")
    assert d.loc[["NONE", "BAD"], "last_trade_at"].isna().all()
    kalshi.save(con, d.reset_index(), NOW, "live")
    asked.clear()
    again = kalshi.add_last_trades(con, contracts(A=10, BAD=5), get).set_index("ticker")
    assert asked == ["BAD"] and again.loc["A", "last_price"] == 0.6     # a failed lookup is tried again
    asked.clear()
    kalshi.add_last_trades(con, contracts(A=11), get)
    assert asked == ["A"]


def test_the_page_tells_never_traded_from_unknown(con):
    d = contracts(A=10, NONE=0, BAD=5).assign(last_trade_at=[pd.Timestamp("2026-12-25 07:15"), pd.NaT, pd.NaT], last_price=[0.6, None, None])
    kalshi.save(con, d, NOW, "live")
    t = {x["team"]: (x["traded"], x["last_at"], x["last_price"]) for x in fu.page(con, 2027)["markets"][0]["teams"]}
    assert t == {"A": (True, "2026-12-25T07:15+00:00", 0.6), "NONE": (False, None, None), "BAD": (True, None, None)}


def test_prices_without_trade_details_still_store(con):
    assert kalshi.save(con, contracts(A=10).assign(volume=float("nan")), NOW, "replay") == 1
    assert con.execute("SELECT last_trade_at, last_price FROM kalshi_quotes").fetchall() == [(None, None)]


def test_old_trades_come_from_the_archive(con):
    get = lambda path: {"trades": [{"created_time": "2026-10-26T08:00:00Z", "yes_price_dollars": "0.99"}] if path.startswith("/historical/") else []}
    d = kalshi.add_last_trades(con, contracts(A=1), get)
    assert d["last_trade_at"][0] == pd.Timestamp("2026-10-26 08:00") and d["last_price"][0] == 0.99
