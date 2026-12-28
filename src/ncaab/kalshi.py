"""Kalshi futures prices, from Kalshi's public market-data API (no key, read only).

Only the contracts the model can price are fetched (ncaab.futures):

- AP poll: top 5 / 10 / 25 and exact rank 1 / 2 / 3, for the next poll
- regular-season champion and conference tournament champion of the power conferences

A Yes contract pays $1 when it happens. Ties split the dollar: two teams tied for
5th pay $0.50 each, and co-champions of a regular season pay 1/N each.
Nothing here places an order.
"""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone

import duckdb
import pandas as pd

from . import odds

BASE = "https://api.elections.kalshi.com/trade-api/v2"
TIMEOUT_S = 20
BATCH = 50                  # tickers per price-history request
TRADE_LOOKUPS = 3           # last-trade requests at a time
FEE_RATE = 0.07             # taker fee per contract = 0.07 * price * (1 - price)
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
POLL_SERIES = {"top": "KXNCAAMBTOPAPRANK", "rank": "KXNCAAMBAPRANK"}
CONF_SERIES = {
    "Big Ten": {"reg": "KXNCAAMBBIGTENREG", "tourney": "KXNCAAMBBIG10"},
    "ACC": {"reg": "KXNCAAMBACCREG", "tourney": "KXNCAAMBACC"},
    "SEC": {"reg": "KXNCAAMBSECREG", "tourney": "KXNCAAMBSEC"},
    "Big 12": {"reg": "KXNCAAMBBIG12REG", "tourney": "KXNCAAMBBIG12"},
    "Big East": {"reg": "KXNCAAMBBIGEASTREG", "tourney": "KXNCAAMBBIGEAST"},
}
ALIASES = {"miami fl": "miami", "st thomas": "st thomas minnesota"}


def _get(path: str):
    """GET a JSON document; waits and retries when Kalshi says too many requests."""
    req = urllib.request.Request(f"{BASE}{path}", headers={"User-Agent": "ncaab-dashboard"})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=TIMEOUT_S) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code != 429 or attempt == 4:
                raise
            time.sleep(1.5 * (attempt + 1))


def _fetch(path: str, get=None):
    return (get or _get)(path)


def fee(price: float) -> float:
    """Taker fee per $1 contract, before Kalshi rounds the whole order up to a cent."""
    return FEE_RATE * price * (1 - price)


def _money(m: dict, key: str) -> float | None:
    """A price: `yes_bid_dollars` in market data, or bare `close` in the historical files."""
    v = m.get(f"{key}_dollars", m.get(key))
    return None if v in (None, "") else float(v)


def settle_value(m: dict) -> float | None:
    """What a Yes contract paid, or None while the market is open or not yet final."""
    if m.get("status") not in ("finalized", "settled"):
        return None
    v = _money(m, "settlement_value")
    if v is not None:
        return v
    return {"yes": 1.0, "no": 0.0}.get(m.get("result"))


def poll_events(events: list[dict], day: date) -> list[dict]:
    """The events about the AP poll released on `day`: kind, n, event ticker."""
    label = re.compile(rf"\b{MONTHS[day.month - 1]} {day.day} AP Poll", re.I)
    out = []
    for e in events:
        k = re.search(r"([TR])K?(\d+)$", e["event_ticker"])
        if k and label.search(e.get("title") or ""):
            out.append({"kind": "top" if k[1] == "T" else "rank", "n": int(k[2]),
                        "event_ticker": e["event_ticker"], "target_date": day})
    return out


def _events(series: str, get) -> list[dict]:
    out, cursor = [], ""
    while True:
        j = _fetch(f"/events?series_ticker={series}&limit=200" + (f"&cursor={cursor}" if cursor else ""), get)
        out += j.get("events") or []
        cursor = j.get("cursor")
        if not cursor:
            return out


def _markets(event: str, get, historical: bool = False) -> list[dict]:
    root = "/historical/markets" if historical else "/markets"
    return _fetch(f"{root}?event_ticker={event}&limit=500", get).get("markets") or []


def team_ids(con: duckdb.DuckDBPyConnection, season: int) -> dict[str, int]:
    rows = con.execute("SELECT DISTINCT team_id, team FROM d1_team_games WHERE season = ?", [season]).fetchall()
    return {odds.norm(n): int(t) for t, n in rows}


def rows(event: dict, markets: list[dict], ids: dict[str, int], season: int) -> pd.DataFrame:
    """One row per contract of an event: the kalshi_markets columns plus the current price."""
    out = []
    for m in markets:
        name = m.get("yes_sub_title") or m.get("no_sub_title") or ""
        key = odds.norm(name)
        out.append({"ticker": m["ticker"], "event_ticker": event["event_ticker"], "season": season,
                    "kind": event["kind"], "n": event.get("n"), "conference": event.get("conference"),
                    "target_date": event.get("target_date"), "team_name": name,
                    "team_id": ids.get(ALIASES.get(key, key)), "settle_value": settle_value(m),
                    "yes_bid": _money(m, "yes_bid"), "yes_ask": _money(m, "yes_ask"),
                    "yes_bid_size": float(m.get("yes_bid_size_fp") or 0), "yes_ask_size": float(m.get("yes_ask_size_fp") or 0),
                    "volume": float(m.get("volume_fp") or 0), "status": m.get("status")})
    return pd.DataFrame(out)


def list_polls(get=None) -> list[dict]:
    """Every AP poll event Kalshi has, for any date."""
    return [e for s in POLL_SERIES.values() for e in _events(s, get)]


def fetch_polls(season: int, day: date, ids: dict[str, int], get=None, listed: list[dict] | None = None) -> pd.DataFrame:
    """Contracts on the AP poll released on `day`. listed: list_polls(), to look up several days with one listing."""
    ev = poll_events(list_polls(get) if listed is None else listed, day)
    return _concat([rows(e, _markets(e["event_ticker"], get), ids, season) for e in ev])


def conf_events(season: int) -> list[dict]:
    return [{"kind": k, "conference": c, "event_ticker": f"{s}-{season % 100:02d}"}
            for c, by in CONF_SERIES.items() for k, s in by.items()]


def fetch_confs(season: int, ids: dict[str, int], get=None) -> pd.DataFrame:
    return _concat([rows(e, _markets(e["event_ticker"], get), ids, season) for e in conf_events(season)])


def _concat(frames: list[pd.DataFrame]) -> pd.DataFrame:
    frames = [f for f in frames if not f.empty]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def prices_at(tickers: list[str], when: datetime, get=None, historical: bool = False
              ) -> dict[str, tuple[float | None, float | None]]:
    """{ticker: (yes bid, yes ask)} at the end of the last hour at or before `when` (naive UTC).

    A quiet market has no candle for most hours, so the last one before counts. Markets
    settled long ago live in Kalshi's historical files, which answer one ticker at a time.
    """
    end = int(when.replace(tzinfo=timezone.utc).timestamp())
    out = {}
    if historical:
        start = end - int(timedelta(days=30).total_seconds())
        got = [(t, _fetch(f"/historical/markets/{t}/candlesticks?start_ts={start}&end_ts={end}&period_interval=60", get))
               for t in tickers]
    else:
        got = []
        for i in range(0, len(tickers), BATCH):
            j = _fetch(f"/markets/candlesticks?market_tickers={','.join(tickers[i:i + BATCH])}&start_ts={end - 3600}"
                    f"&end_ts={end}&period_interval=60&include_latest_before_start=true", get)
            got += [(m["market_ticker"], m) for m in j.get("markets") or []]
    for t, j in got:
        past = [c for c in j.get("candlesticks") or [] if c["end_period_ts"] <= end]
        if past:
            c = max(past, key=lambda c: c["end_period_ts"])
            out[t] = _money(c["yes_bid"], "close"), _money(c["yes_ask"], "close")
    return out


def add_last_trades(con: duckdb.DuckDBPyConnection, d: pd.DataFrame, get=None) -> pd.DataFrame:
    """d with last_trade_at (naive UTC) and last_price (of Yes), for contracts that ever traded.

    Kalshi answers one contract at a time, so a contract whose volume has not changed since it was
    last stored keeps the stored trade. A lookup that fails leaves the contract without one."""
    old = {t: (v, at, p) for t, v, at, p in con.execute("""
        SELECT ticker, arg_max(volume, quoted_at), max(last_trade_at), arg_max(last_price, quoted_at)
        FROM kalshi_quotes WHERE last_trade_at IS NOT NULL GROUP BY 1""").fetchall()}

    def newest(x):
        t, volume = x
        if not volume > 0:
            return None, None
        if t in old and old[t][0] == volume:
            return old[t][1:]
        try:
            got = next((x for root in ("markets", "historical")                  # trades older than about two months move
                        if (x := _fetch(f"/{root}/trades?ticker={t}&limit=1", get).get("trades"))), [])
            return (pd.Timestamp(got[0]["created_time"]).tz_convert(None), _money(got[0], "yes_price")) if got else (None, None)
        except Exception:
            return None, None
    with ThreadPoolExecutor(TRADE_LOOKUPS) as pool:
        got = list(pool.map(newest, zip(d["ticker"], d["volume"])))
    return d.assign(last_trade_at=pd.to_datetime([g[0] for g in got]), last_price=[float("nan") if g[1] is None else g[1] for g in got])


# --- Storage -----------------------------------------------------------------

MARKET_COLS = ["ticker", "event_ticker", "season", "kind", "n", "conference", "target_date",
               "team_name", "team_id", "settle_value"]
EXTRA_COLS = {"yes_bid_size": float("nan"), "yes_ask_size": float("nan"), "skip": None}     # optional in save()
QUOTE_COLS = ["quoted_at", "ticker", "source", "yes_bid", "yes_ask", "volume", "model_p", "model_lo", "model_hi",
              "last_trade_at", "last_price", *EXTRA_COLS]


def save(con: duckdb.DuckDBPyConnection, df: pd.DataFrame, when: datetime, source: str) -> int:
    """Store priced contracts (rows with a model_p). Returns how many."""
    d = df[df["model_p"].notna()].assign(quoted_at=when, source=source)
    if d.empty:
        return 0
    for col, none in (("last_trade_at", pd.NaT), ("last_price", float("nan"))):        # old prices have neither
        d[col] = d[col] if col in d else none
    for col in ("n", "team_id"):
        d[col] = d[col].astype("Int64")
    for col, none in EXTRA_COLS.items():
        d[col] = d[col] if col in d else none
    d["skip"] = d["skip"].astype("string")
    con.register("new_k", d)
    try:
        con.execute(f"INSERT OR REPLACE INTO kalshi_markets BY NAME SELECT {', '.join(MARKET_COLS)} FROM new_k")
        con.execute(f"INSERT OR REPLACE INTO kalshi_quotes BY NAME SELECT {', '.join(QUOTE_COLS)} FROM new_k")
    finally:
        con.unregister("new_k")
    return len(d)


def settle(con: duckdb.DuckDBPyConnection, get=None) -> int:
    """Fill in results for stored contracts that have finished. Returns how many."""
    n = 0
    for (event,) in con.execute("SELECT DISTINCT event_ticker FROM kalshi_markets WHERE settle_value IS NULL").fetchall():
        for m in _markets(event, get) or _markets(event, get, historical=True):
            v = settle_value(m)
            if v is not None:
                n += len(con.execute("""UPDATE kalshi_markets SET settle_value = ? WHERE ticker = ?
                                        AND settle_value IS NULL RETURNING ticker""", [v, m["ticker"]]).fetchall())
    return n
