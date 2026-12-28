"""Kalshi's women's futures: national title and power-conference tournaments.

Same price storage, value rule and scoring as the men's (futures, kalshi), with three differences:

- The title is simulated from the ratings: each run shifts every team at random (teams change
  before March), picks and seeds a 64-team field, and plays it, top-4 seeds at home for two rounds.
- There are no women's betting lines or outside ratings, so the range runs over three starting
  points for the same ratings: who is playing this season (ours), last season's team, and none.
- A value is not listed, and not counted as a paper bet, when a regular who could make it false
  is missing or just back (`regulars`), or when almost nothing is for sale at that price.
"""

from __future__ import annotations

from datetime import date, datetime

import duckdb
import numpy as np
import pandas as pd

from . import blowout, futures, kalshi, matchup, ratings

N_SIMS = 20_000
TITLE_SERIES = "KXWMARMAD"
CONF_SERIES = {"SEC": "KXNCAAWBSEC", "Big Ten": "KXNCAAWBBIGTEN", "ACC": "KXNCAAWBACC",
               "Big 12": "KXNCAAWBBIG12", "Big East": "KXNCAAWBBIGEAST"}
FIELD = {"ACC": 15, "Big Ten": 15}      # tournament field when the conference has more teams
DRIFT = 0.026           # SD in points of a team's change per day until the games: 2.6 from December 23 to April
MIN_SIZE = 10.0         # dollars for sale at the price; less is not a price anyone can use
THIN = 5000             # contracts ever traded in a market, below which the page calls it thinly traded

REGULAR_MIN = 20.0      # minutes a game
REGULAR_GAMES = 3
RIVAL = 0.10            # a No bet leans on teams with this chance; the page names those missing a regular
BACK_GAMES = 5          # a regular's first games after an absence ...
BACK_AFTER = 3          # ... of at least this many

POOL = 90               # best-rated teams the field is picked from
SEED_ORDER = [1, 16, 8, 9, 5, 12, 4, 13, 6, 11, 3, 14, 7, 10, 2, 15]


# --- Chances ------------------------------------------------------------------------

def simulate_title(x: np.ndarray, hca: float, sd: float, drift: float, n: int = N_SIMS, seed: int = 0) -> np.ndarray:
    """Title chance per team. x: strength in points, at least 64 teams."""
    rng = np.random.default_rng(seed)
    s = x + rng.normal(0, drift, (n, len(x)))
    # The committee sees most, not all, of how a team has changed.
    sel = np.argsort(-(x + 0.7 * (s - x) + rng.normal(0, 1.5, s.shape)), axis=1)[:, :64]
    lines = sel.reshape(n, 16, 4).copy()                    # seed line, region
    lines[:, 1::2] = lines[:, 1::2, ::-1]
    order = [i - 1 for i in SEED_ORDER]
    cur = np.concatenate([lines[:, order, r] for r in (0, 3, 1, 2)], axis=1)
    seed_ = np.tile(np.array(SEED_ORDER), (n, 4))
    rows = np.arange(n)[:, None]
    for rnd in range(6):
        a, b, sa, sb = cur[:, ::2], cur[:, 1::2], seed_[:, ::2], seed_[:, 1::2]
        m = s[rows, a] - s[rows, b]
        if rnd < 2:
            m = m + hca * ((sa <= 4).astype(int) - (sb <= 4).astype(int))
        stretch, start = blowout.STRETCH["women"]
        m = m + np.sign(m) * stretch * np.maximum(np.abs(m) - start, 0)
        won = m + rng.normal(0, sd, m.shape) > 0
        cur, seed_ = np.where(won, a, b), np.where(won, sa, sb)
    return np.bincount(cur[:, 0], minlength=len(x)) / n


def fits(con: duckdb.DuckDBPyConnection, season: int, as_of: date) -> dict[str, ratings.Fit]:
    """Ratings from three starting points. The first is ours."""
    prior = ratings.preseason_prior(con, season)
    out = {"players": ratings.fit(con, season, as_of, prior=prior)}
    share = ratings.ROSTER_SHARE
    try:
        ratings.ROSTER_SHARE = 0.0
        out["last season"] = ratings.fit(con, season, as_of, prior=prior)
    finally:
        ratings.ROSTER_SHARE = share
    out["this season"] = ratings.fit(con, season, as_of, prior_regress=0.0)
    return out


def _points(f: ratings.Fit) -> tuple[pd.Series, float]:
    """Points against an average team by team_id, and the home edge in points."""
    k = f.avg_tempo / 100
    return f.ratings.set_index("team_id")["adj_em"] * k, 2 * f.hca * k


def _spread(p: dict[str, pd.Series], **cols) -> pd.DataFrame:
    d = pd.DataFrame(p).fillna(0.0)
    return pd.DataFrame({"team_id": d.index, "model_p": d["players"].to_numpy(), "model_lo": d.min(axis=1).to_numpy(),
                         "model_hi": d.max(axis=1).to_numpy(), **cols})


def price_title(fs: dict[str, ratings.Fit], season: int, as_of: date, sd: float, n: int = N_SIMS) -> pd.DataFrame:
    """Title chances: team_id, model_p, model_lo, model_hi. Empty from Selection Sunday on: the real
    bracket is then known, which this does not use."""
    if as_of >= date(season, 3, 13):
        return pd.DataFrame()
    drift = DRIFT * (date(season, 4, 2) - as_of).days
    p = {}
    for k, f in fs.items():
        x, hca = _points(f)
        x = x.sort_values(ascending=False)[:POOL]
        p[k] = pd.Series(simulate_title(x.to_numpy(), hca, sd, drift, n), index=x.index)
    return _spread(p, kind="title", conference=None)


def price_conf(con: duckdb.DuckDBPyConnection, fs: dict[str, ratings.Fit], season: int, conf: str, as_of: date,
               sd: float, past: bool = False, n: int = N_SIMS) -> pd.DataFrame:
    """Conference tournament chances, like price_title. past: take the games after `as_of` from the
    stored results, scores unused. Empty once the tournament has started."""
    r = fs["players"].ratings
    teams = sorted(r.loc[r["conference"] == conf, "team_id"].astype(int))
    g = futures.conf_games(con, season, conf)
    day = pd.to_datetime(g["start_date"]).dt.date
    if not teams or (g["tourney"] & (day <= as_of)).any():
        return pd.DataFrame()
    done, cols = g[~g["tourney"] & (day <= as_of)], ["a", "b", "site", "margin"]
    if past:
        todo = g[~g["tourney"] & (day > as_of)].assign(margin=np.nan)
    else:
        u = con.execute("""SELECT game_id, home_team_id AS a, away_team_id AS b, NULL::DOUBLE AS margin,
                                  CASE WHEN coalesce(neutral_site, false) THEN 0 ELSE 1 END AS site
                           FROM schedule WHERE season = ? AND start_date::DATE > ? AND start_date < ?
                             AND NOT (coalesce(neutral_site, false) AND month(start_date) = 3)
                             AND coalesce(status, '') NOT IN ('STATUS_CANCELED', 'STATUS_POSTPONED')""",
                        [season, as_of, datetime(season, 3, 31)]).df()
        todo = u[u["a"].isin(teams) & u["b"].isin(teams) & ~u["game_id"].isin(done["game_id"])]
    ix = {t: i for i, t in enumerate(teams)}
    parts = [d[cols].astype(float) for d in (done, todo) if len(d)]
    games = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=cols, dtype=float)
    games = games[games["a"].isin(ix) & games["b"].isin(ix)]
    games = games.assign(a=games["a"].map(ix).astype(int), b=games["b"].map(ix).astype(int))
    drift = DRIFT * max((date(season, 3, 7) - as_of).days, 0)
    p = {}
    for k, f in fs.items():
        x, hca = _points(f)
        x = x.reindex(teams).fillna(0.0).to_numpy()
        p[k] = pd.Series(futures.simulate_conf(x, games, min(FIELD.get(conf, 99), len(teams)), hca, sd, drift, n)[1],
                         index=teams)
    return _spread(p, kind="tourney", conference=conf)


# --- Regulars who are missing or just back ----------------------------------------------

def regulars(con: duckdb.DuckDBPyConnection, season: int, as_of: date) -> pd.DataFrame:
    """Regulars whose team may not be what its rating says: team_id, name, mpg, status, games.

    'out': averages REGULAR_MIN minutes and missed the team's latest game(s); games = how many in a
    row. Dropped once she has missed more games than she played, because the results then show the
    team without her. 'back': has played only `games` (up to BACK_GAMES) since missing BACK_AFTER
    or more in a row.
    """
    d = con.execute("""
        WITH g AS (SELECT team_id, game_id, row_number() OVER (PARTITION BY team_id ORDER BY max(start_date) DESC, game_id) - 1 AS ago
                   FROM player_lines WHERE season = ? AND start_date::DATE <= ? GROUP BY team_id, game_id)
        SELECT team_id, athlete_id, name, minutes, ago, max(ago) OVER (PARTITION BY team_id) AS first
        FROM player_lines JOIN g USING (team_id, game_id) ORDER BY team_id, athlete_id, ago""", [season, as_of]).df()
    out = []
    for (team, _), p in d.groupby(["team_id", "athlete_id"]):
        ago, n = p["ago"].to_numpy(), len(p)
        row = {"team_id": int(team), "name": p["name"].iloc[0]}
        if ago[0] > 0:
            if n >= REGULAR_GAMES and p["minutes"].mean() >= REGULAR_MIN and ago[0] <= n:
                out.append(row | {"mpg": p["minutes"].mean(), "status": "out", "games": int(ago[0])})
            continue
        gaps = np.diff(np.append(ago, p["first"].iloc[0] + 1)) - 1       # team games missed before each one played
        for i in range(min(BACK_GAMES, n)):
            if gaps[i] >= BACK_AFTER:
                if (mpg := p["minutes"].iloc[:i + 1].mean()) >= REGULAR_MIN:
                    out.append(row | {"mpg": mpg, "status": "back", "games": i + 1})
                break
    return pd.DataFrame(out, columns=["team_id", "name", "mpg", "status", "games"])


def warning(reg: pd.DataFrame, team_id: int) -> str | None:
    s = []
    for r in reg[reg["team_id"] == team_id].sort_values("mpg", ascending=False).itertuples():
        k = "game" if r.games == 1 else f"{r.games} games"
        s.append(f"{r.name} ({r.mpg:.0f} minutes a game) " +
                 (f"missed the last {k}." if r.status == "out" else f"has played only {r.games} since missing time."))
    return " ".join(s) or None


# --- Prices ------------------------------------------------------------------------------

def events(season: int) -> list[dict]:
    yy = f"{season % 100:02d}"
    return [{"kind": "title", "event_ticker": f"{TITLE_SERIES}-{yy}"}] + [
        {"kind": "tourney", "conference": c, "event_ticker": f"{s}-{yy}"} for c, s in CONF_SERIES.items()]


def for_sale(side: str, bid: float, ask: float, bid_size: float, ask_size: float) -> float:
    """Dollars it takes to buy everything offered at the best price. Buying No fills a Yes bid."""
    v = ask * ask_size if side == "Yes" else (1 - bid) * bid_size
    return 0.0 if pd.isna(v) else float(v)


def skip_reason(r, reg: pd.DataFrame) -> str | None:
    """Why this contract's value should not be used: 'player', 'size' or None."""
    v = futures.value(r.model_p, r.yes_bid, r.yes_ask)
    if v is None:
        return None
    risky = "out" if v["side"] == "Yes" else "back"
    if ((reg["team_id"] == r.team_id) & (reg["status"] == risky)).any():
        return "player"
    return "size" if for_sale(v["side"], r.yes_bid, r.yes_ask, r.yes_bid_size, r.yes_ask_size) < MIN_SIZE else None


def update(con: duckdb.DuckDBPyConnection, season: int, sd: float, as_of: date, now: datetime, get=None) -> dict:
    """Fetch current prices, price them, store both. One market failing leaves the others."""
    ids, errors, frames = kalshi.team_ids(con, season), [], []
    fs = fits(con, season, as_of)
    for e in events(season):
        try:
            p = (price_title(fs, season, as_of, sd) if e["kind"] == "title"
                 else price_conf(con, fs, season, e["conference"], as_of, sd))
            c = kalshi.rows(e, kalshi._markets(e["event_ticker"], get), ids, season) if len(p) else pd.DataFrame()
            if len(c):
                frames.append(futures.attach(c[c["status"].isin(("active", "open"))], p, []))
        except Exception as x:
            errors.append(f"{e['event_ticker']}: {type(x).__name__}: {x}")
    d = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    stored = 0
    if len(d):
        reg = regulars(con, season, as_of)
        d["skip"] = [skip_reason(r, reg) for r in d.itertuples()]
        stored = kalshi.save(con, d, now, "live")
    settled = 0
    try:
        settled = kalshi.settle(con, get)
    except Exception as x:
        errors.append(f"results: {type(x).__name__}: {x}")
    return {"stored": stored, "errors": errors, "settled": settled,
            "unmatched": sorted(set(d.loc[d["team_id"].isna(), "team_name"])) if len(d) else []}


# --- Record and page ----------------------------------------------------------------------

def evaluate(con: duckdb.DuckDBPyConnection) -> dict:
    """futures.evaluate for these markets. Paper bets follow the page's listing rule."""
    d = futures._priced(con, "live")
    if d.empty:
        return {}
    b = futures.paper_bets(d.assign(usable=d["usable"] & d["skip"].isna()))
    kinds = {"National title": d["kind"] == "title", "Conference tournament": d["kind"] == "tourney"}
    return {"live": {"from": str(d["quoted_at"].min().date()), "to": str(d["quoted_at"].max().date()),
                     "all": futures.accuracy(d), "bets": futures._bets(b),
                     "by_kind": {k: {"accuracy": futures.accuracy(d[m]),
                                     "bets": None if b.empty else futures._bets(b[b["ticker"].isin(d.loc[m, "ticker"])])}
                                 for k, m in kinds.items() if m.any()}}}


def page(con: duckdb.DuckDBPyConnection, season: int) -> dict | None:
    """The latest prices next to our chances. None before the first fetch."""
    last = con.execute("""SELECT max(quoted_at) FROM kalshi_quotes JOIN kalshi_markets USING (ticker)
                          WHERE source = 'live' AND season = ?""", [season]).fetchall()[0][0]
    if last is None:
        return None
    d = con.execute("""SELECT q.*, m.* EXCLUDE (ticker) FROM kalshi_quotes q JOIN kalshi_markets m USING (ticker)
                       WHERE source = 'live' AND season = ? AND quoted_at = ? AND settle_value IS NULL""", [season, last]).df()
    as_of = matchup.latest_as_of(con, season)
    rt = con.execute("""SELECT team_id, r.adj_em * f.avg_tempo / 100 AS pts, team, conference
                        FROM ratings r JOIN rating_fits f USING (season, as_of)
                        WHERE season = ? AND as_of = ? ORDER BY pts DESC""", [season, as_of]).df().set_index("team_id")
    reg = regulars(con, season, as_of)
    markets = []
    for e in events(season):
        g = d[d["event_ticker"] == e["event_ticker"]]
        if g.empty:
            continue
        conf, volume = e.get("conference"), float(g["volume"].sum())
        among = rt if conf is None else rt[rt["conference"] == conf]
        rows, hurt = [], set(reg.loc[reg["status"] == "out", "team_id"])
        rivals = [int(x) for x in g.loc[g["model_p"] >= RIVAL, "team_id"] if x in hurt]
        for r in g[(g["model_p"] >= 0.005) | (g["yes_bid"] >= 0.01)].sort_values(["model_p", "yes_bid"], ascending=False).itertuples():
            t, v = int(r.team_id), futures.value(r.model_p, r.yes_bid, r.yes_ask)
            ok = bool(v and v["edge"] >= futures.MIN_EDGE and r.yes_ask - r.yes_bid <= futures.MAX_SPREAD
                      and futures.holds(r, v["side"]))
            skip = None if pd.isna(r.skip) else r.skip
            rows.append({"id": t, "team": rt["team"].get(t, r.team_name), "p": round(r.model_p, 4),
                         "lo": round(r.model_lo, 4), "hi": round(r.model_hi, 4), "bid": r.yes_bid, "ask": r.yes_ask,
                         "side": v and v["side"], "price": v and round(v["price"], 4), "edge": v and round(v["edge"], 4),
                         "size": v and round(for_sale(v["side"], r.yes_bid, r.yes_ask, r.yes_bid_size, r.yes_ask_size), 2),
                         "volume": round(r.volume), "value": ok and skip is None, "skip": skip if ok else None,
                         "warn": warning(reg, t), "rivals": [rt["team"].get(x, "") for x in rivals if x != t] if v and v["side"] == "No" else [],
                         "why": _why(among, t, conf)})
        markets.append({"key": e["event_ticker"], "kind": e["kind"], "conf": conf, "volume": round(volume),
                        "thin": volume < THIN, "label": "National title" if conf is None else f"{conf} tournament", "teams": rows})
    through = con.execute("SELECT max(start_date) FROM player_lines WHERE season = ?", [season]).fetchall()[0][0]
    return {"season": season, "quoted_at": last.isoformat(timespec="minutes") + "+00:00", "min_edge": futures.MIN_EDGE,
            "min_size": MIN_SIZE, "players_through": through and str(through.date()), "markets": markets, "evals": evaluate(con)}


def _why(among: pd.DataFrame, team: int, conf: str | None) -> str | None:
    """Where our ratings put the team among those it has to beat. among: best first."""
    if team not in among.index or len(among) < 2:
        return None
    i, pts = among.index.get_loc(team), among["pts"]
    j = 1 if i == 0 else 0
    return (f"We rate them No. {i + 1} {'in the country' if conf is None else 'in the ' + conf}, "
            f"{abs(pts.iloc[i] - pts.iloc[j]):.1f} points {'ahead of' if i == 0 else 'behind'} {among['team'].iloc[j]}.")


def text(p: dict | None, top: int = 15) -> str:
    if p is None:
        return "no women's Kalshi prices stored yet"
    rows = sorted(((t, m) for m in p["markets"] for t in m["teams"] if t["value"] or t["skip"]), key=lambda x: -x[0]["edge"])
    L = [f"Women's values at the current price: {sum(t['value'] for t, _ in rows)} listed, {sum(not t['value'] for t, _ in rows)} held back"]
    for t, m in rows[:top]:
        L.append(f"  {m['label']:20} {t['team'][:18]:18} {t['side']:3} at {t['price'] * 100:4.1f}c  ours "
                 f"{(t['p'] if t['side'] == 'Yes' else 1 - t['p']):4.0%}  value {t['edge'] * 100:+5.1f}c  ${t['size']:.0f} for sale"
                 + ("" if t["value"] else f"  HELD BACK: {t['warn'] if t['skip'] == 'player' else 'almost nothing for sale'}"))
    return "\n".join(L)


# --- Backtest (no prices) -------------------------------------------------------------------

BACKTEST_DATES = ((-1, 12, 23), (0, 1, 15), (0, 2, 5), (0, 2, 25))


def backtest(con: duckdb.DuckDBPyConnection, season: int, sd: float, n: int = 5000) -> pd.DataFrame:
    """One past season priced on four dates from data before each: kind, conference, date, team_id, p, lo, hi, y."""
    won = con.execute("""SELECT team_id FROM team_games WHERE season = ? AND tournament = 'NCAA' AND pts > opp_pts
                         ORDER BY start_date DESC LIMIT 1""", [season]).fetchall()
    out = []
    for dy, m, day in BACKTEST_DATES:
        d = date(season + dy, m, day)
        fs = fits(con, season, d)
        got = [(price_title(fs, season, d, sd, n), won[0][0])] if won else []
        for c in CONF_SERIES:
            t = futures.conf_games(con, season, c)
            t = t[t["tourney"]]
            if len(t):
                got.append((price_conf(con, fs, season, c, d, sd, past=True, n=n),
                            t.iloc[-1]["a"] if t.iloc[-1]["margin"] > 0 else t.iloc[-1]["b"]))
        out += [p.assign(season=season, date=d, y=(p["team_id"] == w).astype(float)) for p, w in got if len(p)]
    return pd.concat(out, ignore_index=True)


def summarize(b: pd.DataFrame) -> pd.DataFrame:
    """Per kind and month: log loss of the champion's chance (lower is better) next to guessing
    evenly, and how often our favorite was said to win and did."""
    b = b.assign(month=pd.to_datetime(b["date"]).dt.strftime("%m"), conference=b["conference"].fillna("all"))
    race = b.groupby(["kind", "month", "date", "conference"])
    r = pd.DataFrame({"ours": race.apply(lambda g: -np.log(max(float(g.loc[g["y"] == 1, "model_p"].sum()), 5e-4)), include_groups=False),
                      "even": race.size().pipe(np.log), "favorite_said": race["model_p"].max(),
                      "favorite_won": race.apply(lambda g: g.loc[g["model_p"].idxmax(), "y"], include_groups=False)})
    return r.groupby(["kind", "month"]).mean().join(r.groupby(["kind", "month"]).size().rename("races"))
