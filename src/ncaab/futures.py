"""Our chance for each Kalshi futures contract, the value at the current price, and the evals.

Three models:

- Contracts on the next AP poll use the poll projection (ncaab.pollproj) as it is.
- Contracts on the AP polls 2 to 4 weeks out use ncaab.pollahead. They are new and marked unproven:
  stored under their own source ('ahead'), listed apart, and scored apart from the next poll.
  The final poll in April is not priced.
- Conference contracts simulate the rest of the conference schedule, then the
  tournament bracket. Team strength averages the stats ratings and the ratings
  fitted to betting lines, the same 50/50 blend as game projections. Each
  simulation also shifts every team's strength at random, because teams change
  before March (`drift_sd`).

Every price is stored next to the model's chance at that moment (kalshi_quotes) and
scored once the contract pays out (`evaluate`): against Kalshi's own price, and as
paper bets. `replay` rebuilds past weeks the same way, using only data from before
each price.

model_lo and model_hi are the lowest and highest chance across versions of the model:
the blend, stats ratings alone, line ratings alone, and an outside rating alone
(CollegeBasketballData's, live prices only: past ones are not kept). The next poll has one
version, so no range; later polls have two methods. A value that disappears in one version depends on one rating
being right. The outside rating is there because both of ours can miss the same way. It
is one more opinion, not a guarantee: on 2026-12-25 KenPom and Torvik had Indiana 2nd in
the Big Ten, this one had it 3rd, and ours had it 4th and 5th.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta

import duckdb
import numpy as np
import pandas as pd

from . import futures_why, kalshi, lineratings, matchup, pollahead, pollproj, ratings

N_SIMS = 20_000
CONFS = list(kalshi.CONF_SERIES)
# Tournament field where not every team gets in: conference -> {first season: field size}.
# ACC: top 15 of 18 since 2025. Big Ten: top 15 of 18 in 2025 only.
FIELD = {"ACC": {2025: 15}, "Big Ten": {2025: 15, 2026: 18}}
# Strength drift: SD in points of a team's rating change from now to the conference tournament,
# DRIFT * days left. Measured on 2022-26: 0.65 points 30 days out, 1.05 at 51, 1.5 at 74.
# Adding 1.5 or 3 more points of uncertainty did not improve the backtest.
DRIFT = 0.021
MIN_EDGE = 0.03             # paper bets need this much expected profit per $1 contract, after the fee
MAX_SPREAD = 0.20           # a wider bid-ask gap is not a usable market price
THIN = 5000             # contracts ever traded in a market, below which the page calls it thinly traded
OUTSIDE_DAYS = 3
REPLAY_VERSION = 7          # raise it when a model behind these chances changes: the replay is then rebuilt
POLL_COLS = {1: "p_1", 2: "p_top2", 3: "p_top3", 5: "p_top5", 10: "p_top10", 25: "p_top25"}
QUOTE_HOUR = 12             # replayed prices are taken at 12:00 UTC, about when the daily job runs


# --- Conference race and tournament ----------------------------------------------

@dataclass
class Strengths:
    teams: list[int]                    # the conference's team ids
    names: list[str]
    versions: dict[str, np.ndarray]     # 'blend', 'stats', 'lines', 'outside' -> points vs an average team
    hca: float                          # points


def strengths(con: duckdb.DuckDBPyConnection, season: int, conf: str, as_of: date,
              fits: tuple | None = None, outside: pd.Series | None = None) -> Strengths:
    f, lf = fits or fit_both(con, season, as_of)
    r = f.ratings[f.ratings["conference"] == conf].sort_values("team_id")
    stats = r["adj_em"].to_numpy() * f.avg_tempo / 100
    hca = 2 * f.hca * f.avg_tempo / 100
    v = {"blend": stats, "stats": stats}
    if lf is not None and r["team_id"].isin(lf.ratings.index).all():
        lines = lf.ratings.reindex(r["team_id"]).to_numpy()
        w = lineratings.WEIGHT
        v = {"blend": (1 - w) * stats + w * lines, "stats": stats, "lines": lines}
        hca = (1 - w) * hca + w * lf.hca
    if outside is not None and r["team_id"].isin(outside.index).all():
        v["outside"] = outside.reindex(r["team_id"]).to_numpy() * f.avg_tempo / 100
    return Strengths(r["team_id"].astype(int).tolist(), r["team"].tolist(), v, float(hca))


def fit_both(con, season: int, as_of: date, prior=None):
    return ratings.fit(con, season, as_of=as_of, prior=prior), lineratings.fit(con, season, as_of)


def outside_ratings(con: duckdb.DuckDBPyConnection, season: int, now: datetime) -> pd.Series | None:
    """CollegeBasketballData's net rating per 100 possessions by team_id, if fetched in the last
    OUTSIDE_DAYS days. It is only used for the range, never for our chance."""
    a = con.execute("""SELECT team_id, net_rating FROM api_ratings
                       WHERE season = ? AND fetched_at > ? AND net_rating IS NOT NULL""",
                    [season, now - timedelta(days=OUTSIDE_DAYS)]).df()
    return None if a.empty else a.set_index("team_id")["net_rating"]


def conf_games(con: duckdb.DuckDBPyConnection, season: int, conf: str) -> pd.DataFrame:
    """Played games between two teams of a conference that count in its race, from the
    first-listed side, with `tourney` marking its tournament (neutral-site, in March)."""
    g = con.execute("""
        SELECT game_id, start_date, team_id AS a, opponent_id AS b, pts - opp_pts AS margin,
               CASE WHEN neutral_site THEN 0 WHEN is_home THEN 1 ELSE -1 END AS site,
               neutral_site AND month(start_date) = 3 AS tourney
        FROM d1_team_games
        WHERE season = ? AND conference = ? AND opponent_conference = ? AND conference_game
          AND tournament IS NULL AND team_id < opponent_id
        ORDER BY start_date""", [season, conf, conf]).df()
    return g


def field_size(conf: str, season: int, n_teams: int) -> int:
    size = n_teams
    for first, k in sorted(FIELD.get(conf, {}).items()):
        if season >= first:
            size = k
    return min(size, n_teams)


def simulate_conf(x: np.ndarray, games: pd.DataFrame, field: int, hca: float, sd: float, drift: float,
                  n: int = N_SIMS, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """(regular-season payout, tournament win chance) per team.

    x: strength per team. games: a, b (positions in x), site (+1 a at home, -1 b, 0 neutral),
    margin (NaN = not played yet). Payout: co-champions split the title 1/N.
    Seeds follow conference win rate, ties at random (real tiebreakers are ignored).

    Bracket: seeds 1-4 start in the quarterfinals and 5-8 one round earlier; in a field
    over 16, seeds 15-18 play first. A missing opponent is a bye, which gives the real
    brackets of every power conference with 10 to 18 teams.
    """
    k, rng = len(x), np.random.default_rng(seed)
    s = x + rng.normal(0, 1, (n, k)) * drift
    wins, played = np.zeros((n, k)), np.zeros(k)
    for g in games.itertuples():
        if np.isnan(g.margin):
            won = s[:, g.a] - s[:, g.b] + hca * g.site + rng.normal(0, sd, n) > 0
        else:
            won = np.full(n, g.margin > 0)
        wins[:, g.a] += won
        wins[:, g.b] += ~won
        played[[g.a, g.b]] += 1
    rate = wins / np.maximum(played, 1)
    best = rate >= rate.max(axis=1, keepdims=True) - 1e-9
    title = (best / best.sum(axis=1, keepdims=True)).mean(axis=0)

    order = np.argsort(-(rate + rng.random((n, k)) * 1e-6), axis=1)
    rows = np.arange(n)
    seed_ = lambda i: order[:, i - 1] if i <= field else np.full(n, -1)

    def play(a, b):
        won = s[rows, a] - s[rows, b] + rng.normal(0, sd, n) > 0
        return np.where(b < 0, a, np.where(a < 0, b, np.where(won, a, b)))
    low = {16: play(seed_(16), seed_(17)), 15: play(seed_(15), seed_(18))}
    r2 = {9: play(seed_(9), low[16]), 10: play(seed_(10), low[15]),
          11: play(seed_(11), seed_(14)), 12: play(seed_(12), seed_(13))}
    qf = {i: play(seed_(i), r2[17 - i]) for i in (5, 6, 7, 8)}
    sf = {i: play(seed_(i), qf[9 - i]) for i in (1, 2, 3, 4)}
    champ = play(play(sf[1], sf[4]), play(sf[2], sf[3]))
    return title, np.bincount(champ, minlength=k) / n


def drift_sd(days_left: float) -> float:
    return DRIFT * max(days_left, 0)


def price_conf(con: duckdb.DuckDBPyConnection, season: int, conf: str, as_of: date, past: bool = False,
               fits: tuple | None = None, n: int = N_SIMS, drift: float | None = None,
               outside: pd.Series | None = None) -> pd.DataFrame:
    """Chances for one conference from data through `as_of`: team_id, team, and for the regular
    season (reg) and tournament (tourney) the blend's chance and the range across versions.

    past=True takes the games after `as_of` from the stored results (their scores are not
    used), because the schedule table only has the current season. Empty once the
    tournament has started: the bracket is then partly known, which this does not model.
    """
    st = strengths(con, season, conf, as_of, fits, outside)
    g = conf_games(con, season, conf)
    day = pd.to_datetime(g["start_date"]).dt.date
    if (g["tourney"] & (day <= as_of)).any():
        return pd.DataFrame()
    done = g[~g["tourney"] & (day <= as_of)]
    if past:
        todo = g[~g["tourney"] & (day > as_of)].assign(margin=np.nan)
    else:
        u = pollproj.upcoming_games(con, season, datetime.combine(as_of + timedelta(days=1), time()),
                                    datetime(season, 3, 31))
        u = u[u["is_home"] & u["team_id"].isin(st.teams) & u["opponent_id"].isin(st.teams)
              & ~u["game_id"].isin(done["game_id"])]
        starts = dict(con.execute("SELECT game_id, start_date FROM schedule WHERE season = ?", [season]).fetchall())
        march = u["game_id"].map(starts).map(lambda d: d.month == 3).astype(bool)
        u = u[~(u["neutral_site"].astype(bool) & march)]
        todo = pd.DataFrame({"a": u["team_id"], "b": u["opponent_id"], "margin": np.nan,
                             "site": np.where(u["neutral_site"].astype(bool), 0, 1)})
    ix = {t: i for i, t in enumerate(st.teams)}
    games = pd.concat([d[["a", "b", "site", "margin"]] for d in (done, todo) if len(d)], ignore_index=True)
    games["a"], games["b"] = games["a"].map(ix), games["b"].map(ix)
    d = drift_sd((date(season, 3, 10) - as_of).days) if drift is None else drift
    res = {v: simulate_conf(x, games, field_size(conf, season, len(ix)), st.hca,
                            matchup.MARGIN_SD if v in ("stats", "outside") else lineratings.BLEND_SD, d, n)
           for v, x in st.versions.items()}
    out = pd.DataFrame({"team_id": st.teams, "team": st.names, "conference": conf})
    for i, kind in enumerate(("reg", "tourney")):
        all_ = np.array([r[i] for r in res.values()])
        out[kind], out[f"{kind}_lo"], out[f"{kind}_hi"] = res["blend"][i], all_.min(axis=0), all_.max(axis=0)
    out["games_left"] = len(todo)
    return out


# --- AP poll ------------------------------------------------------------------------

def _poll_chances(sim: pd.DataFrame) -> pd.DataFrame:
    top = {n: sim[c].to_numpy() for n, c in POLL_COLS.items()}
    p = {("top", n): top[n] for n in (5, 10, 25)} | {("rank", 1): top[1]}
    p |= {("rank", n): np.clip(top[n] - top[n - 1], 0, 1) for n in (2, 3)}          # exactly n
    return pd.concat([pd.DataFrame({"team_id": sim.index, "kind": k, "n": n, "p": q}) for (k, n), q in p.items()],
                     ignore_index=True)


def price_polls(sim: pd.DataFrame, refits: list[pd.DataFrame] = ()) -> pd.DataFrame:
    """Chances per team, kind and n from a poll projection (pollproj.project()["sim"]), with the
    range that holds 90% of the refits. Without refits the range is the chance itself."""
    key = ["team_id", "kind", "n"]
    d = _poll_chances(sim).rename(columns={"p": "model_p"})
    if not len(refits):
        return d.assign(model_lo=d["model_p"], model_hi=d["model_p"])
    q = pd.concat([_poll_chances(r) for r in refits]).groupby(key)["p"].quantile([0.05, 0.95]).unstack()
    q = q.reindex(pd.MultiIndex.from_frame(d[key]))
    return d.assign(model_lo=np.minimum(d["model_p"], q[0.05].to_numpy()), model_hi=np.maximum(d["model_p"], q[0.95].to_numpy()))


def _priced_polls(proj: dict) -> pd.DataFrame:
    return price_polls(proj["sim"], pollproj.refits(proj["rows"], proj["cands"], proj["games"], proj["sd"]))


# --- Pricing contracts ------------------------------------------------------------------

def attach(contracts: pd.DataFrame, probs: pd.DataFrame, on: list[str]) -> pd.DataFrame:
    """Contracts with model_p, model_lo, model_hi. A team the model did not simulate is at 0
    (it is outside the poll and our top 60); a name we could not match stays unpriced."""
    d = contracts.merge(probs[["team_id", *on, "model_p", "model_lo", "model_hi"]], on=["team_id", *on], how="left")
    known = d["team_id"].notna()
    for c in ("model_p", "model_lo", "model_hi"):
        d.loc[known & d[c].isna(), c] = 0.0
        d.loc[~known, c] = np.nan
    return d


def value(p: float, bid: float | None, ask: float | None) -> dict | None:
    """The better side at the current price: side, price, expected profit per contract after the
    fee, and expected profit per $1 spent. None without a usable price."""
    best = None
    for side, chance, price in (("Yes", p, ask), ("No", 1 - p, None if bid is None else 1 - bid)):
        if price is None or pd.isna(price) or not 0 < price < 1:
            continue
        cost = price + kalshi.fee(price)
        v = {"side": side, "price": price, "edge": chance - cost, "roi": chance / cost - 1}
        if best is None or v["edge"] > best["edge"]:
            best = v
    return best


def for_sale(side: str, bid: float, ask: float, bid_size: float, ask_size: float) -> float | None:
    """Dollars it takes to buy everything offered at the best price. Buying No fills a Yes bid."""
    v = ask * ask_size if side == "Yes" else (1 - bid) * bid_size
    return None if pd.isna(v) else float(v)


def contract_row(r, team: str) -> dict:
    """One contract as both sites' pages show it. `value` marks one that passes the paper-bet rule."""
    v = value(r.model_p, r.yes_bid, r.yes_ask)
    size = v and for_sale(v["side"], r.yes_bid, r.yes_ask, r.yes_bid_size, r.yes_ask_size)
    return {"id": int(r.team_id), "team": team, "p": round(r.model_p, 4), "lo": round(r.model_lo, 4), "hi": round(r.model_hi, 4),
            "bid": r.yes_bid, "ask": r.yes_ask, "side": v and v["side"], "price": v and round(v["price"], 4),
            "edge": v and round(v["edge"], 4), "roi": v and round(v["roi"], 4),
            "size": None if size is None else round(size, 2), "volume": 0 if pd.isna(r.volume) else round(r.volume),
            "value": bool(v and v["edge"] >= MIN_EDGE and r.yes_ask - r.yes_bid <= MAX_SPREAD and holds(r, v["side"])),
            "traded": bool(r.volume > 0),
            "last_at": None if pd.isna(r.last_trade_at) else r.last_trade_at.isoformat(timespec="minutes") + "+00:00",
            "last_price": None if pd.isna(r.last_price) else r.last_price}


def traded(g: pd.DataFrame) -> dict:
    """How much a market has traded, for the page."""
    volume = float(g["volume"].sum())
    return {"volume": round(volume), "thin": volume < THIN}


def holds(row, side: str) -> bool:
    """The value is still positive with the model version least favorable to this side."""
    p = row.model_lo if side == "Yes" else row.model_hi
    price = row.yes_ask if side == "Yes" else 1 - row.yes_bid
    chance = p if side == "Yes" else 1 - p
    return bool(chance > price + kalshi.fee(price))


def reg_tourney_long(p: pd.DataFrame) -> pd.DataFrame:
    return pd.concat([pd.DataFrame({"team_id": p["team_id"], "conference": p["conference"], "kind": k,
                                    "model_p": p[k], "model_lo": p[f"{k}_lo"], "model_hi": p[f"{k}_hi"]})
                      for k in ("reg", "tourney")], ignore_index=True)


def update(con: duckdb.DuckDBPyConnection, season: int, margin_sd: float, as_of: date,
           now: datetime, get=None) -> dict:
    """Fetch current prices, price them, store both. Returns counts and unmatched names."""
    ids = kalshi.team_ids(con, season)
    frames, errors, proj, listed, later = [], [], None, None, 0
    try:
        proj = pollproj.project(con, season, margin_sd, now=now)
        if proj is not None and proj["next_poll"] > now - timedelta(hours=12):
            listed = kalshi.list_polls(get)
            c = kalshi.fetch_polls(season, proj["next_poll"].date(), ids, get, listed)
            if not c.empty:
                frames.append(attach(c, _priced_polls(proj), ["kind", "n"]))
    except Exception as e:                                   # one part failing leaves the others
        errors.append(f"AP poll: {type(e).__name__}: {e}")
    if listed is not None:
        try:
            later = _update_later(con, season, margin_sd, now, ids, listed, proj["rows"], get)
        except Exception as e:
            errors.append(f"later AP polls: {type(e).__name__}: {e}")
    try:
        c = kalshi.fetch_confs(season, ids, get)
        if not c.empty:
            fits = fit_both(con, season, as_of)
            other = outside_ratings(con, season, now)
            p = [price_conf(con, season, k, as_of, fits=fits, outside=other) for k in CONFS]
            p = pd.concat([x for x in p if not x.empty], ignore_index=True) if any(len(x) for x in p) else None
            if p is not None:
                priced = attach(c, reg_tourney_long(p), ["conference", "kind"])
                frames.append(priced[priced["conference"].isin(p["conference"])])
    except Exception as e:
        errors.append(f"conferences: {type(e).__name__}: {e}")
    d = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if not d.empty:
        d = d[d["status"].isin(("active", "open"))]
    stored = kalshi.save(con, kalshi.add_last_trades(con, d, get), now, "live") if len(d) else 0
    settled = 0
    try:
        settled = kalshi.settle(con, get)
    except Exception as e:                                   # the next run tries again
        errors.append(f"results: {type(e).__name__}: {e}")
    return {"stored": stored, "later": later, "errors": errors, "settled": settled,
            "unmatched": sorted(set(d.loc[d["team_id"].isna(), "team_name"])) if len(d) else []}


def _update_later(con: duckdb.DuckDBPyConnection, season: int, margin_sd: float, now: datetime, ids: dict[str, int],
                  listed: list[dict], rows: pd.DataFrame, get=None) -> int:
    """Price and store the AP polls 2 to 4 weeks out, as source 'ahead'. Returns contracts stored:
    those with a real chance or a bid, because most of the hundreds listed have neither."""
    stored = 0
    for p in pollahead.project(con, season, margin_sd, now, rows=rows).values():
        c = kalshi.fetch_polls(season, p["date"], ids, get, listed)
        if c.empty:
            continue
        d = attach(c, p["chances"], ["kind", "n"])
        d = d[d["status"].isin(("active", "open")) & ((d["model_p"] >= 0.005) | (d["yes_bid"].fillna(0) >= 0.01))]
        stored += kalshi.save(con, kalshi.add_last_trades(con, d, get), now, "ahead") if len(d) else 0
    return stored


# --- Backtests on past seasons (no market prices) -------------------------------------------

BACKTEST_DATES = ((-1, 12, 24), (0, 1, 15), (0, 2, 5), (0, 2, 25), (0, 3, 6))


def backtest_confs(con: duckdb.DuckDBPyConnection, seasons: list[int], n: int = 5000) -> pd.DataFrame:
    """Every power conference of past seasons priced on five dates, from data before each date.
    One row per team, date and kind: p, y (what a Yes contract would have paid)."""
    out = []
    for s in seasons:
        prior = ratings.preseason_prior(con, s)
        for dy, m, dd in BACKTEST_DATES:
            d = date(s + dy, m, dd)
            fits = fit_both(con, s, d, prior)
            for c in CONFS:
                g = conf_games(con, s, c)
                last, reg = g[g["tourney"]].iloc[-1], g[~g["tourney"]]
                champ = last.a if last.margin > 0 else last.b
                won = pd.concat([pd.Series((reg.margin > 0).to_numpy(), reg.a.to_numpy()),
                                 pd.Series((reg.margin < 0).to_numpy(), reg.b.to_numpy())]).groupby(level=0).mean()
                top = won[won >= won.max() - 1e-9].index
                p = price_conf(con, s, c, d, past=True, fits=fits, n=n)
                for kind, y in (("reg", p["team_id"].isin(top) / len(top)),
                                ("tourney", (p["team_id"] == champ).astype(float))):
                    out.append(pd.DataFrame({"season": s, "date": d, "conference": c, "kind": kind, "teams": len(p),
                                             "team_id": p["team_id"], "p": p[kind], "y": y}))
    return pd.concat(out, ignore_index=True)


def summarize_confs(b: pd.DataFrame) -> pd.DataFrame:
    """Per kind and month: log loss of the champion's chance, next to guessing evenly."""
    b = b.assign(month=pd.to_datetime(b["date"]).dt.strftime("%m"),
                 ll=-b["y"] * np.log(b["p"].clip(lower=5e-4)), se=(b["p"] - b["y"]) ** 2)
    race = b.groupby(["kind", "month", "date", "conference"]).agg(ll=("ll", "sum"), brier=("se", "sum"), teams=("teams", "first"))
    race["even_ll"], race["even_brier"] = np.log(race["teams"]), 1 - 1 / race["teams"]
    return race.groupby(["kind", "month"])[["ll", "even_ll", "brier", "even_brier"]].mean().join(
        race.groupby(["kind", "month"]).size().rename("races"))


def poll_backtest(con: duckdb.DuckDBPyConnection, seasons: list[int], sd: float, n: int = 1000) -> pd.DataFrame:
    """P(top N) for each season from a poll model fitted on the others: projected
    before the week's games ("pre") and once they are all played ("post")."""
    rows = pollproj.training_rows(con, seasons, sd)
    out = []
    for s in seasons:
        m = pollproj.fit_model(rows[rows["season"] != s])
        prior = ratings.preseason_prior(con, s)
        for (ta, wa, da), (tb, wb, db_) in pollproj.poll_pairs(con, s):
            a, b = pollproj.poll_table(con, s, ta, wa), pollproj.poll_table(con, s, tb, wb)
            try:
                c, g = pollproj.week_setup(con, s, a, (da - timedelta(days=1)).date(),
                                           pollproj._past_games(con, s, da, db_), prior)
            except ValueError:                              # before the first games
                continue
            lost = g["margin"].lt(0).groupby(g["team_id"]).any()
            for when in ("pre", "post"):
                sim = pollproj.simulate(m, c, g, sd, n=n, seed=wb, pin_known=when == "post")
                nxt = b["rank"].reindex(sim.index).fillna(0)
                for k, col in POLL_COLS.items():
                    out.append(pd.DataFrame({"season": s, "week": wb, "when": when, "n": k, "p": sim[col].to_numpy(),
                                             "rank": sim["ap_rank"].to_numpy(), "lost": lost.reindex(sim.index).fillna(False).to_numpy(bool),
                                             "y": nxt.between(1, k).to_numpy(float)}))
    return pd.concat(out, ignore_index=True)


def summarize_polls(b: pd.DataFrame) -> pd.DataFrame:
    """poll_backtest per N: log loss summed over a poll's candidates, before and after the week's
    games, and how often an unbeaten team last inside the cut stayed (after the games)."""
    p = b["p"].clip(0.002, 0.998)
    b = b.assign(ll=-(b["y"] * np.log(p) + (1 - b["y"]) * np.log(1 - p)))
    out = b.groupby(["n", "when", "season", "week"])["ll"].sum().groupby(["n", "when"]).mean().unstack()
    last = b[(b["when"] == "post") & (b["rank"] == b["n"]) & ~b["lost"]].groupby("n")
    return out.assign(last_in_teams=last.size(), last_in_said=last["p"].mean(), last_in_stayed=last["y"].mean())


# --- Replay: past Kalshi prices against the model as of then ------------------------------------

def replay(con: duckdb.DuckDBPyConnection, season: int, margin_sd: float, now: datetime,
           get=None, log=lambda s: None) -> int:
    """Price contracts that already paid out, at their old prices, with the model rebuilt from
    data before each price. Skips events that are stored, unless an older model priced them
    (REPLAY_VERSION). Returns contracts stored.

    AP polls: the morning of the release, from the previous poll and the week's games. Polls 2 to 4
    weeks out: the day after the poll they start from, stored as 'replay_ahead'.
    Conference tournaments: the morning of the first tournament game.
    """
    _drop_old_replay(con)
    have = {e for e, in con.execute("SELECT DISTINCT event_ticker FROM kalshi_markets JOIN kalshi_quotes USING (ticker)").fetchall()}
    stored = 0
    polls = con.execute("""SELECT DISTINCT poll_date FROM polls WHERE season = ? AND season_type IN (1, 2)
                           AND poll_date < ? ORDER BY 1""", [season, now]).fetchall()
    listed = kalshi.list_polls(get) if len(polls) > 1 else []
    rows = None
    ids = kalshi.team_ids(con, season)
    for (before,), (day,) in zip(polls, polls[1:]):
        ev = [e for e in kalshi.poll_events(listed, day.date()) if e["event_ticker"] not in have]
        if not ev or getattr(pollproj.next_poll(con, season, before), "date", lambda: None)() != day.date():
            continue                                        # a poll is missing between the two
        when = datetime.combine(day.date(), time(QUOTE_HOUR))
        try:
            proj = pollproj.project(con, season, margin_sd, now=when, released_before=day, rows=rows)
        except ValueError:                                  # no ratings yet
            continue
        rows = proj["rows"]
        c = kalshi._concat([kalshi.rows(e, kalshi._markets(e["event_ticker"], get), ids, season) for e in ev])
        if c.empty:
            continue
        stored += _replay_prices(con, attach(c, _priced_polls(proj), ["kind", "n"]), when, get)
        log(f"replayed AP poll of {day:%b %d}")
    stored += _replay_later(con, season, margin_sd, [d for d, in polls], listed, ids, rows, get, log)
    for conf in CONFS:
        event = next(e for e in kalshi.conf_events(season) if e["conference"] == conf and e["kind"] == "tourney")
        g = conf_games(con, season, conf)
        if event["event_ticker"] in have or not g["tourney"].any():
            continue
        first = pd.Timestamp(g.loc[g["tourney"], "start_date"].min())
        if first > now:
            continue
        when = datetime.combine(first.date(), time(QUOTE_HOUR))
        c = kalshi._markets(event["event_ticker"], get)
        old = not c
        c = kalshi.rows(event, c or kalshi._markets(event["event_ticker"], get, historical=True), ids, season)
        if c.empty:
            continue
        p = price_conf(con, season, conf, when.date() - timedelta(days=1), past=True)
        stored += _replay_prices(con, attach(c, reg_tourney_long(p), ["conference", "kind"]), when, get, old)
        log(f"replayed {conf} tournament {season}")
    return stored


def _replay_later(con: duckdb.DuckDBPyConnection, season: int, margin_sd: float, polls: list[datetime],
                  listed: list[dict], ids: dict[str, int], rows: pd.DataFrame | None, get, log) -> int:
    """Polls 2 to 4 weeks out that have since come out, at the prices of the day after the poll they
    start from. Skips what is stored, and polls that were priced live."""
    have = set(con.execute("""SELECT DISTINCT target_date, CASE WHEN source = 'ahead' THEN NULL ELSE quoted_at END
                              FROM kalshi_quotes JOIN kalshi_markets USING (ticker)
                              WHERE source IN ('ahead', 'replay_ahead')""").fetchall())
    out, stored = {d.date() for d in polls}, 0
    for day in polls:
        when = datetime.combine(day.date() + timedelta(days=1), time(QUOTE_HOUR))
        nxt = pollproj.next_poll(con, season, day)
        want = {} if nxt is None else {(nxt + timedelta(days=7 * (k - 1))).date() for k in range(pollahead.FIRST, pollahead.LAST + 1)}
        want = {d for d in want if d in out and not {(d, None), (d, when)} & have and kalshi.poll_events(listed, d)}
        if not want:
            continue
        if rows is None:
            past = [s for s, in con.execute("SELECT DISTINCT season FROM polls WHERE season < ? ORDER BY 1", [season]).fetchall()]
            rows = pollproj.training_rows(con, past, margin_sd)
        try:
            ahead = pollahead.project(con, season, margin_sd, when, rows=rows, released_before=day + timedelta(hours=1))
        except ValueError:                                  # no ratings yet
            continue
        for p in ahead.values():
            c = kalshi.fetch_polls(season, p["date"], ids, get, listed) if p["date"] in want else pd.DataFrame()
            if not c.empty:
                stored += _replay_prices(con, attach(c, p["chances"], ["kind", "n"]), when, get, source="replay_ahead")
        log(f"replayed later AP polls as of {when:%b %d}")
    return stored


def _drop_old_replay(con: duckdb.DuckDBPyConnection) -> None:
    """Delete replay rows made by an earlier version of the model. Live rows are never touched."""
    if con.execute("SELECT version FROM kalshi_replay").fetchall() == [(REPLAY_VERSION,)]:
        return
    con.execute("BEGIN")
    con.execute("DELETE FROM kalshi_quotes WHERE source IN ('replay', 'replay_ahead')")
    con.execute("DELETE FROM kalshi_replay")
    con.execute("INSERT INTO kalshi_replay VALUES (?)", [REPLAY_VERSION])
    con.execute("COMMIT")


def _replay_prices(con: duckdb.DuckDBPyConnection, d: pd.DataFrame, when: datetime, get, historical: bool = False,
                   source: str = "replay") -> int:
    """Old prices for the contracts the model gives at least 0.5%, or that ever traded."""
    d = d[d["model_p"].notna() & ((d["model_p"] >= 0.005) | (d["volume"] > 0))].copy()
    px = {}
    for _, g in d.groupby("event_ticker"):
        px |= kalshi.prices_at(g["ticker"].tolist(), when, get, historical)
    d["yes_bid"] = [px.get(t, (None, None))[0] for t in d["ticker"]]
    d["yes_ask"] = [px.get(t, (None, None))[1] for t in d["ticker"]]
    d["volume"] = np.nan                                    # only the final volume is known, not the volume then
    d = d[d["yes_bid"].notna() | d["yes_ask"].notna()] if source == "replay_ahead" else d
    return kalshi.save(con, d, when, source)


# --- Evals: the model against Kalshi's price ---------------------------------------------------

def _priced(con: duckdb.DuckDBPyConnection, source: str) -> pd.DataFrame:
    d = con.execute("""SELECT q.*, m.* EXCLUDE (ticker) FROM kalshi_quotes q JOIN kalshi_markets m USING (ticker)
                       WHERE q.source = ? ORDER BY q.quoted_at""", [source]).df()
    # A 0-cent bid under a 7-cent ask is a real price (the market says "almost never"), so only
    # the width of the gap matters. Dropping those would hide the market's confident calls.
    d["usable"] = d["yes_ask"] - d["yes_bid"] <= MAX_SPREAD
    d["mid"] = (d["yes_bid"] + d["yes_ask"]) / 2
    # Contracts that share a result: one AP poll, or one conference's race.
    d["group"] = np.where(d["target_date"].notna(), d["target_date"].astype(str), d["event_ticker"])
    d.loc[d["kind"] == "poy", "group"] = "poy " + d["season"].astype(str)       # the awards nearly always agree
    return d


def _grouped_se(x: pd.Series, group: pd.Series) -> float | None:
    """Standard error of a mean when results within a group move together."""
    dev = (x - x.mean()).groupby(group.to_numpy()).sum()
    k = len(dev)
    return float(np.sqrt((dev ** 2).sum() * k / (k - 1)) / len(x)) if k > 1 else None


def accuracy(d: pd.DataFrame) -> dict | None:
    """Model against Kalshi's midpoint on settled contracts, at the last price before the result.
    Only contracts with a bid-ask gap up to MAX_SPREAD where either side sees 2-98%."""
    s = d[d["settle_value"].notna() & d["usable"]].groupby("ticker").tail(1)
    s = s[s["model_p"].between(0.02, 0.98) | s["mid"].between(0.02, 0.98)]
    if s.empty:
        return None
    diff = (s["model_p"] - s["settle_value"]) ** 2 - (s["mid"] - s["settle_value"]) ** 2
    se = _grouped_se(diff, s["group"])
    r = lambda x: None if x is None else round(float(x), 4)
    return {"contracts": len(s), "events": int(s["group"].nunique()),
            "brier": r(((s["model_p"] - s["settle_value"]) ** 2).mean()),
            "market_brier": r(((s["mid"] - s["settle_value"]) ** 2).mean()),
            "gap": r(diff.mean()), "gap_se": r(se)}


def paper_bets(d: pd.DataFrame) -> pd.DataFrame:
    """One $1-payout contract, bought the first time its value passes MIN_EDGE and is positive in
    across its range. Buys at the ask (or 1 - bid for No) and pays the taker fee. At most one bet per
    contract. `moved`: how far the midpoint has since moved our way (settled bets: to the last price)."""
    out = []
    for t, g in d[d["usable"]].groupby("ticker"):
        for r in g.itertuples():
            v = value(r.model_p, r.yes_bid, r.yes_ask)
            if v is None or v["edge"] < MIN_EDGE or not holds(r, v["side"]):
                continue
            cost = v["price"] + kalshi.fee(v["price"])
            sign = 1 if v["side"] == "Yes" else -1
            pays = np.nan if pd.isna(r.settle_value) else (r.settle_value if sign == 1 else 1 - r.settle_value)
            out.append({"ticker": t, "quoted_at": r.quoted_at, "kind": r.kind, "n": r.n, "conference": r.conference,
                        "team_id": r.team_id, "team_name": r.team_name, "group": r.group, "side": v["side"],
                        "price": v["price"], "cost": cost, "edge": v["edge"], "model_p": r.model_p, "pays": pays,
                        "profit": pays - cost, "moved": sign * (g["mid"].iloc[-1] - r.mid) if len(g) > 1 else np.nan})
            break
    return pd.DataFrame(out)


def _bets(b: pd.DataFrame) -> dict | None:
    if b.empty:
        return None
    s = b[b["profit"].notna()]
    out = {"bets": len(b), "settled": len(s), "open": len(b) - len(s)}
    if len(s):
        se = _grouped_se(s["profit"], s["group"])
        out |= {"won": int((s["pays"] > 0.5).sum()), "spent": round(float(s["cost"].sum()), 2),
                "profit": round(float(s["profit"].sum()), 2), "roi": round(float(s["profit"].sum() / s["cost"].sum()), 4),
                "expected_profit": round(float(s["edge"].sum()), 2),
                "profit_se": None if se is None else round(se * len(s), 2)}
    m = b["moved"].dropna()
    if len(m):
        out |= {"moved": round(float(m.mean()), 4), "moved_n": len(m)}
    return out


def evaluate(con: duckdb.DuckDBPyConnection) -> dict:
    """Accuracy against Kalshi and paper bets, separately for live prices, polls 2 to 4 weeks
    out ('ahead'), player of the year ('awards', ncaab.poy), and the replays of the first two."""
    out = {}
    for source in ("live", "ahead", "awards", "replay", "replay_ahead"):
        d = _priced(con, source)
        if d.empty:
            continue
        b = paper_bets(d[d["skip"].isna()])                  # a value held back is not a bet
        kinds = {"AP poll": d["kind"].isin(("top", "rank")), "Regular season": d["kind"] == "reg",
                 "Conference tournament": d["kind"] == "tourney", "Player of the year": d["kind"] == "poy"}
        out[source] = {"from": str(d["quoted_at"].min().date()), "to": str(d["quoted_at"].max().date()),
                       "all": accuracy(d), "bets": _bets(b),
                       "by_kind": {k: {"accuracy": accuracy(d[m]),
                                       "bets": None if b.empty else _bets(b[b["ticker"].isin(d.loc[m, "ticker"])])}
                                   for k, m in kinds.items() if m.any()}}
    return out


# --- What the site and the command line show ------------------------------------------------------

def _label(kind: str, n, conf) -> str:
    return {"top": f"AP top {n}", "rank": "No. 1 in the AP poll" if n == 1 else f"Exactly No. {n} in the AP poll", "reg": f"{conf} regular season",
            "tourney": f"{conf} tournament"}[kind]


def page(con: duckdb.DuckDBPyConnection, season: int) -> dict | None:
    """The latest live prices next to our chances, by market, and the evals. None before the first fetch.

    `value` marks a contract that passes the paper-bet rule: at least MIN_EDGE expected profit
    after the fee, still positive across its range, bid-ask gap up to MAX_SPREAD.
    """
    last = con.execute("""SELECT max(quoted_at) FROM kalshi_quotes q JOIN kalshi_markets m USING (ticker)
                          WHERE source = 'live' AND season = ?""", [season]).fetchall()[0][0]
    ev = evaluate(con)
    if last is None and not ev:
        return None
    d = con.execute("""SELECT q.*, m.* EXCLUDE (ticker) FROM kalshi_quotes q JOIN kalshi_markets m USING (ticker)
                       WHERE source IN ('live', 'ahead') AND season = ? AND quoted_at = ? AND settle_value IS NULL
                         AND (model_p >= 0.005 OR yes_bid >= 0.01)""", [season, last]).df()
    names = dict(con.execute("SELECT team_id, any_value(team) FROM d1_team_games WHERE season = ? GROUP BY 1",
                             [season]).fetchall())
    order = {"top": 0, "rank": 1, "tourney": 2, "reg": 3}
    markets = []
    latest = con.execute("SELECT max(poll_date) FROM polls WHERE season = ? AND season_type IN (1, 2)", [season]).fetchall()[0][0]
    nxt = pollproj.next_poll(con, season, latest) if latest else None
    for (source, kind, event), g in d.groupby(["source", "kind", "event_ticker"]):
        n, conf = (None if pd.isna(g["n"].iloc[0]) else int(g["n"].iloc[0])), g["conference"].iloc[0]
        rows_ = [contract_row(r, names.get(int(r.team_id), r.team_name))
                 for r in g.sort_values(["model_p", "yes_bid"], ascending=False).itertuples()]
        markets.append({"key": event, "kind": kind, "label": _label(kind, n, conf), "n": n, "conf": conf,
                        "date": None if pd.isna(g["target_date"].iloc[0]) else str(pd.Timestamp(g["target_date"].iloc[0]).date()),
                        **traded(g), "teams": rows_})
        if source == "ahead":                                # polls from the latest one; shown as unproven
            days = (pd.Timestamp(g["target_date"].iloc[0]).date() - nxt.date()).days if nxt else 7
            markets[-1]["ahead"] = max(days // 7 + 1, 2)
    try:
        _add_reasons(con, season, last, markets, names)
    except Exception as e:                                   # the prices still show without them
        print(f"warning: no reasons for the futures values ({type(e).__name__}: {e})")
    markets.sort(key=lambda m: (m.get("ahead", 0), order[m["kind"]], m["n"] or 0, CONFS.index(m["conf"]) if m["conf"] in CONFS else 0))
    return {"season": season, "quoted_at": None if last is None else last.isoformat(timespec="minutes") + "+00:00",
            "min_edge": MIN_EDGE, "max_spread": MAX_SPREAD, "markets": markets, "evals": ev}


def _add_reasons(con: duckdb.DuckDBPyConnection, season: int, when: datetime, markets: list[dict],
                 names: dict[int, str]) -> None:
    """Add `why` to every listed value."""
    weeks, fits, confs = {}, None, {}
    for m in markets:
        for t in (t for t in m["teams"] if t["value"]):
            if m["kind"] in ("top", "rank"):
                day = date.fromisoformat(m["date"]) - timedelta(days=7 * (m.get("ahead", 1) - 1))      # the next poll
                if day not in weeks:
                    weeks[day] = futures_why.this_week(con, season, day, when, names)
                w = weeks[day]
                if w is not None and m.get("ahead"):
                    t["why"] = futures_why.later_reason(w, t["id"], m["ahead"], t["side"], t["lo"], t["hi"])
                elif w is not None:
                    t["why"] = futures_why.poll_reason(w, t["id"], m["kind"], m["n"], t["side"])
                continue
            if m["conf"] not in confs:
                fits = fits or fit_both(con, season, matchup.latest_as_of(con, season))
                st = strengths(con, season, m["conf"], matchup.latest_as_of(con, season), fits)
                g = con.execute("""SELECT home_team_id, away_team_id FROM schedule
                                   WHERE season = ? AND start_date > ? AND start_date < ? AND NOT coalesce(neutral_site, false)
                                     AND coalesce(status, '') NOT IN ('STATUS_CANCELED', 'STATUS_POSTPONED', 'canceled', 'postponed')""",
                                [season, when, datetime(season, 3, 31)]).df()
                confs[m["conf"]] = st, g
            st, g = confs[m["conf"]]
            t["why"] = futures_why.conf_reason(st, g, t["id"], m["kind"], t["side"], t["lo"], t["hi"], t["price"])


def _verdict(a: dict) -> str:
    if a["gap_se"] is None or abs(a["gap"]) < 2 * a["gap_se"]:
        return "no clear difference"
    return "ours was closer" if a["gap"] < 0 else "Kalshi was closer"


def text(p: dict | None, top: int = 15) -> str:
    """Plain-text summary for the command line and the job log."""
    if p is None:
        return "no Kalshi prices stored yet"
    L = []
    for source, name in (("live", "Live record"), ("ahead", "AP polls 2 to 4 weeks out"), ("awards", "Player of the year"), ("replay", "Replay of past prices"),
                         ("replay_ahead", "Replay of polls 2 to 4 weeks out")):
        e = p["evals"].get(source)
        if not e:
            continue
        a, b = e["all"], e["bets"]
        if not a and not b:
            continue
        L.append(f"{name}, {e['from']} to {e['to']}:")
        if a:
            L.append(f"  accuracy on {a['contracts']} settled contracts ({a['events']} separate events): Brier "
                     f"{a['brier']:.4f} vs Kalshi's {a['market_brier']:.4f} ({_verdict(a)})")
        if b:
            L.append(f"  paper bets: {b['bets']} ({b['open']} open)" + (
                f"; settled {b['settled']}: profit ${b['profit']:+.2f} on ${b['spent']:.2f}, "
                f"model expected ${b['expected_profit']:+.2f}" if b["settled"] else ""))
    for later, title in ((False, "Value at the current price"), (True, "Later AP polls, UNPROVEN: value at the current price")):
        rows_ = sorted(((t, m) for m in p["markets"] for t in m["teams"] if t["value"] and bool(m.get("ahead")) == later),
                       key=lambda x: -x[0]["edge"])
        if later and not any(m.get("ahead") for m in p["markets"]):
            continue
        L += ["", f"{title} (at least {MIN_EDGE:.0%} after the fee, and positive across our range): {len(rows_)}"]
        L += [_line(t, m) for t, m in rows_[:top]]
    return "\n".join(L)


def _line(t: dict, m: dict) -> str:
    name = m["label"] + (f", {date.fromisoformat(m['date']):%b %d}" if m.get("ahead") else "")
    return (f"  {name:34} {t['team'][:20]:20} {t['side']:3} at {t['price'] * 100:3.0f}c  ours "
            f"{(t['p'] if t['side'] == 'Yes' else 1 - t['p']):4.0%}  value {t['edge'] * 100:+5.1f}c")
