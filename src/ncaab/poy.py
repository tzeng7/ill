"""Men's player of the year: our chance for each player, next to Kalshi's prices. UNPROVEN.

The award goes to the player with the best season on a good team, as voters see it. Three numbers
stand in for that, all known on the day of the price:

- average Game Score, scaled down for a player who missed over a tenth of his team's games
- his team's strength: points better than the average top-100 team, from this season's margins
- whether he was on the AP preseason All-America team (PRESEASON, typed in once a year)

A softmax turns them into chances that add to 1 over every player. The weights move with the
calendar, because voters care less about November by March. They are fitted to poy_history.csv:
14 seasons (2013-26), six dates each, with the winner and the AP All-America teams. It holds only
players who were in the pool on that date: adding later All-Americans would teach it the future.

The chance is the average of two versions, with and without the preseason votes, and the range runs
between them. The preseason votes helped in only 7 of 14 held-out seasons, so they are not trusted
alone. `backtest` holds out whole seasons.

What it does not know: injuries (a player who missed his team's last game is held back), how a
player is talked about, freshmen's reputations, and other people's odds. In the only past market
with prices (Naismith 2026) Kalshi was well ahead of this model until February: on December 25,
2025 Cameron Boozer, who won, was 46-60 cents there and 20% here.

The Wooden and Naismith awards went to the same player in all 14 seasons and the AP award in 13, so
all three get the same chance. Votes come before the NCAA tournament: nothing after Selection
Sunday's week (LAST_DAY) counts.
"""

from __future__ import annotations

import re
import unicodedata
from datetime import date, datetime, timedelta
from functools import lru_cache
from importlib.resources import files

import duckdb
import numpy as np
import pandas as pd

from . import futures, kalshi, matchup, players, women_futures

AWARDS = {"WOODEN": "Wooden Award", "NAISPOY": "Naismith Player of the Year", "APPOY": "AP Player of the Year"}
SERIES = "KXNCAAMBAWARD"
SOURCE = "awards"          # kalshi_quotes.source: scored apart from the team markets
# AP preseason All-America teams. A season missing here is priced without the preseason votes.
PRESEASON = {2027: ("Jeremy Fears Jr.", "Thomas Haugh", "Tyler Tanner", "David Mirkovic", "Motiejus Krivas")}
LAST_DAY = (3, 14)
POOL = 60                  # best Game Scores considered, plus the preseason team
MIN_TEAM_GAMES = 3
UNLISTED = 0.05            # chance from which the page names a player with no Kalshi contract
TIER_WEIGHT = 0.05         # weight of each All-America choice next to the winner's
L2 = 0.3
MARGIN_CAP, SRS_RIDGE = 30, 3.0
CALENDAR = ((-1, 12, 1, .2), (-1, 12, 24, .37), (0, 1, 15, .55), (0, 2, 5, .7), (0, 2, 25, .85), (0, 3, 14, 1.0))   # share of the season
FEATURES = ("gs", "team", "pre")


def norm(name: str) -> str:
    """A player's name without accents, punctuation, spacing of initials, or Jr./III."""
    s = unicodedata.normalize("NFKD", name.replace("ø", "o").replace("đ", "d").replace("ł", "l")).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[^a-z ]", "", s.replace("-", " "))
    p = re.sub(r"\b(jr|sr|ii|iii|iv)\b", "", s).split()
    while len(p) > 2 and len(p[0]) <= 2 and len(p[1]) == 1:          # "R. J. Davis" and "RJ Davis"
        p = [p[0] + p[1], *p[2:]]
    return " ".join(p)


# --- The three numbers -------------------------------------------------------------------

def team_ratings(g: pd.DataFrame) -> pd.Series:
    """Points better than the average top-100 team. g: one row per game, team_id, opponent_id, margin."""
    ids = pd.unique(pd.concat([g["team_id"], g["opponent_id"]]))
    at = {t: i for i, t in enumerate(ids)}
    a, b, y = g["team_id"].map(at).to_numpy(), g["opponent_id"].map(at).to_numpy(), g["margin"].clip(-MARGIN_CAP, MARGIN_CAP).to_numpy()
    A, r = SRS_RIDGE * np.eye(len(ids)), np.zeros(len(ids))
    for i, j, v in ((a, a, 1), (b, b, 1), (a, b, -1), (b, a, -1)):
        np.add.at(A, (i, j), v)
    np.add.at(r, a, y)
    np.add.at(r, b, -y)
    x = pd.Series(np.linalg.solve(A, r), ids)
    return x - x.nlargest(100).mean()


def candidates(con: duckdb.DuckDBPyConnection, season: int, as_of: date) -> pd.DataFrame:
    """Every player so far: athlete_id, team_id, name, team, game_score, team_rating, preseason, in_pool."""
    as_of = min(as_of, date(season, *LAST_DAY))
    d = con.execute("""SELECT game_id, team_id, opponent_id, athlete_id, name, team, points,
                              coalesce(json_extract(payload, '$.gameScore')::DOUBLE, 0) AS gs
                       FROM player_games WHERE season = ? AND minutes > 0 AND start_date < ? ORDER BY start_date""",
                    [season, datetime.combine(as_of, datetime.min.time()) + timedelta(days=1, hours=8)]).df()   # UTC: late games
    if d.empty:
        return pd.DataFrame()
    t = d.groupby(["game_id", "team_id", "opponent_id"], as_index=False)["points"].sum()
    g = t.merge(t, left_on=["game_id", "team_id"], right_on=["game_id", "opponent_id"], suffixes=("", "_opp"))
    g = g[g["team_id"] < g["opponent_id"]].assign(margin=lambda x: x["points"] - x["points_opp"])
    games = t.groupby("team_id").size()
    p = d.groupby(["athlete_id", "team_id"], as_index=False).agg(name=("name", "last"), team=("team", "last"),
                                                                 gp=("gs", "size"), gs=("gs", "mean"))
    p["team_games"] = p["team_id"].map(games)
    p = p[p["team_games"] >= MIN_TEAM_GAMES].copy()
    p["game_score"] = p["gs"] * np.minimum(1, p["gp"] / p["team_games"] + .1)
    p["team_rating"] = p["team_id"].map(team_ratings(g))
    p = p.dropna(subset=["team_rating", "name"]).sort_values("game_score", ascending=False).reset_index(drop=True)
    p["key"] = p["name"].map(norm)
    first = ~p["key"].duplicated()                                    # two players of one name: the better one
    p["preseason"] = (p["key"].isin([norm(x) for x in PRESEASON.get(season, ())]) & first).astype(int)
    p["in_pool"] = (p.index < POOL) | (p["preseason"] == 1)
    return p


# --- The model -----------------------------------------------------------------------------

def _when(season: int, as_of: date) -> float:
    x = [date(season + y, m, d).toordinal() for y, m, d, _ in CALENDAR]
    return float(np.interp(as_of.toordinal(), x, [c[3] for c in CALENDAR])) - .6


def _x(d: pd.DataFrame, when, cols: tuple[str, ...]) -> np.ndarray:
    f = {"gs": (d["game_score"] - 15) / 3, "team": d["team_rating"].clip(-20, 25) / 8, "pre": d["preseason"].astype(float)}
    x = np.column_stack([f[c] for c in cols])
    return np.hstack([x, x * np.broadcast_to(when, len(d))[:, None]])


@lru_cache
def history() -> pd.DataFrame:
    """Past candidates by date. tier: 4 the Wooden winner, 3-1 AP All-America first to third team, 0 the rest."""
    d = pd.read_csv(str(files("ncaab").joinpath("poy_history.csv")), parse_dates=["as_of"])
    d["when"] = [_when(s, t.date()) for s, t in zip(d["season"], d["as_of"])]
    return d


def fit(h: pd.DataFrame, cols: tuple[str, ...] = FEATURES) -> np.ndarray:
    """Weights that make each winner most likely among everyone, and each All-American most likely
    against everyone ranked below him (at TIER_WEIGHT). Convex, solved by Newton steps."""
    X, tier, picks = _x(h, h["when"].to_numpy(), cols), h["tier"].to_numpy(), []
    for ix in h.groupby(["season", "as_of"]).indices.values():
        for i in ix[tier[ix] > 0]:
            picks.append((1.0 if tier[i] == 4 else TIER_WEIGHT, np.append(i, ix[tier[ix] < tier[i]])))
    W, k = np.array([w for w, _ in picks]), max(len(c) for _, c in picks)
    at = np.array([np.pad(c, (0, k - len(c))) for _, c in picks])
    real = np.array([np.arange(k) < len(c) for _, c in picks])
    Z = (X[at] - X[at[:, :1]]) * real[:, :, None]                     # each rival against the one chosen

    def loss(b):
        u = np.where(real, Z @ b, -np.inf)
        top = u.max(1, keepdims=True)
        e = np.exp(u - top)
        s = e.sum(1, keepdims=True)
        return W @ (top + np.log(s))[:, 0] + L2 * b @ b, e / s
    b = np.zeros(X.shape[1])
    v, p = loss(b)
    for _ in range(100):
        m = np.einsum("ij,ijk->ik", p, Z)
        g = W @ m + 2 * L2 * b
        if np.abs(g).max() < 1e-7:
            return b
        H = np.einsum("i,ij,ijk,ijl->kl", W, p, Z, Z, optimize=True) - (m * W[:, None]).T @ m + 2 * L2 * np.eye(len(b))
        step, size = np.linalg.solve(H, g), 1.0
        while (new := loss(b - size * step))[0] > v - 1e-4 * size * (g @ step) and size > 1e-9:
            size /= 2
        b, (v, p) = b - size * step, new
    if np.abs(g).max() > 1e-3:
        raise RuntimeError("the player of the year fit did not converge")
    return b


def _softmax(u: np.ndarray) -> np.ndarray:
    e = np.exp(u - u.max())
    return e / e.sum()


def _versions(d: pd.DataFrame, when: float, weights: dict[tuple, np.ndarray]) -> pd.DataFrame:
    """model_p, model_lo, model_hi for one date's candidates."""
    p = np.array([_softmax(_x(d, when, c) @ b) for c, b in weights.items()])
    return d.assign(model_p=p.mean(0), model_lo=p.min(0), model_hi=p.max(0))


@lru_cache
def _weights(skip: int | None = None) -> dict[tuple, np.ndarray]:
    h = history()
    return {c: fit(h[h["season"] != skip], c) for c in (FEATURES, FEATURES[:2])}


def chances(con: duckdb.DuckDBPyConnection, season: int, as_of: date) -> pd.DataFrame:
    """Every player with model_p, model_lo, model_hi (0 outside the pool), best first. Empty before the season."""
    d = candidates(con, season, as_of)
    if d.empty:
        return d
    w = _weights(season)
    if season not in PRESEASON:
        w = {FEATURES[:2]: w[FEATURES[:2]]}
    p = _versions(d[d["in_pool"]], _when(season, min(as_of, date(season, *LAST_DAY))), w)
    return pd.concat([p, d[~d["in_pool"]].assign(model_p=0.0, model_lo=0.0, model_hi=0.0)]).sort_values(
        ["model_p", "game_score"], ascending=False).reset_index(drop=True)


def backtest() -> pd.DataFrame:
    """Every past season predicted without it: season, as_of, name, model_p, model_lo, model_hi, tier."""
    return pd.concat([_versions(g, g["when"].iloc[0], _weights(s)) for (s, _), g in history().groupby(["season", "as_of"])])


def summarize(b: pd.DataFrame) -> pd.DataFrame:
    """By date: log loss of the winner's chance, his usual rank, and how often our favorite won next to what we said."""
    out = {}
    for (s, t), g in b.groupby(["season", "as_of"]):
        w = g[g["tier"] == 4]
        if len(w):
            p, top = float(w["model_p"].iloc[0]), g["model_p"].max()
            out[s, f"{t:%b %d}"] = {"seasons": 1, "log_loss": -np.log(max(p, 1e-6)), "winner_rank": int((g["model_p"] > p).sum()) + 1,
                                    "favorite_said": top, "favorite_won": float(p == top)}
    d = pd.DataFrame(out).T.rename_axis(["season", "date"])
    order = [f"{date(2001 + y, m, x):%b %d}" for y, m, x, _ in CALENDAR]
    return d.groupby("date").agg(seasons=("seasons", "sum"), log_loss=("log_loss", "mean"), winner_rank=("winner_rank", "median"),
                                 favorite_said=("favorite_said", "mean"), favorite_won=("favorite_won", "mean")).reindex(order)


# --- Kalshi --------------------------------------------------------------------------------------

def update(con: duckdb.DuckDBPyConnection, season: int, as_of: date, now: datetime, get=None) -> dict:
    """Fetch the award markets, price them, store both. Returns the count stored and names not found."""
    c = chances(con, season, as_of)
    if c.empty:
        return {"stored": 0, "unmatched": []}
    frames = [kalshi.rows({"kind": "poy", "event_ticker": e}, kalshi._markets(e, get), {}, season)
              for e in (f"{SERIES}-{season % 100:02d}{a}" for a in AWARDS)]
    frames = [f for f in frames if not f.empty]
    if not frames:
        return {"stored": 0, "unmatched": []}
    d = pd.concat(frames, ignore_index=True).drop(columns="team_id")
    d = d[d["status"].isin(("active", "open"))]
    d["key"] = d["team_name"].map(norm)
    d = d.merge(c.drop_duplicates("key")[["key", "athlete_id", "team_id", "model_p", "model_lo", "model_hi"]], on="key", how="left")
    lost = sorted(set(d.loc[d["model_p"].isna(), "team_name"]))       # not in any box score: no price from us
    d = d[(d["model_p"] >= 0.005) | (d["model_p"].notna() & (d["yes_bid"].fillna(0) >= 0.01))]
    if d.empty:
        return {"stored": 0, "unmatched": lost}
    flags = players.availability(con, season, as_of)
    away = set(flags.loc[flags["status"].isin(("out", "missed last")), "athlete_id"])
    d["skip"] = [_skip(r, r.athlete_id in away) for r in d.itertuples()]
    return {"stored": kalshi.save(con, kalshi.add_last_trades(con, d, get), now, SOURCE), "unmatched": lost}


def _skip(r, away: bool) -> str | None:
    """Why a value should not be listed: 'player' (Yes on someone who missed the last game) or 'size'."""
    v = futures.value(r.model_p, r.yes_bid, r.yes_ask)
    if v is None:
        return None
    if away and v["side"] == "Yes":
        return "player"
    return "size" if (futures.for_sale(v["side"], r.yes_bid, r.yes_ask, r.yes_bid_size, r.yes_ask_size) or 0) < women_futures.MIN_SIZE else None


def page(con: duckdb.DuckDBPyConnection, season: int) -> dict | None:
    """The latest award prices next to our chances. None before the first fetch."""
    d = con.execute("""SELECT q.*, m.* EXCLUDE (ticker) FROM kalshi_quotes q JOIN kalshi_markets m USING (ticker)
                       WHERE source = ? AND season = ? AND settle_value IS NULL
                       QUALIFY quoted_at = max(quoted_at) OVER ()""", [SOURCE, season]).df()
    if d.empty:
        return None
    teams = dict(con.execute("SELECT team_id, any_value(team) FROM d1_team_games WHERE season = ? GROUP BY 1", [season]).fetchall())
    markets = []
    for code, label in AWARDS.items():
        g = d[d["event_ticker"] == f"{SERIES}-{season % 100:02d}{code}"]
        if g.empty:
            continue
        rows = []
        for r in g.sort_values(["model_p", "yes_bid"], ascending=False).itertuples():
            c = futures.contract_row(r, teams.get(int(r.team_id), ""))
            skip = None if pd.isna(r.skip) else r.skip
            rows.append({**c, "player": r.team_name, "value": c["value"] and skip is None, "skip": skip if c["value"] else None})
        markets.append({"key": code, "label": label, **futures.traded(g), "teams": rows})
    # Players we give a real chance whom Kalshi does not list: without them our chances seem not to add up.
    c, listed = chances(con, season, matchup.latest_as_of(con, season)), {norm(x) for x in d["team_name"]}
    return {"quoted_at": d["quoted_at"].iloc[0].isoformat(timespec="minutes") + "+00:00", "markets": markets,
            "unlisted": [{"player": r.name, "team": r.team, "p": round(r.model_p, 4)}
                         for r in c[c["model_p"] >= UNLISTED].itertuples(index=False) if r.key not in listed]}


def text(p: dict | None, top: int = 8) -> str:
    if p is None:
        return "Player of the year: no prices stored yet"
    L = ["Player of the year, UNPROVEN (Kalshi was closer than this model last winter):"]
    for m in p["markets"]:
        L.append(f"  {m['label']}, {m['volume']:,} contracts traded among these players")
        for t in m["teams"][:top]:
            price = lambda x: " --" if pd.isna(x) else f"{x * 100:3.0f}"
            L.append(f"    {t['player'][:22]:22} {t['team'][:16]:16} ours {t['p']:4.0%} ({t['lo']:.0%}-{t['hi']:.0%})  Yes {price(t['bid'])}/{price(t['ask'])}c"
                     + (f"  VALUE {t['side']} at {t['price'] * 100:.0f}c {t['edge'] * 100:+.1f}c, ${t['size']:.0f} for sale" if t["value"] else
                        "" if not t["skip"] else "  held back: " + ("missed the last game" if t["skip"] == "player" else "almost nothing for sale")))
    if p["unlisted"]:
        L.append("  No Kalshi contract: " + ", ".join(f"{x['player']} ({x['team']}) {x['p']:.0%}" for x in p["unlisted"]))
    return "\n".join(L)
