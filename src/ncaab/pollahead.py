"""AP polls 2 to 4 weeks out: chances for polls after the next one.

Two methods. Two polls out our chance is the first; three and four out it is their average:

- Path: simulate the season week by week. Each week plays the scheduled games, moves every team's
  votes with the weekly poll model (ncaab.pollproj), and hands the new poll to the next week.
  Two things are added that one week does not need. Our ratings change as games are played, so each
  simulated season walks them by steps of the size seen in past seasons. And voters who rate a team
  higher than the model does tend to keep doing so, so part of each week's miss carries over.
- Direct: a logistic model of "in the top N, h polls later" on a team's votes, rank and rating. It
  starts from the simulated next poll, so results since the last poll count.

The direct model misses the schedule, and the path adds up small errors every week, so further out
each checks the other. Their two answers are the range shown next to our chance.

Conference tournaments: pairings are not known in advance, so each one that has not begun is played
as a seeded bracket from simulated conference records, in the week it ended last season.

Not covered: the final poll in April. Voters then follow the NCAA tournament, which this model does
not know. Training leaves that poll out too.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta

import duckdb
import numpy as np
import pandas as pd

from . import pollproj, ratings
from .pollproj import last_poll

FIRST, LAST = 2, 4                     # polls after the latest one that are priced here
TOPS = (1, 2, 3, 5, 10, 25)
N_SIMS = 4000
DIRECT_SIMS = 400                      # simulated next polls the direct model is averaged over
# The path's share of our chance, by polls ahead. Two polls out the path alone was better than the
# average in 4 of 5 held-out seasons; at three and four the two were about even.
WEIGHT = {2: 1.0, 3: 0.5, 4: 0.5}
LAGS = (1, 2, 3, 4)                    # weeks over which a miss is checked for carrying over
SEASON_WEEKS = 21                      # November 1 to the last poll before the NCAA tournament
MIN_VOTES = 0.5 / (25 * 61)            # under half a point is no votes
FINAL_MONTH = 4

_GRID = np.linspace(-6, 6, 4001)
_CDF = pollproj._phi(_GRID)


def _phi(x):
    return np.interp(x, _GRID, _CDF)


def _week_no(d, season: int) -> int:
    return int(np.clip((pd.Timestamp(d) - pd.Timestamp(season - 1, 11, 1)).days // 7, 0, SEASON_WEEKS - 1))


# --- Learned from past seasons ----------------------------------------------------------

@dataclass
class Learned:
    model: pollproj.Model
    walk: np.ndarray                   # SD of one week's change in adj_em, by week of the season
    carry: float                       # share of a team's weekly miss that stays with it
    direct: dict[int, dict[int, tuple]]     # polls later -> N -> (mean, sd, coefficients)


def learn(con: duckdb.DuckDBPyConnection, rows: pd.DataFrame) -> Learned:
    """rows: pollproj.training_rows. The final poll of a season is left out."""
    rows = rows[pd.to_datetime(rows["poll_date"]).dt.month != FINAL_MONTH]
    m = pollproj.fit_model(rows)
    return Learned(m, _walk(rows), _carry(rows, m),
                   {h: _fit_direct(con, rows, h) for h in range(FIRST - 1, LAST)})


def _weekly(rows: pd.DataFrame, lag: int, col: str) -> pd.DataFrame:
    """rows with `later`: the same team's `col` `lag` polls on, where those polls are weekly."""
    k = ["season", "team_id", "poll_date"]
    b = rows[k + [col]].rename(columns={col: "later"})
    b["poll_date"] = b["poll_date"].dt.normalize() - pd.Timedelta(days=7 * lag)
    return rows.assign(poll_date=rows["poll_date"].dt.normalize()).merge(b, on=k)


def _walk(rows: pd.DataFrame) -> np.ndarray:
    d = _weekly(rows, 1, "rating")
    wk = [_week_no(x - timedelta(days=7), s) for x, s in zip(d["poll_date"], d["season"])]
    var = ((d["later"] - d["rating"]) ** 2 * 100).groupby(np.array(wk)).mean()      # rating is adj_em / 10
    return np.sqrt(var.reindex(range(SEASON_WEEKS)).interpolate().bfill().ffill().to_numpy())


def _carry(rows: pd.DataFrame, m: pollproj.Model) -> float:
    mu, _ = pollproj.predict_share(m, rows[pollproj.FEATURES].to_numpy(float), rows["ap_rank"].to_numpy())
    r = rows.assign(miss=rows["target"] - mu)
    c = []
    for lag in LAGS:
        d = _weekly(r, lag, "miss")
        d = d[d["ap_rank"] > 0]
        c.append(d["miss"].corr(d["later"]))
    return float(np.clip(np.nanmean(c), 0, 0.9))


def _place(share: np.ndarray, rank: np.ndarray, rating: np.ndarray) -> np.ndarray:
    """Position in one or more polls (last axis = teams): AP rank, then votes, then our rating."""
    key = np.where(rank >= 1, 1000.0 - rank, share) + 1e-6 * rating
    o = np.argsort(-key, axis=-1)
    out = np.empty(o.shape)
    np.put_along_axis(out, o, np.broadcast_to(np.arange(1.0, o.shape[-1] + 1), o.shape), -1)
    return out


def _direct_x(share, rank, rating) -> np.ndarray:
    place = np.minimum(_place(share, rank, rating), 100)
    return np.stack([share, np.sqrt(share), np.log(place), place / 25, rating, rank >= 1, share > 0], -1).astype(float)


def _logistic(X: np.ndarray, y: np.ndarray, ridge: float = 1.0) -> np.ndarray:
    """Newton's method with a halved step whenever a full one would not improve the fit."""
    w, pen = np.zeros(X.shape[1]), ridge * np.eye(X.shape[1])
    pen[0, 0] = 1e-6
    loss = lambda w: np.logaddexp(0, -(2 * y - 1) * (X @ w)).sum() + 0.5 * w @ pen @ w
    for _ in range(100):
        p = 1 / (1 + np.exp(-np.clip(X @ w, -500, 500)))
        g = X.T @ (y - p) - pen @ w
        if np.abs(g).max() < 1e-5:
            break
        step, t = np.linalg.solve((X.T * (p * (1 - p))) @ X + pen, g), 1.0
        while loss(w + t * step) > loss(w) and t > 1e-8:
            t /= 2
        w = w + t * step
    return w


def _later_ranks(con: duckdb.DuckDBPyConnection, rows: pd.DataFrame, k: int) -> pd.DataFrame:
    """rows with `later`: the team's rank k polls after the one its row starts from (0 = unranked).
    A row's poll_date is the poll after its own. Rows without a weekly poll that far on are dropped."""
    out = []
    for s, d in rows.groupby("season"):
        polls = con.execute("""SELECT DISTINCT season_type, week, poll_date FROM polls
                               WHERE season = ? AND season_type IN (1, 2) AND month(poll_date) <> ?
                               ORDER BY poll_date""", [int(s), FINAL_MONTH]).fetchall()
        by_day = {p[2].date(): p for p in polls}
        before = {b[2].date(): a[2].date() for a, b in zip(polls, polls[1:])}
        for nxt, g in d.groupby("poll_date"):
            start = before.get(pd.Timestamp(nxt).date())
            to = by_day.get(start + timedelta(days=7 * k)) if start else None
            if to:
                rank = pollproj.poll_table(con, int(s), to[0], to[1])["rank"]
                out.append(g.assign(later=rank.reindex(g["team_id"]).fillna(0).to_numpy()))
    return pd.concat(out, ignore_index=True)


def _fit_direct(con: duckdb.DuckDBPyConnection, rows: pd.DataFrame, k: int) -> dict[int, tuple]:
    """Chance to be in the top N k polls later."""
    d = _later_ranks(con, rows, k)
    X = np.concatenate([_direct_x(g["share"].to_numpy(), g["ap_rank"].to_numpy(), g["rating"].to_numpy())
                        for _, g in d.groupby(["season", "poll_date"], sort=False)])
    later = np.concatenate([g["later"].to_numpy() for _, g in d.groupby(["season", "poll_date"], sort=False)])
    mean, sd = X.mean(0), X.std(0) + 1e-9
    Z = np.c_[np.ones(len(X)), (X - mean) / sd]
    return {n: (mean, sd, _logistic(Z, ((later >= 1) & (later <= n)).astype(float))) for n in TOPS}


def _to_sum(z: np.ndarray, n: int) -> np.ndarray:
    """Chances from log-odds z, each row shifted so it adds up to n: exactly n teams are in the top n."""
    lo, hi = np.full((len(z), 1), -30.0), np.full((len(z), 1), 30.0)
    for _ in range(30):
        mid = (lo + hi) / 2
        over = (1 / (1 + np.exp(-np.clip(z + mid, -50, 50)))).sum(1, keepdims=True) > n
        lo, hi = np.where(over, lo, mid), np.where(over, mid, hi)
    return 1 / (1 + np.exp(-np.clip(z + mid, -50, 50)))


# --- Fixtures -----------------------------------------------------------------------------

def _is_tourney(g: pd.DataFrame) -> np.ndarray:
    """Conference tournament games: same conference, neutral site, in March."""
    return ((g["ca"] == g["cb"]) & (g["site"] == 0) & (g["start_date"].dt.month == 3)).to_numpy(bool)


def _season_games(con, season: int, past_only_before: datetime | None = None) -> pd.DataFrame:
    """Finished games before the NCAA tournament, one row each, from side a."""
    end = past_only_before or datetime(season, 12, 31)
    return con.execute("""
        SELECT game_id, start_date, team_id AS a, opponent_id AS b, conference AS ca, opponent_conference AS cb,
               CASE WHEN neutral_site THEN 0 WHEN is_home THEN 1 ELSE -1 END AS site,
               coalesce(conference_game, false) AS cg, CAST(pts - opp_pts AS DOUBLE) AS margin
        FROM d1_team_games WHERE season = ? AND team_id < opponent_id AND tournament IS NULL AND start_date < ?
          AND coalesce(season_type, '') <> 'postseason'
        ORDER BY start_date""", [season, end]).df()


def tourney_ends(con: duckdb.DuckDBPyConnection, season: int) -> dict[str, int]:
    """Days from each conference tournament's last game to that season's last poll before the
    NCAA tournament, from the season before (the nearest stored one when that is missing)."""
    have = [s for s, in con.execute("SELECT DISTINCT season FROM polls WHERE season <> ?", [season]).fetchall()]
    if not have:
        return {}
    s = min(have, key=lambda x: (x > season, abs(x - season)))
    last = con.execute("SELECT max(poll_date) FROM polls WHERE season = ? AND season_type IN (1, 2) AND month(poll_date) <> ?",
                       [s, FINAL_MONTH]).fetchall()[0][0]
    g = _season_games(con, s)
    g = g[_is_tourney(g)]
    return {c: max((last - t.to_pydatetime()).days, 0) for c, t in g.groupby("ca")["start_date"].max().items()}


def _bracket(order: np.ndarray, play) -> None:
    """order: sims x k team positions by seed. The top 4 seeds start in the quarterfinals, 5-8 a round
    earlier, 9-16 before that, and 17-18 first (as in futures.simulate_conf). play(a, b, on) -> winners."""
    n, k = order.shape
    seed = lambda i: order[:, i - 1] if i <= k else np.full(n, -1)

    def meet(a, b):
        on = (a >= 0) & (b >= 0)
        w = play(a, b, on)
        return np.where(on, w, np.where(a >= 0, a, b))

    s16, s15 = meet(seed(16), seed(17)), meet(seed(15), seed(18))
    r2 = {9: meet(seed(9), s16), 10: meet(seed(10), s15), 11: meet(seed(11), seed(14)), 12: meet(seed(12), seed(13))}
    qf = {i: meet(seed(i), r2[17 - i]) for i in (5, 6, 7, 8)}
    sf = {i: meet(seed(i), qf[9 - i]) for i in (1, 2, 3, 4)}
    meet(meet(sf[1], sf[4]), meet(sf[2], sf[3]))


# --- Simulation ---------------------------------------------------------------------------

def simulate(L: Learned, season: int, poll: pd.DataFrame, poll_date: datetime, first: ratings.Fit, now: ratings.Fit,
             done: pd.DataFrame, todo: pd.DataFrame, ends: dict[str, int], sd: float, n: int = N_SIMS,
             seed: int = 0, weeks: int = LAST, nxt: datetime | None = None) -> dict[int, pd.DataFrame]:
    """{polls ahead: chances by team_id}, for polls 1..weeks after `poll`.

    first: ratings as of the day before `poll`, for the week in progress (as pollproj does).
    now: ratings with everything played so far, for the weeks after it.
    done: every finished game of the season (_season_games columns); those since the poll count as they ended.
    todo: games still to play, the same columns without a margin.
    nxt: when the next poll comes out, when that is not a week after `poll` (the preseason poll).
    Columns: path_N and direct_N for each N in TOPS (direct from poll 2 on).
    """
    rng, nxt = np.random.default_rng(seed), nxt or poll_date + timedelta(days=7)
    polls_on = lambda t: np.maximum(np.ceil((t - nxt) / pd.Timedelta(days=7)), 0).astype(int) + 1    # the first poll after t
    r1, r2 = first.ratings.set_index("team_id"), now.ratings.set_index("team_id")
    ids = r1.index.intersection(r2.index)
    r1, r2, T, row = r1.loc[ids], r2.loc[ids], len(ids), np.arange(n)[:, None]
    pos = pd.Series(np.arange(T), ids)
    known = lambda g: g[g["a"].isin(ids) & g["b"].isin(ids)]
    done, todo = known(done), known(todo)
    conf = r2["conference"].to_numpy()

    # Conference tournaments: ones not begun are drawn as brackets; begun ones play what is scheduled.
    begun = set(done.loc[_is_tourney(done), "ca"])
    todo = todo[~(_is_tourney(todo) & ~todo["ca"].isin(begun))]
    brackets: dict[int, list[str]] = {}
    for c, days in ends.items():
        over = last_poll(season) - timedelta(days=days)
        wk = int(polls_on(pd.Series([over])).iloc[0])
        if c not in begun and over > poll_date and wk <= weeks:
            brackets.setdefault(wk, []).append(c)

    since = done[done["start_date"] > poll_date]
    g = pd.concat([since, todo.assign(margin=np.nan)], ignore_index=True)
    g["wk"] = polls_on(g["start_date"])
    old = done[(done["start_date"] <= poll_date) & done["cg"].astype(bool)]
    a, b, won = pos[old["a"]].to_numpy(), pos[old["b"]].to_numpy(), (old["margin"] > 0).to_numpy()
    cw = np.tile(np.bincount(np.where(won, a, b), minlength=T).astype(float), (n, 1))        # conference wins, games
    cn = np.tile(np.bincount(np.r_[a, b], minlength=T).astype(float), (n, 1))

    # The rating's walk: `gone` is where it is this week, `end` where the season takes it. Games are
    # decided by where it ends: a rating changes because the team was better or worse than it said.
    w0 = _week_no(poll_date, season)
    steps = L.walk[w0:, None, None] * rng.normal(size=(SEASON_WEEKS - w0, n, T))
    end, gone = steps.sum(0), np.zeros((n, T))
    lean = rng.normal(size=(n, T))                                       # the part of each miss that stays
    pool_size = np.array([len(x) for x in L.model.misses])
    pool_at, pool = np.r_[0, np.cumsum(pool_size)[:-1]], np.concatenate([np.sort(x) for x in L.model.misses])

    share = np.tile(poll["share"].reindex(ids).fillna(0).to_numpy(float), (n, 1))
    rank = np.tile(poll["rank"].reindex(ids).fillna(0).to_numpy(int), (n, 1))
    out, direct = {}, {}
    for k in range(1, weeks + 1):
        f, r = (first, r1) if k == 1 else (now, r2)
        em, tempo = r["adj_em"].to_numpy(), r["adj_t"].to_numpy()
        rate = em + gone
        tally = {c: np.zeros(n * T) for c in ("wins", "losses", "upset", "bad", "surprise", "votes")}

        def play(ia, ib, site, margin=None, on=None):
            """Games a vs b (sims x games): margins drawn, or as they ended. Adds to tally; returns a won."""
            poss = (tempo[ia] + tempo[ib] - f.avg_tempo) / 100
            pred = (rate[row, ia] - rate[row, ib] + 2 * f.hca * site) * poss
            left = (end - gone)[row, ia] - (end - gone)[row, ib]
            m = pred + left * poss + rng.normal(0, sd, pred.shape)
            if margin is not None:
                m = np.where(np.isnan(margin), m, margin)
            p, w = _phi(pred / sd), m > 0
            for me, you, won_, p_, s_ in ((ia, ib, w, p, m - pred), (ib, ia, ~w, 1 - p, pred - m)):
                at, votes = row * T + me, share[row, you]
                put = lambda c, v: np.add(tally[c], np.bincount((at if on is None else at[on]).ravel(), minlength=n * T,
                                          weights=(v if on is None else v[on]).ravel()), out=tally[c])
                put("wins", won_.astype(float)), put("losses", (~won_).astype(float))
                put("upset", np.where(won_, 1 - p_, 0.0)), put("bad", np.where(~won_, p_, 0.0))
                put("surprise", s_ / 10), put("votes", np.where(won_, votes, 0.0))
            return w

        wk = g[g["wk"] == k]
        if len(wk):
            ia, ib = (np.tile(pos[wk[c]].to_numpy(), (n, 1)) for c in ("a", "b"))
            w = play(ia, ib, wk["site"].to_numpy(float), wk["margin"].to_numpy(float))
            c = wk["cg"].to_numpy(bool)
            for me, won_ in ((ia, w), (ib, ~w)):
                at = (row * T + me[:, c]).ravel()
                cw += np.bincount(at, weights=won_[:, c].ravel().astype(float), minlength=n * T).reshape(n, T)
                cn += np.bincount(at, minlength=n * T).reshape(n, T)
        for c in brackets.get(k, []):
            tm = np.nonzero(conf == c)[0]
            if len(tm) < 4:
                continue
            pct = cw[:, tm] / np.maximum(cn[:, tm], 1) + 1e-6 * rng.random((n, len(tm)))

            def meet(a_, b_, on):
                x, y = np.where(on, a_, 0), np.where(on, b_, 1)
                return np.where(play(x[:, None], y[:, None], 0, on=on[:, None])[:, 0], x, y)
            _bracket(tm[np.argsort(-pct, axis=1)][:, :18], meet)

        day = poll_date if k == 1 else nxt + timedelta(days=7 * (k - 2))     # when the poll this week starts from came out
        share, rank = _next_poll(L, share, rank, rate, {c: v.reshape(n, T) for c, v in tally.items()},
                                 pollproj.early_weight(season, day), lean, pool, pool_at, pool_size, rng)
        full = _order(share, rng)
        out[k] = pd.DataFrame({f"path_{t}": (full <= t).mean(0) for t in TOPS}, index=ids)
        rank = np.where((full <= 25) & (share > 0), full, 0)
        gone = gone + steps[k - 1] if k - 1 < len(steps) else gone
        if k == 1:
            direct = _direct(L, share, rank, r2["adj_em"].to_numpy() + gone, min(n, DIRECT_SIMS), weeks)
    for k, d in direct.items():
        for t in TOPS:
            out[k][f"direct_{t}"] = d[t]
    return out


def _order(share: np.ndarray, rng) -> np.ndarray:
    o = np.argsort(-(share + 1e-9 * rng.random(share.shape)), axis=1)
    out = np.empty_like(o)
    np.put_along_axis(out, o, np.broadcast_to(np.arange(1, o.shape[1] + 1), o.shape), 1)
    return out


def _next_poll(L: Learned, share, rank, rate, t, early, lean, pool, pool_at, pool_size, rng) -> tuple[np.ndarray, np.ndarray]:
    """One poll to the next, for every simulation at once (pollproj.simulate does one at a time)."""
    n, T = share.shape
    top = -np.partition(-rate, pollproj.TOP_RATED - 1, axis=1)[:, pollproj.TOP_RATED - 1:pollproj.TOP_RATED]
    si, ti = np.nonzero((share > 0) | (rate >= top))                     # the same candidates as one week ahead
    v = {c: x[si, ti] for c, x in t.items()}
    X = pollproj.columns(share[si, ti], rate[si, ti] / 10, v["wins"], v["losses"], v["upset"], v["bad"], v["surprise"],
                         v["votes"], early)
    mu, grp = pollproj.predict_share(L.model, X, rank[si, ti])
    z = np.sqrt(L.carry) * lean[si, ti] + np.sqrt(1 - L.carry) * rng.normal(size=len(mu))
    miss = pool[pool_at[grp] + np.minimum(_phi(z) * pool_size[grp], pool_size[grp] - 1).astype(int)]
    new = np.zeros((n, T))
    new[si, ti] = np.clip(mu + miss, 0, None) + 1e-9 * rng.random(len(mu))
    # In HOLD of the polls, ranked teams that did not lose keep their order (pollproj._keep_order).
    hold = np.nonzero(rng.random(n) < pollproj.HOLD)[0]
    new[hold] = _keep_order(new[hold], rank[hold] + 0.5 * rng.random((len(hold), T)) * (rank[hold] >= 1),
                            t["losses"][hold], t["votes"][hold] >= pollproj.BIG_WIN)
    return np.where(new < MIN_VOTES, 0, new), rank


def _keep_order(new: np.ndarray, rank: np.ndarray, losses: np.ndarray, big_win: np.ndarray) -> np.ndarray:
    """pollproj._keep_order for every simulation (row) at once."""
    slots = min(40, new.shape[1])                                        # ties can rank more than 25 teams

    def ordered(kept):
        who = np.argsort(np.where(kept, rank, np.inf), axis=1)[:, :slots]
        val = np.sort(np.where(kept, -new, np.inf), axis=1)[:, :slots]
        ok, out = np.isfinite(val), new.copy()
        out[np.nonzero(ok)[0], who[ok]] = -val[ok]
        return out
    kept = (rank >= 1) & (losses == 0)
    return ordered(kept & ~(big_win & (new > ordered(kept)))) if (big_win & kept).any() else ordered(kept)


def _direct(L: Learned, share, rank, rate, n: int, weeks: int) -> dict[int, dict[int, np.ndarray]]:
    """The direct model from each simulated next poll, averaged. {polls ahead: {N: chance per team}}"""
    share, rank, rating = share[:n], rank[:n], rate[:n] / 10
    top = -np.partition(-rating, pollproj.TOP_RATED - 1, axis=1)[:, pollproj.TOP_RATED - 1:pollproj.TOP_RATED]
    use = ((share > 0) | (rating >= top)).any(0)
    share, rank, rating = share[:, use], rank[:, use], rating[:, use]
    pool = (share > 0) | (rating >= top)                                 # the teams the model was fitted on
    X = _direct_x(share, rank, rating)
    out = {}
    for k in range(FIRST, weeks + 1):
        p, prev = {}, np.zeros(len(use))
        for t in TOPS:
            mean, sd, w = L.direct[k - 1][t]
            z = w[0] + ((X - mean) / sd) @ w[1:]
            full = np.zeros(len(use))
            full[use] = _to_sum(np.where(pool, z, -50), t).mean(0)
            p[t] = prev = np.maximum(full, prev)                          # top 5 is never above top 10
        out[k] = p
    return out


# --- Chances --------------------------------------------------------------------------------

def chances(sim: pd.DataFrame, ahead: int) -> pd.DataFrame:
    """Our chance per team, contract kind and n, with the two methods as the range."""
    out, w = [], WEIGHT[ahead]
    cum = lambda how, t: sim[f"{how}_{t}"].to_numpy()
    for kind, t in [("top", 5), ("top", 10), ("top", 25), ("rank", 1), ("rank", 2), ("rank", 3)]:
        less = TOPS[TOPS.index(t) - 1] if kind == "rank" and t > 1 else None
        a, b = (np.clip(cum(h, t) - (cum(h, less) if less else 0), 0, 1) for h in ("path", "direct"))
        out.append(pd.DataFrame({"team_id": sim.index, "kind": kind, "n": t, "model_p": w * a + (1 - w) * b,
                                 "model_lo": np.minimum(a, b), "model_hi": np.maximum(a, b)}))
    return pd.concat(out, ignore_index=True)


def project(con: duckdb.DuckDBPyConnection, season: int, sd: float, now: datetime, n: int = N_SIMS,
            rows: pd.DataFrame | None = None, released_before: datetime | None = None) -> dict[int, dict]:
    """Chances for the polls FIRST..LAST after the latest stored one: {polls ahead: {date, chances}}.
    Polls after the NCAA tournament starts are left out. Empty without a poll.
    rows: pollproj.training_rows of the past seasons, when the caller has them (they take a while).
    released_before: for replaying a past day, use the last poll dated before this, and the games that
    were played later as the schedule (not their results, nor tournament rounds not yet set)."""
    w = con.execute("""SELECT season_type, week, poll_date FROM polls WHERE season = ? AND season_type IN (1, 2)
                         AND poll_date < ? ORDER BY poll_date DESC LIMIT 1""", [season, released_before or datetime.max]).fetchall()
    w = w[0] if w else None
    nxt = pollproj.next_poll(con, season, w[2]) if w else None
    if nxt is None:
        return {}
    day = w[2]
    want = {k: (nxt + timedelta(days=7 * (k - 1))).date() for k in range(FIRST, LAST + 1)}
    want = {k: d for k, d in want.items() if d <= last_poll(season).date()}
    if not want:
        return {}
    if rows is None:
        past = [s for s, in con.execute("SELECT DISTINCT season FROM polls WHERE season < ? ORDER BY 1", [season]).fetchall()]
        rows = pollproj.training_rows(con, past, sd)
    L = learn(con, rows)
    prior = ratings.preseason_prior(con, season)
    first = pollproj.ratings_at(con, season, (day - timedelta(days=1)).date(), prior)
    latest = pollproj.ratings_at(con, season, (now - timedelta(days=1)).date() if released_before else now.date(), prior)
    until = nxt + timedelta(days=7 * (max(want) - 1))
    done = _season_games(con, season, now)
    todo = con.execute("""
        WITH c AS (SELECT team_id, any_value(conference) AS conf FROM d1_team_games WHERE season = $s GROUP BY 1)
        SELECT s.game_id, s.start_date, s.home_team_id AS a, s.away_team_id AS b, h.conf AS ca, v.conf AS cb,
               CASE WHEN coalesce(s.neutral_site, false) THEN 0 ELSE 1 END AS site, h.conf = v.conf AS cg
        FROM schedule s JOIN c h ON h.team_id = s.home_team_id JOIN c v ON v.team_id = s.away_team_id
        WHERE s.season = $s AND s.start_date > $a AND s.start_date < $b
          AND coalesce(s.status, '') NOT IN ('STATUS_CANCELED', 'STATUS_POSTPONED', 'canceled', 'postponed')""",
        {"s": season, "a": max(now, day), "b": until}).df()
    if released_before:
        todo = _season_games(con, season, until)
        todo = _hide_pairings(todo[todo["start_date"] >= max(now, day)])
    todo = todo[~todo["game_id"].isin(done["game_id"])]
    sim = simulate(L, season, pollproj.poll_table(con, season, w[0], w[1]), day, first, latest, done, todo,
                   tourney_ends(con, season), sd, n, weeks=max(want), nxt=nxt)
    return {k: {"date": d, "chances": chances(sim[k], k)} for k, d in want.items()}


# --- Backtest -------------------------------------------------------------------------------

def _hide_pairings(todo: pd.DataFrame) -> pd.DataFrame:
    """Later rounds of a conference tournament are not known in advance: keep each team's next game only."""
    seen, keep = set(), []
    for t, a, b in zip(_is_tourney(todo), todo["a"], todo["b"]):
        keep.append(not (t and (a in seen or b in seen)))
        if t:
            seen |= {a, b}
    return todo[keep]


def _rank_rates(con, rows: pd.DataFrame, k: int) -> dict[int, np.ndarray]:
    """Baseline: how often a team at each rank (0 = unranked with votes, 26 = none) was in the top N
    k polls later, counting ranks next to it half."""
    d = _later_ranks(con, rows, k)
    b = np.where(d["ap_rank"] >= 1, d["ap_rank"], np.where(d["share"] > 0, 0, 26))
    out = {}
    for t in TOPS:
        hit = np.bincount(b, weights=d["later"].between(1, t).to_numpy(float), minlength=27)
        n = np.bincount(b, minlength=27).astype(float)
        near = lambda x: np.r_[x[0], [x[r] + 0.5 * ((x[r - 1] if r > 1 else 0) + (x[r + 1] if r < 25 else 0)) for r in range(1, 26)], x[26]]
        out[t] = near(hit) / np.maximum(near(n), 1)
    return out


def backtest(con: duckdb.DuckDBPyConnection, seasons: list[int], sd: float, n: int = 1000,
             test: list[int] | None = None, rows: pd.DataFrame | None = None) -> pd.DataFrame:
    """Each season held out: price polls FIRST..LAST ahead from every poll, right after it comes out
    ("start") and once that week's games are over ("end"). One row per team, poll and N."""
    rows = pollproj.training_rows(con, seasons, sd) if rows is None else rows
    out = []
    for s in test or seasons:
        train = rows[rows["season"] != s]
        L, rates = learn(con, train), {k: _rank_rates(con, train, k) for k in range(FIRST, LAST + 1)}
        prior, ends, games = ratings.preseason_prior(con, s), tourney_ends(con, s), _season_games(con, s)
        polls = con.execute("""SELECT DISTINCT season_type, week, poll_date FROM polls WHERE season = ? AND season_type IN (1, 2)
                               AND month(poll_date) <> ? ORDER BY poll_date""", [s, FINAL_MONTH]).fetchall()
        by_day, fits = {p[2].date(): p for p in polls}, {}

        def fit(day):
            if day not in fits:
                fits[day] = ratings.fit(con, s, as_of=(day - timedelta(days=1)).date(), prior=prior)
            return fits[day]

        for ty, wk, day in polls:
            to = {k: by_day.get((day + timedelta(days=7 * k)).date()) for k in range(FIRST, LAST + 1)}
            to = {k: p for k, p in to.items() if p}
            if not to:
                continue
            try:
                first = fit(day)
            except ValueError:                                   # no games yet
                continue
            poll = pollproj.poll_table(con, s, ty, wk)
            for when, now in (("start", day), ("end", day + timedelta(days=7))):
                sim = simulate(L, s, poll, day, first, fit(now), games[games["start_date"] <= now],
                               _hide_pairings(games[games["start_date"] > now]), ends, sd, n, seed=wk, weeks=max(to))
                r = first.ratings.set_index("team_id")["rank"]
                for k, p in to.items():
                    d = sim[k]
                    d = d[(poll["share"].reindex(d.index).fillna(0) > 0) | (r.reindex(d.index) <= 100)]
                    later = pollproj.poll_table(con, s, p[0], p[1])["rank"].reindex(d.index).fillna(0)
                    now_rank, votes = (poll[c].reindex(d.index).fillna(0) for c in ("rank", "share"))
                    b = np.where(now_rank >= 1, now_rank, np.where(votes > 0, 0, 26)).astype(int)
                    for t in TOPS:
                        out.append(pd.DataFrame({
                            "season": s, "poll": day, "when": when, "ahead": k, "n": t, "team_id": d.index,
                            "path": d[f"path_{t}"].to_numpy(), "direct": d[f"direct_{t}"].to_numpy(),
                            "rates": rates[k][t][b], "y": later.between(1, t).to_numpy(float)}))
    d = pd.concat(out, ignore_index=True)
    w = d["ahead"].map(WEIGHT)
    return d.assign(ours=w * d["path"] + (1 - w) * d["direct"])


def summarize(b: pd.DataFrame) -> pd.DataFrame:
    """Log loss per poll, summed over teams and N (lower is better), and in how many seasons ours beat each."""
    b, how = b.reset_index(drop=True), ["rates", "path", "direct", "ours"]
    y = b["y"].to_numpy()[:, None]
    p = b[how].clip(0.002, 0.998).to_numpy()
    ll = pd.DataFrame(-np.log(np.where(y == 1, p, 1 - p)), columns=how).assign(**b[["when", "ahead", "season", "poll"]])
    ll = ll.groupby(["when", "ahead", "season", "poll"]).sum()
    out = ll.groupby(["when", "ahead"]).mean().assign(polls=ll.groupby(["when", "ahead"]).size())
    by = ll.groupby(["when", "ahead", "season"]).mean()
    for h in how[:-1]:
        out[f"beats_{h}"] = (by["ours"] < by[h]).groupby(["when", "ahead"]).sum()
    return out
