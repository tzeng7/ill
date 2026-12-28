"""Next week's AP Top 25: how the poll moves, learned from past polls, then simulated.

Model. For each team, next poll's vote share (points / (25 x voters)) is a linear
function of this poll's share, our rating, and the week's results. Ranked and unranked
teams each get their own coefficients, because voters treat them differently: a ranked
team that does not lose nearly always keeps its place, however few points it has.

    share_next = b0 + b1*share + b2*rating + b3*(share>0) + b4*wins + b5*losses
               + b6*upset_wins + b7*bad_losses + b8*surprise + b9*losses*share
               + b10*(no loss) + b11*beat_votes + b12*(lost)*rating
               + early*(b13 + b14*losses + b15*beat_votes) + noise

- upset_wins: sum over wins of (1 - our pre-game win chance), times room; beating a better
  team counts more
- bad_losses: sum over losses of our pre-game win chance; losing a game you should win costs more
- surprise: sum of (actual - predicted margin) / 10, how much better or worse than expected
- beat_votes: sum over wins of the opponent's current share, times room; voters reward
  beating teams they rank
- room: 1 - this poll's share. No. 1 already has nearly every vote, so a big win cannot
  lift it; without this, No. 1 to 3 were projected worse than before
- rating: our adj_em before the week, in units of 10 points
- early: 1 at the season's start, fading as exp(-weeks / EARLY_WEEKS). In November voters know
  little about a team, and one result moves it much further than the same result in February
- both leagues share this model, but the early terms and the next point are for men only (EARLY)
- upset_wins, beat_votes and surprise level off (WIN_CAP, SURPRISE_CAP): three big wins in one week
  do not move a team three times as far as one
- noise: a miss drawn from the real ones of similar teams in past polls (rank group, or
  votes when unranked, whether the team lost, had a quiet week, or won something
  that mattered, and whether it is early in the season). Real misses are mostly small
  with a few big ones, which a normal curve gets wrong.

Voters also rank by hand, not by points: ranked teams that did not lose mostly keep their
order. So in HOLD of the simulated polls those teams keep it: the simulated shares stay as
drawn, but the largest goes to the best-ranked of them, and so on. A team that beat one of
the very top teams (BIG_WIN) may still climb out of that order; voters do move those teams up.

Coefficients come from every pair of consecutive regular-season polls in the
stored seasons (`fit_model`). Projection (`project`) simulates the week's
scheduled games from our win probabilities (margin ~ Normal(predicted, margin_sd)),
computes each team's next share per simulation, and ranks the top 25. The
backtest (`backtest`) holds each season out, fits on the others, and scores
the projection of every week of the held-out season against the real poll.

Candidates: teams in this poll (ranked or receiving votes) plus our top 60, so
an unranked team can enter.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta

import duckdb
import numpy as np
import pandas as pd

from . import ratings

FEATURES = ["share", "rating", "in_poll", "wins", "losses", "upset_wins", "bad_losses", "surprise",
            "loss_x_share", "no_loss", "beat_votes", "loss_x_rating", "early", "early_losses", "early_beat_votes"]
EARLY = True                          # the early terms and the caps below. Set per league (settings.poll_early): they
                                      # made held-out men's polls clearly better; the women's gain was within noise
EARLY_WEEKS = 6                       # 3 to 10 score about the same on held-out seasons
WIN_CAP, SURPRISE_CAP = 1.0, 3.0      # a week's upset_wins and beat_votes, and surprise, level off here;
                                      # WIN_CAP 0.7 to 1.5 scores about the same
TOP_RATED = 60
N_SIMS = 4000


# --- Polls -------------------------------------------------------------------

def poll_table(con: duckdb.DuckDBPyConnection, season: int, season_type: int, week: int) -> pd.DataFrame:
    """One poll: team_id, rank (0 = receiving votes), points, share."""
    p = con.execute("""SELECT team_id, rank, points, first_place FROM polls
                       WHERE season = ? AND season_type = ? AND week = ? AND team_id IS NOT NULL""",
                    [season, season_type, week]).df()
    voters = max(int(p["first_place"].sum()), 1)
    p["share"] = p["points"] / (25 * voters)
    return p.set_index("team_id")


def poll_pairs(con: duckdb.DuckDBPyConnection, season: int) -> list[tuple]:
    """Consecutive regular-season polls: (type, week, date) of this poll and the next."""
    w = con.execute("""SELECT DISTINCT season_type, week, poll_date FROM polls
                       WHERE season = ? AND season_type IN (1, 2) ORDER BY poll_date""", [season]).fetchall()
    return [(a, b) for a, b in zip(w, w[1:])]


def last_poll(season: int) -> datetime:
    """The last poll before the NCAA tournament, dated as ESPN does: the Monday after Selection
    Sunday, which falls on March 11-17."""
    d = datetime(season, 3, 12, 8)
    return d + timedelta(days=(7 - d.weekday()) % 7)


def next_poll(con: duckdb.DuckDBPyConnection, season: int, day: datetime) -> datetime | None:
    """When the poll after the one of `day` comes out. Weekly, with two exceptions: the preseason poll
    stands until the first Monday at least 6 days after the season's first game, and no weekly poll
    follows the last one before the NCAA tournament (None: the final poll is not projected, because
    voters then follow the tournament, not one week's results)."""
    if day.date() >= last_poll(season).date():
        return None
    first = con.execute("""SELECT min(d) FROM (SELECT min(start_date) AS d FROM team_games WHERE season = $s
                           UNION ALL SELECT min(start_date) FROM schedule WHERE season = $s)""", {"s": season}).fetchall()[0][0]
    first = first or datetime(season - 1, 11, 3)
    if day < first and day.month >= 9:
        d = datetime.combine(first.date() + timedelta(days=6), datetime.min.time()) + timedelta(hours=8)
        return d + timedelta(days=(7 - d.weekday()) % 7)
    return day + timedelta(days=7)


def ratings_at(con: duckdb.DuckDBPyConnection, season: int, as_of: date, prior=None) -> ratings.Fit:
    """Ratings as of a day. Until nearly every team has played, last season's ratings stand in."""
    try:
        f = ratings.fit(con, season, as_of=as_of, prior=prior)
    except ValueError:
        return ratings.before_games(con, season, prior)
    # Only Division I teams have a conference: the women's list adds about 250 lower-division teams, never rated.
    d1 = con.execute("SELECT count(conference) FROM teams WHERE season = ?", [season]).fetchall()[0][0]
    if len(f.ratings) < 0.9 * d1:
        try:
            return ratings.before_games(con, season, prior)
        except ValueError:                               # no last season stored
            pass
    return f


# --- Games and features ---------------------------------------------------------

def early_weight(season: int, day: date) -> float:
    """How early in the season a poll is: 1 until November 8, then fading. 0 all season when EARLY is off."""
    if not EARLY:
        return 0.0
    weeks = (pd.Timestamp(day) - pd.Timestamp(season - 1, 11, 8)) / pd.Timedelta(days=7)
    return float(np.exp(-max(weeks, 0.0) / EARLY_WEEKS))


def columns(share, rating, wins, losses, upset, bad, surprise, votes, early) -> np.ndarray:
    """The columns FEATURES from a week's sums per team. upset, votes: before the room factor.
    pollahead builds its polls with this too."""
    room = 1 - share
    level = lambda x, cap: cap * np.tanh(x / cap) if EARLY else x
    beat = level(votes * room, WIN_CAP)
    early = np.broadcast_to(early, np.shape(share))
    return np.c_[share, rating, share > 0, wins, losses, level(upset * room, WIN_CAP), bad,
                 level(surprise, SURPRISE_CAP), losses * share, losses == 0, beat, (losses > 0) * rating,
                 early, early * losses, early * beat]


def game_predictions(f: ratings.Fit, g: pd.DataFrame) -> np.ndarray:
    """Predicted margin for team_id vs opponent_id rows (is_home, neutral_site). NaN when unrated."""
    r = f.ratings.set_index("team_id")
    ok = g["team_id"].isin(r.index) & g["opponent_id"].isin(r.index)
    out = np.full(len(g), np.nan)
    if not ok.any():
        return out
    a, b = r.loc[g.loc[ok, "team_id"]], r.loc[g.loc[ok, "opponent_id"]]
    site = np.where(g.loc[ok, "neutral_site"], 0, np.where(g.loc[ok, "is_home"], 1, -1))
    poss = a["adj_t"].to_numpy() + b["adj_t"].to_numpy() - f.avg_tempo
    ea = a["adj_o"].to_numpy() + b["adj_d"].to_numpy() - f.avg_eff + f.hca * site
    eb = b["adj_o"].to_numpy() + a["adj_d"].to_numpy() - f.avg_eff - f.hca * site
    out[ok.to_numpy()] = (ea - eb) * poss / 100
    return out


def _phi(x):
    from math import erf, sqrt
    return 0.5 * (1 + np.vectorize(erf, otypes=[float])(np.asarray(x, dtype=float) / sqrt(2)))


def features(cands: pd.DataFrame, games: pd.DataFrame, margins: np.ndarray, sd: float) -> np.ndarray:
    """Feature matrix, one row per candidate, for one set of game margins.

    cands: index team_id, columns share, rating, and early (0 when absent). games: team-level rows
    (team_id, pred_margin, opp_share), one per team per game; margins: that team's margin.
    """
    return _Features(cands, games, sd)(margins)


class _Features:
    """features() with the per-game work done once, for many simulated margins."""

    def __init__(self, cands: pd.DataFrame, games: pd.DataFrame, sd: float):
        pos = pd.Series(np.arange(len(cands)), index=cands.index)
        self.idx = pos.reindex(games["team_id"]).to_numpy()
        keep = ~np.isnan(self.idx)
        self.keep, self.idx = keep, self.idx[keep].astype(int)
        self.pred = games["pred_margin"].to_numpy()[keep]
        self.p = _phi(self.pred / sd)
        self.opp_share = games["opp_share"].to_numpy(dtype=float)[keep]
        self.n = len(cands)
        self.share, self.rating = (cands[c].to_numpy(dtype=float) for c in ("share", "rating"))
        self.early = cands["early"].to_numpy(dtype=float) if "early" in cands else 0.0

    def __call__(self, margins: np.ndarray) -> np.ndarray:
        m = np.asarray(margins)[self.keep]
        won = m > 0
        b = lambda w: np.bincount(self.idx, weights=w, minlength=self.n)
        return columns(self.share, self.rating, b(won.astype(float)), b((~won).astype(float)),
                       b(np.where(won, 1 - self.p, 0.0)), b(np.where(~won, self.p, 0.0)), b((m - self.pred) / 10),
                       b(np.where(won, self.opp_share, 0.0)), self.early)


def week_setup(con: duckdb.DuckDBPyConnection, season: int, poll: pd.DataFrame, as_of: date,
               games: pd.DataFrame, prior=None, f: ratings.Fit | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Candidates (share, rating, in_poll) and the candidates' games with predicted margins.

    games: one row per team per game: team_id, opponent_id, is_home, neutral_site
    (and margin, for past weeks). f: ratings to use instead of a fit as of `as_of`.
    """
    f = f or ratings.fit(con, season, as_of=as_of, prior=prior)
    r = f.ratings.set_index("team_id")
    top = r.nsmallest(TOP_RATED, "rank").index
    ids = poll.index.union(top).intersection(r.index)
    cands = pd.DataFrame(index=ids)
    cands["share"] = poll["share"].reindex(ids).fillna(0.0)
    cands["in_poll"] = (cands["share"] > 0).astype(float)
    cands["early"] = early_weight(season, as_of + timedelta(days=1))        # as_of is the day before the poll
    cands["rating"] = r.loc[ids, "adj_em"] / 10
    cands["team"] = r.loc[ids, "team"]
    cands["our_rank"] = r.loc[ids, "rank"]
    cands["ap_rank"] = poll["rank"].reindex(ids).fillna(0).astype(int)
    g = games[games["team_id"].isin(ids)].copy()
    g["pred_margin"] = game_predictions(f, g)
    g["opp_share"] = poll["share"].reindex(g["opponent_id"]).fillna(0.0).to_numpy()
    return cands, g.dropna(subset=["pred_margin"])


def _past_games(con, season: int, start: datetime, end: datetime) -> pd.DataFrame:
    return con.execute("""SELECT team_id, opponent_id, is_home, neutral_site, game_id,
                                 pts - opp_pts AS margin
                          FROM d1_team_games WHERE season = ? AND start_date > ? AND start_date < ?""",
                       [season, start, end]).df()


def training_rows(con: duckdb.DuckDBPyConnection, seasons: list[int], sd: float) -> pd.DataFrame:
    """One row per candidate per pair of consecutive polls, with the real results and next share."""
    rows = []
    for s in seasons:
        prior = ratings.preseason_prior(con, s)
        for (ta, wa, da), (tb, wb, db_) in poll_pairs(con, s):
            a, b = poll_table(con, s, ta, wa), poll_table(con, s, tb, wb)
            games = _past_games(con, s, da, db_)
            as_of = (da - timedelta(days=1)).date()
            try:
                cands, g = week_setup(con, s, a, as_of, games, prior)
            except ValueError:                       # no games yet before the preseason poll
                continue
            X = pd.DataFrame(features(cands, g, g["margin"].to_numpy(), sd), index=cands.index,
                             columns=FEATURES)
            X["target"] = b["share"].reindex(cands.index).fillna(0.0)
            X["ap_rank"] = cands["ap_rank"]
            X["next_rank"] = b["rank"].reindex(cands.index).fillna(0).astype(int)
            X["season"], X["week"], X["poll_date"] = s, wb, db_
            rows.append(X.reset_index(names="team_id"))
    return pd.concat(rows, ignore_index=True)


# --- Model -----------------------------------------------------------------------

@dataclass
class Model:
    coef: np.ndarray                   # row 0 ranked teams, row 1 unranked; intercept first, then FEATURES
    misses: list[np.ndarray]           # real minus fitted share, per noise group (_noise_group)
    n: int


RANK_GROUPS = [5, 15, 25]             # noise groups of ranked teams: top 5, 6-15, 16-25
VOTE_GROUPS = [0.02, 0.005]           # and of unranked ones: at least 2% of the points, 0.5%, less
WEEK_GROUPS = 3 * (len(RANK_GROUPS) + len(VOTE_GROUPS) + 1)
N_GROUPS = 2 * WEEK_GROUPS            # the same groups again for polls early in the season
EARLY_NOISE = np.exp(-1)              # early for the noise: the first EARLY_WEEKS weeks
HOLD = 0.6                            # best of 0.3 to 1 on held-out seasons; 0.5 to 0.7 score the same
BIG_WIN = 0.7                         # share of the votes held by the teams beaten: about one top-7 team.
                                      # 0.5 to 0.8 score about the same on held-out seasons
QUIET_UPSET, QUIET_VOTES = 0.2, 0.05  # a quiet week: no loss, and upset_wins and beat_votes below these
MIN_GROUP = 20                        # a smaller group uses everyone's misses


def _noise_group(rank: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Noise group: rank (votes when unranked) x the week: quiet, a win that mattered, or a loss,
    apart for polls early in the season.

    X: columns FEATURES. Voters hardly move an idle team or one that beat a weak opponent.
    """
    rank = np.asarray(rank)
    share, losses, upset, votes_won, early = (X[:, FEATURES.index(c)] for c in
                                              ("share", "losses", "upset_wins", "beat_votes", "early"))
    week = np.where(losses > 0, 2, np.where((upset < QUIET_UPSET) & (votes_won < QUIET_VOTES), 0, 1))
    ranked = np.digitize(rank, RANK_GROUPS, right=True)
    votes = len(RANK_GROUPS) + (share[..., None] < np.array(VOTE_GROUPS)).sum(-1)
    return np.where(rank >= 1, ranked, votes) * 3 + week + WEEK_GROUPS * (early > EARLY_NOISE)


def fit_model(rows: pd.DataFrame, ridge: float = 1.0) -> Model:
    X = np.c_[np.ones(len(rows)), rows[FEATURES].to_numpy(dtype=float)]
    y = rows["target"].to_numpy(dtype=float)
    rank = rows["ap_rank"].to_numpy()
    pen = ridge * np.eye(X.shape[1])
    pen[0, 0] = 1e-6                                  # not shrunk; keeps an empty group solvable
    coef = np.array([np.linalg.solve(X[k].T @ X[k] + pen, X[k].T @ y[k]) for k in (rank >= 1, rank < 1)])
    miss = y - np.clip(_fitted(coef, X, rank), 0, None)
    grp = _noise_group(rank, X[:, 1:])
    return Model(coef, [miss[grp == i] if (grp == i).sum() > MIN_GROUP else miss for i in range(N_GROUPS)], len(rows))


def _fitted(coef: np.ndarray, X1: np.ndarray, rank: np.ndarray) -> np.ndarray:
    return (X1 * coef[np.where(np.asarray(rank) >= 1, 0, 1)]).sum(axis=1)


def predict_share(m: Model, X: np.ndarray, rank: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fitted next share (at least 0) and noise group per team."""
    return np.clip(_fitted(m.coef, np.c_[np.ones(len(X)), X], rank), 0, None), _noise_group(rank, X)


def _beaten_share(X: np.ndarray) -> np.ndarray:
    """Summed vote share of the teams each team beat: beat_votes without its cap and room factor."""
    beat = X[:, FEATURES.index("beat_votes")]
    if EARLY:
        beat = WIN_CAP * np.arctanh(np.minimum(beat / WIN_CAP, 1 - 1e-9))
    return beat / np.maximum(1 - X[:, FEATURES.index("share")], 1e-9)


# --- Simulation ------------------------------------------------------------------

def _keep_order(nxt: np.ndarray, rank: np.ndarray, losses: np.ndarray, big_win: np.ndarray | None = None) -> np.ndarray:
    """The same shares, handed out in current rank order among ranked teams that did not lose.

    big_win: teams that keep their own drawn share when it is better than the one the order gives
    them. A team's own big win never moves it down; another team's can."""
    if big_win is not None and big_win.any():
        rank = np.where(big_win & (nxt > _keep_order(nxt, rank, losses)), 0, rank)
    kept = np.nonzero((rank >= 1) & (losses == 0))[0]
    kept = kept[np.argsort(rank[kept], kind="stable")]
    out = nxt.copy()
    out[kept] = np.sort(nxt[kept])[::-1]
    return out


def simulate(m: Model, cands: pd.DataFrame, g: pd.DataFrame, sd: float, n: int = N_SIMS,
             seed: int = 0, pin_known: bool = False, hold: float | None = None) -> pd.DataFrame:
    """Distribution of the next poll's rank per candidate.

    Each game is drawn once per simulation, so both teams' rows see the same
    result (margin ~ Normal(predicted, sd)). With pin_known, rows whose `margin`
    is known (games already played) keep that margin in every simulation.
    """
    rng = np.random.default_rng(seed)
    codes, uniq = pd.factorize(g["game_id"].astype(str))
    sign = np.where(g["team_id"].to_numpy() < g["opponent_id"].to_numpy(), 1.0, -1.0)
    low_pred = np.zeros(len(uniq))                    # the lower-id team's predicted margin
    low_pred[codes] = sign * g["pred_margin"].to_numpy()
    low_known = np.full(len(uniq), np.nan)
    if pin_known and "margin" in g:
        k = g["margin"].notna().to_numpy()
        low_known[codes[k]] = sign[k] * g["margin"].to_numpy()[k]
    fixed = ~np.isnan(low_known)
    feats = _Features(cands, g, sd)
    cur_rank = cands["ap_rank"].to_numpy()
    ranks = np.zeros((n, len(cands)), dtype=np.int16)
    tot = np.zeros(len(cands))
    for i in range(n):
        draw = np.where(fixed, low_known, low_pred + rng.normal(0, sd, len(uniq)))
        X = feats(sign * draw[codes])
        mu, grp = predict_share(m, X, cur_rank)
        u = rng.random(len(mu))
        miss = np.array([m.misses[k][int(v * len(m.misses[k]))] for k, v in zip(grp, u)])
        nxt = np.clip(mu + miss, 0, None) + 1e-9 * rng.random(len(mu))     # ties (no votes) in random order
        if rng.random() < (HOLD if hold is None else hold):
            nxt = _keep_order(nxt, cur_rank + 0.5 * rng.random(len(nxt)) * (cur_rank >= 1),   # tied ranks in random order
                              X[:, FEATURES.index("losses")], _beaten_share(X) >= BIG_WIN)
        r = np.empty(len(nxt), dtype=np.int16)
        r[np.argsort(-nxt)] = np.arange(1, len(nxt) + 1)
        ranks[i] = r
        tot += nxt
    out = cands[["team", "ap_rank", "our_rank", "share"]].copy()
    out["p_top25"], out["p_top10"] = (ranks <= 25).mean(axis=0), (ranks <= 10).mean(axis=0)
    out["p_top5"], out["p_1"] = (ranks <= 5).mean(axis=0), (ranks == 1).mean(axis=0)
    out["p_top2"], out["p_top3"] = (ranks <= 2).mean(axis=0), (ranks <= 3).mean(axis=0)
    out["exp_share"] = tot / n
    out["rank_lo"] = np.percentile(ranks, 10, axis=0)          # 80% interval
    out["rank_med"] = np.median(ranks, axis=0)
    out["rank_hi"] = np.percentile(ranks, 90, axis=0)
    return out.sort_values("exp_share", ascending=False)


REFITS = 40


def refits(rows: pd.DataFrame, cands: pd.DataFrame, g: pd.DataFrame, sd: float, k: int = REFITS, n: int = 1000) -> list[pd.DataFrame]:
    """The projection again from k models, each fitted on past polls redrawn with replacement and
    with HOLD at 0.5, 0.6 or 0.7, which score the same. Their spread is how much our chances
    depend on the polls we happened to learn from. Games use the same draws in every refit, so
    the spread is not simulation noise."""
    rng = np.random.default_rng(0)
    polls = list(rows.groupby(["season", "week"]).indices.values())
    out = []
    for i in range(k):
        pick = np.concatenate([polls[j] for j in rng.integers(0, len(polls), len(polls))])
        out.append(simulate(fit_model(rows.iloc[pick]), cands, g, sd, n=n, pin_known=True, hold=HOLD + (i % 3 - 1) / 10))
    return out


# --- Backtest --------------------------------------------------------------------

def backtest(con: duckdb.DuckDBPyConnection, seasons: list[int], sd: float, n: int = 1000) -> pd.DataFrame:
    """Leave-one-season-out: project each week of a held-out season from a model fit on
    the other seasons, before the week's games. One row per candidate per week, with
    the projection and the real next poll (next_rank 0 = unranked)."""
    rows = training_rows(con, seasons, sd)
    out = []
    for s in seasons:
        m = fit_model(rows[rows["season"] != s])
        prior = ratings.preseason_prior(con, s)
        for (ta, wa, da), (tb, wb, db_) in poll_pairs(con, s):
            a, b = poll_table(con, s, ta, wa), poll_table(con, s, tb, wb)
            try:
                cands, g = week_setup(con, s, a, (da - timedelta(days=1)).date(),
                                      _past_games(con, s, da, db_), prior)
            except ValueError:
                continue
            sim = simulate(m, cands, g, sd, n=n, seed=wb)
            sim["next_rank"] = b["rank"].reindex(sim.index).fillna(0).astype(int)
            sim["season"], sim["week"] = s, wb
            out.append(sim.reset_index(names="team_id"))
    return pd.concat(out, ignore_index=True)


def _bucket(rank: pd.Series) -> pd.Series:
    """Current-rank bucket for the persistence baseline: 1..25 each, then 'votes', then 'none'."""
    return rank.where(rank >= 1, -1).astype(int)


def summarize(p: pd.DataFrame) -> pd.DataFrame:
    """Model vs two baselines, per held-out season and overall.

    - no change: next poll = this poll (probabilities 0 or 1, rank unchanged)
    - persistence: P(top 25 next week | rank this week) and P(#1 | rank) from the
      other seasons, the fair probabilistic baseline
    """
    p = p.copy()
    p["in25"] = ((p["next_rank"] >= 1) & (p["next_rank"] <= 25)).astype(float)
    p["is1"] = (p["next_rank"] == 1).astype(float)
    p["bucket"] = _bucket(p["ap_rank"])
    out = {}
    for s in sorted(p["season"].unique()) + ["all"]:
        g = p if s == "all" else p[p["season"] == s]
        if s == "all":
            base25 = pd.concat([_persist(p[p.season != t], p[p.season == t], "in25") for t in p.season.unique()])
            base1 = pd.concat([_persist(p[p.season != t], p[p.season == t], "is1") for t in p.season.unique()])
        else:
            base25 = _persist(p[p.season != s], g, "in25")
            base1 = _persist(p[p.season != s], g, "is1")
        weeks = g.groupby(["season", "week"]).ngroups
        both = g[(g["next_rank"] >= 1) & (g["ap_rank"] >= 1)]
        hits = sum(len(set(w.nlargest(25, "exp_share").team_id) & set(w[w.in25 > 0].team_id))
                   for _, w in g.groupby(["season", "week"]))
        hits_base = sum(len(set(w[(w.ap_rank >= 1)].team_id) & set(w[w.in25 > 0].team_id))
                        for _, w in g.groupby(["season", "week"]))
        out[s] = {
            "weeks": weeks,
            "top25_hits": hits / weeks, "top25_hits_nochange": hits_base / weeks,
            "brier25": ((g.p_top25 - g.in25) ** 2).mean(),
            "brier25_persist": ((base25.reindex(g.index) - g.in25) ** 2).mean(),
            "brier1_x100": 100 * ((g.p_1 - g.is1) ** 2).mean(),
            "brier1_persist_x100": 100 * ((base1.reindex(g.index) - g.is1) ** 2).mean(),
            "rank_mae": (both.rank_med - both.next_rank).abs().mean(),
            "rank_mae_nochange": (both.ap_rank - both.next_rank).abs().mean(),
            "covered80": ((both.next_rank >= both.rank_lo) & (both.next_rank <= both.rank_hi)).mean(),
        }
    return pd.DataFrame(out).T


def _persist(train: pd.DataFrame, test: pd.DataFrame, col: str) -> pd.Series:
    rate = train.groupby(_bucket(train["ap_rank"]))[col].mean()
    return _bucket(test["ap_rank"]).map(rate).fillna(train[col].mean())


def calibration(p: pd.DataFrame, col: str = "p_top25") -> pd.DataFrame:
    y = ((p["next_rank"] >= 1) & (p["next_rank"] <= 25)) if col == "p_top25" else (p["next_rank"] == 1)
    cut = pd.cut(p[col], [-0.001, 0.05, 0.2, 0.4, 0.6, 0.8, 0.95, 1.0])
    return pd.DataFrame({"pred": p[col], "actual": y.astype(float)}).groupby(cut, observed=True).agg(
        teams=("pred", "size"), predicted=("pred", "mean"), actual=("actual", "mean")).reset_index()


# --- Live projection --------------------------------------------------------------

def upcoming_games(con: duckdb.DuckDBPyConnection, season: int, start: datetime, end: datetime) -> pd.DataFrame:
    """Scheduled games in [start, end) as team-level rows (both teams)."""
    s = con.execute("""SELECT game_id, home_team_id, away_team_id, neutral_site FROM schedule
                       WHERE season = ? AND start_date >= ? AND start_date < ?
                         AND home_team_id IS NOT NULL AND away_team_id IS NOT NULL
                         AND coalesce(status, '') NOT IN ('STATUS_CANCELED', 'STATUS_POSTPONED', 'canceled', 'postponed')""",
                    [season, start, end]).df()
    home = pd.DataFrame({"game_id": s["game_id"], "team_id": s["home_team_id"], "opponent_id": s["away_team_id"],
                         "is_home": True, "neutral_site": s["neutral_site"].fillna(False)})
    away = pd.DataFrame({"game_id": s["game_id"], "team_id": s["away_team_id"], "opponent_id": s["home_team_id"],
                         "is_home": False, "neutral_site": s["neutral_site"].fillna(False)})
    return pd.concat([home, away], ignore_index=True)


def project(con: duckdb.DuckDBPyConnection, season: int, sd: float, now: datetime | None = None,
            train_seasons: list[int] | None = None, n: int = N_SIMS,
            released_before: datetime | None = None, rows: pd.DataFrame | None = None) -> dict | None:
    """Projection of the next AP poll from the latest stored poll and the schedule.

    Already-played games since the latest poll count with their real results;
    games still to come before the next poll are simulated. Returns None without
    a poll this season, and after the last poll before the NCAA tournament (next_poll).

    rows: training_rows of the training seasons, when the caller has them.

    released_before: for replaying a past week, use the last poll dated before this.
    ESPN dates a poll 08:00 UTC, hours before its real release, so `now` alone would
    let a Monday-morning replay see the poll it is meant to project.
    """
    now = now or datetime.utcnow()
    w = con.execute("""SELECT season_type, week, poll_date FROM polls WHERE season = ? AND season_type IN (1, 2)
                         AND poll_date < ? ORDER BY poll_date DESC LIMIT 1""",
                    [season, released_before or datetime.max]).fetchall()
    if not w:
        return None
    ta, wa, da = w[0]
    nxt = next_poll(con, season, da)
    if nxt is None:
        return None
    train = train_seasons or [s for s, in con.execute(
        "SELECT DISTINCT season FROM polls WHERE season < ? ORDER BY season", [season]).fetchall()]
    rows = training_rows(con, train, sd) if rows is None else rows
    m = fit_model(rows)
    poll = poll_table(con, season, ta, wa)
    played = _past_games(con, season, da, min(now, nxt))
    played_ids = set(played["game_id"])
    future = upcoming_games(con, season, max(now, da), nxt)
    future = future[~future["game_id"].isin(played_ids)]
    games = pd.concat([played.drop(columns="margin"), future], ignore_index=True)
    as_of = (da - timedelta(days=1)).date()
    cands, g = week_setup(con, season, poll, as_of, games, f=ratings_at(con, season, as_of))
    # played games: pin the result by giving the simulation no noise on them
    g = g.merge(played[["game_id", "team_id", "margin"]], on=["game_id", "team_id"], how="left")
    sim = simulate(m, cands, g, sd, n, pin_known=True)
    return {"poll_week": int(wa), "poll_date": da, "next_poll": nxt, "model": m, "sim": sim, "games": g, "cands": cands, "rows": rows, "sd": sd,
            "train_seasons": train, "train_rows": int(m.n)}
