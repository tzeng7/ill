"""Short reasons behind each listed futures value, written from the data at every site build.

A poll reason gives the team's week, who lost around the cutoff, and how often past teams in the
same spot did what the contract needs. A conference reason gives the rating gap and schedule.
The past counts are context, not a check on our chance: they use only rank, results and ranked wins.
In a backtest of 2022-26, simpler counts (no ranked wins) were further off than our chance in every
season when the two differed by over 10 points.
"""

from dataclasses import dataclass, field
from datetime import date, datetime, timedelta

import duckdb
import pandas as pd

from . import pollproj

SMALL = 20           # call fewer past cases than this a small sample
MIN_CASES = 15       # widen the ranks compared until there are this many past cases
FEWEST = 10          # say nothing about the past with fewer
RIVALS = 5


# --- AP poll ------------------------------------------------------------------------

def _beat_ranked(poll: pd.DataFrame, g: pd.DataFrame) -> pd.Series:
    """By team_id: did it win a game against a team ranked in this poll."""
    return (g["opponent_id"].isin(poll.index[poll["rank"] > 0]) & (g["margin"] > 0)).groupby(g["team_id"]).any()


def past_weeks(con: duckdb.DuckDBPyConnection, season: int) -> pd.DataFrame:
    """Ranked teams of earlier seasons, one row per poll: week, rank, wins, losses and whether it
    beat a ranked team before the next poll, and the next rank (99 = unranked). The preseason poll is left out: it is not based on games."""
    out = []
    for s, in con.execute("SELECT DISTINCT season FROM polls WHERE season < ? ORDER BY 1", [season]).fetchall():
        for (ta, wa, da), (tb, wb, db_) in pollproj.poll_pairs(con, s)[1:]:
            a = pollproj.poll_table(con, s, ta, wa)
            nxt = pollproj.poll_table(con, s, tb, wb)["rank"]
            g = pollproj._past_games(con, s, da, db_)
            a = a[a["rank"] > 0]
            r = nxt.reindex(a.index)
            out.append(pd.DataFrame({
                "week": f"{s}-{ta}-{wa}", "rank": a["rank"].astype(int),
                "wins": (g["margin"] > 0).groupby(g["team_id"]).sum().reindex(a.index).fillna(0),
                "losses": (g["margin"] < 0).groupby(g["team_id"]).sum().reindex(a.index).fillna(0),
                "strong": _beat_ranked(a, g).reindex(a.index, fill_value=False), "next": r.where(r > 0, 99).fillna(99)}))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


@dataclass
class Week:
    """The current poll and what its teams have done since."""
    table: pd.DataFrame                                  # by team_id: rank, points, wins, losses, strong
    games: dict[int, list[str]]                          # "beat X by 32", oldest first
    left: dict[int, list[str]]                           # opponents still to play before the next poll
    names: dict[int, str]
    past: pd.DataFrame = field(default_factory=pd.DataFrame)


def this_week(con: duckdb.DuckDBPyConnection, season: int, target: date, now: datetime,
              names: dict[int, str]) -> Week | None:
    """`now` is when the prices were stored, so a reason never uses a result our chance did not."""
    end = datetime.combine(target, datetime.min.time()) + timedelta(hours=8)          # how polls are dated
    w = con.execute("""SELECT season_type, week, poll_date FROM polls WHERE season = ? AND season_type IN (1, 2)
                         AND poll_date < ? ORDER BY poll_date DESC LIMIT 1""", [season, end]).fetchone()
    if not w:
        return None
    t = pollproj.poll_table(con, season, w[0], w[1])
    g = pollproj._past_games(con, season, w[2], min(now, end)).sort_values("game_id")
    up = pollproj.upcoming_games(con, season, max(now, w[2]), end)
    up = up[~up["game_id"].isin(g["game_id"])]
    name = lambda i: names.get(int(i), "a non-Division I team")
    games, left = {}, {}
    for x in g.itertuples():
        verb = "beat" if x.margin > 0 else "lost to"
        games.setdefault(int(x.team_id), []).append(f"{verb} {name(x.opponent_id)} by {abs(int(x.margin))}")
    for x in up.itertuples():
        left.setdefault(int(x.team_id), []).append(name(x.opponent_id))
    t["wins"] = (g["margin"] > 0).groupby(g["team_id"]).sum().reindex(t.index).fillna(0)
    t["losses"] = (g["margin"] < 0).groupby(g["team_id"]).sum().reindex(t.index).fillna(0)
    t["strong"] = _beat_ranked(t, g).reindex(t.index, fill_value=False)
    return Week(t, games, left, names, past_weeks(con, season))


def _join(x: list[str]) -> str:
    return x[0] if len(x) == 1 else ", ".join(x[:-1]) + " and " + x[-1]


def _same_result(d: pd.DataFrame, wins: float, losses: float) -> tuple[pd.Series, str]:
    if losses == 0:
        return d["losses"] == 0, "that did not lose"
    n, words = (d["losses"] == 1, "once") if losses == 1 else (d["losses"] > 1, "twice or more")
    if wins == 0:
        return n & (d["wins"] == 0), f"that lost {words} and won none"
    return n & (d["wins"] > 0), f"that lost {words} and won at least once"


def _passed(past: pd.DataFrame, upper: int, lower: int, strong_u: bool, strong_l: bool) -> tuple[int, int, int, int]:
    """How often a team moved ahead of one the same number of places above it when neither lost and
    each had, or had not, beaten a ranked team as here. Starts at these ranks and widens until there
    are MIN_CASES. Returns times, chances, and the range of the upper team's rank."""
    d = past[past["losses"] == 0]
    j = d[d["strong"] == strong_u].merge(d[d["strong"] == strong_l], on="week", suffixes=("_u", "_l"))
    j = j[j["rank_l"] - j["rank_u"] == lower - upper]
    for w in range(4):
        lo, hi = max(upper - w, 1), upper + w
        x = j[j["rank_u"].between(lo, hi)]
        if len(x) >= MIN_CASES:
            break
    return int((x["next_l"] < x["next_u"]).sum()), len(x), lo, hi


def _record(past: pd.DataFrame, rank: int, lo: int, hi: int, wins: float, losses: float, hit) -> tuple[int, int, str]:
    """Past teams at about this rank (kept within lo..hi) with the same kind of week: hits, cases, who."""
    same, words = _same_result(past, wins, losses)
    for w in range(4):
        a, b = max(rank - w, lo), min(rank + w, hi)
        d = past[same & past["rank"].between(a, b)]
        if len(d) >= MIN_CASES:
            break
    return int(hit(d["next"]).sum()), len(d), (f"No. {a} teams" if a == b else f"No. {a}–{b} teams") + f" {words}"


def _history(w: Week, team: int, kind: str, n: int) -> str | None:
    """How often past teams in the same spot did what the contract needs, as a sentence."""
    t, past = w.table, w.past
    r = int(t["rank"].get(team, 0))
    if past.empty or not r or team in w.left:
        return None
    me, quiet = t.loc[team], lambda i: t.loc[i, "losses"] == 0 and i not in w.left
    at = lambda k: next(iter(t.index[t["rank"] == k]), None)
    top = t.index[t["rank"].between(1, n)]
    pair = None
    if me["losses"] == 0:
        if r > n and at(n) is not None and all(quiet(i) for i in top):
            pair = (n, r)
        elif r == n and at(n + 1) is not None and n < 25 and all(quiet(i) for i in [*top, at(n + 1)]):
            pair = (n, n + 1)
        elif kind == "rank" and r == n - 1 and at(n) is not None and quiet(at(n)):
            pair = (r, n)                              # it reaches No. n when No. n passes it
    if pair:
        up, low = (team if k == r else at(k) for k in pair)
        su, sl = bool(t.loc[up, "strong"]), bool(t.loc[low, "strong"])
        hits, cases, lo, hi = _passed(past, *pair, su, sl)
        gap = pair[1] - pair[0]
        who = (f"No. {pair[0]} and No. {pair[1]}" if lo == hi else
               f"teams {gap} {'place' if gap == 1 else 'places'} apart, the higher at No. {lo}–{hi},")
        beat = {(False, False): "neither beat a ranked team", (True, True): "both beat a ranked team",
                (True, False): "only the higher team beat a ranked team", (False, True): "only the lower team beat a ranked team"}[su, sl]
        said = f"when {who} both avoided a loss and {beat}, the lower team moved ahead {hits} of {cases} times"
    else:
        goal = f"in the top {n}" if kind == "top" else f"at No. {n}"
        inside = r <= n if kind == "top" else r == n
        if not inside and me["losses"] == 0:                    # who lost ahead of it matters, so no plain rate
            return None
        lo, hi = (1, n) if inside and kind == "top" else (n + 1, 25) if kind == "top" else (r, r)
        hits, cases, who = _record(past, r, lo, hi, me["wins"], me["losses"],
                                   (lambda x: x <= n) if kind == "top" else (lambda x: x == n))
        said = f"{who} {'stayed' if inside else 'ended'} {goal} {hits} of {cases} times"
    return f"In past seasons, {said}{', a small sample' if cases < SMALL else ''}." if cases >= FEWEST else None


def _needs(name: str, r: int, n: int, side: str) -> str:
    """What an exact-rank contract needs, from the team's current rank (0 = unranked)."""
    spot = "No. 1" if n == 1 else f"exactly No. {n}"
    move = (f"stays at No. {n}" if r == n else f"jumps from unranked to {spot}" if not r else
            f"{'drops' if r < n else 'climbs'} from No. {r} to {spot}")
    return f"A {side} bet wins {'only if' if side == 'Yes' else 'unless'} {name} {move}."


def poll_reason(w: Week, team: int, kind: str, n: int, side: str) -> str:
    t = w.table
    r, pts = (int(t.loc[team, "rank"]), int(t.loc[team, "points"])) if team in t.index else (0, 0)
    out = [_needs(w.names.get(team, "the team"), r, n, side) if kind == "rank" else
           f"Ranked No. {r}." if r else f"Unranked, with {pts} points in the last poll." if pts else "Got no votes in the last poll."]
    done = w.games.get(team)
    out.append(f"Since the last poll it {_join(done)}." if done else "It has not played since the last poll.")
    if team in w.left:
        out.append(f"Still to play before the next poll: {_join(w.left[team])}.")
    if kind == "top":
        top = t[t["rank"].between(1, n) & (t.index != team)].sort_values("rank")
        lost, other = [w.names.get(int(i), "?") for i in top.index[top["losses"] > 0]], "other " if 0 < r <= n else ""
        out.append(f"No {other}team in the top {n} has lost." if not lost else
                   f"{len(lost)} {other}teams in the top {n} have lost." if len(lost) > 3 else
                   f"{_join(lost)}, {'also ' if r and t.loc[team, 'losses'] else ''}in the top {n}, lost.")
    elif r != n:
        for i in t.index[t["rank"] == n]:
            out.append(f"{w.names.get(int(i), '?')}, at No. {n}, {'lost' if t.loc[i, 'losses'] else 'has not lost'}.")
    if not r and n == 25 and (t["rank"] == 25).any():
        out.append(f"No. 25 had {int(t.loc[t['rank'] == 25, 'points'].iloc[0])} points.")
    # The points gap across the cutoff, for the teams next to it.
    if r in (n, n + 1):
        other = t.index[t["rank"] == (n + 1 if r == n else n)]
        if len(other):
            gap = pts - int(t.loc[other[0], "points"])
            out.append(f"It is {abs(gap)} points {'ahead of' if gap > 0 else 'behind'} {w.names.get(int(other[0]), '?')}, No. {n + 1 if r == n else n}.")
    h = _history(w, team, kind, n)
    return " ".join(out + [h] if h else out)


def later_reason(w: Week, team: int, ahead: int, side: str, lo: float, hi: float) -> str:
    """A poll 2 to 4 weeks out: where the team stands now, and how far apart our two methods are."""
    t = w.table
    r, pts = (int(t.loc[team, "rank"]), int(t.loc[team, "points"])) if team in t.index else (0, 0)
    out = [f"Unproven. Ranked No. {r} now." if r else f"Unproven. Unranked now, with {pts} points in the last poll." if pts else
           "Unproven. Got no votes in the last poll."]
    if w.games.get(team):
        out.append(f"Since then it {_join(w.games[team])}.")
    a, b = (lo, hi) if side == "Yes" else (1 - hi, 1 - lo)
    fmt = lambda p: "under 1%" if p < 0.005 else "over 99%" if p > 0.995 else f"{p:.0%}"
    more = {1: "One more poll comes", 2: "Two more polls come", 3: "Three more polls come"}[ahead - 1]
    out.append(f"{more} out before this one. " + (f"Both of our methods put {side} at {fmt(a)}." if fmt(a) == fmt(b) else
               f"Our two methods put {side} at {fmt(a)} and {fmt(b)}."))
    return " ".join(out)


# --- Conference races -----------------------------------------------------------------

def conf_reason(st, games: pd.DataFrame, team: int, kind: str, side: str, lo: float, hi: float, price: float) -> str:
    """st: futures.Strengths. games: the conference's games left, home_team_id and away_team_id."""
    s = pd.Series(st.versions["blend"], index=st.teams).sort_values(ascending=False)
    names, place = dict(zip(st.teams, st.names)), int((s > s[team]).sum()) + 1
    if place == 1:
        out = [f"Our best-rated team in the conference, {s.iloc[0] - s.iloc[1]:.1f} points per game better than {names[s.index[1]]}, the next best."]
    else:
        out = [f"No. {place} of {len(s)} in our ratings, {s.iloc[0] - s[team]:.1f} points per game behind {names[s.index[0]]}, the best."]
    if kind == "reg":
        rivals = [i for i in s.index if i != team][:RIVALS]
        home = int(((games["home_team_id"] == team) & games["away_team_id"].isin(rivals)).sum())
        away = int(((games["away_team_id"] == team) & games["home_team_id"].isin(rivals)).sum())
        if home + away:
            out.append(f"Against the {RIVALS} best other teams it has {home} left at home and {away} away.")
    worst = lo if side == "Yes" else 1 - hi
    fmt = lambda p: "under 1%" if p < 0.005 else "over 99%" if p > 0.995 else f"{p:.0%}"
    out.append(f"The least favorable of our ratings puts {side} at {fmt(worst)}, against a price of {price * 100:.0f}¢.")
    return " ".join(out)
