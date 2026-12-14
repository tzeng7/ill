"""Opponent-adjusted team profiles: strengths, weaknesses, and style.

Each stat is fit with the same additive ridge model as the ratings, one
observation per team per game, with the row's team on offense:

    stat (offense's rate in that game) = mu + O[offense] + D[defense] + h * site

    weights  = the stat's denominator (FGA for eFG%, possessions for TO%, ...)
    penalty  = STAT_LAMBDA_GAMES average games of weight, toward average

    adjusted offense value = mu + O[team]   what the team does vs an average D1 defense
    adjusted defense value = mu + D[team]   what an average D1 offense does vs the team

Raw season numbers are kept next to the adjusted ones. In a matchup, the
expected rate for A's offense vs B's defense is mu + O[A] + D[B] (neutral site).

Percentiles are across all D1 teams. For stats with a good direction, 100 is
best for that side (e.g. lowest turnover rate on offense, highest forced on
defense). For style stats (no good direction), 100 is the most of the stat.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import duckdb
import numpy as np
import pandas as pd

from . import ratings


@dataclass(frozen=True)
class Stat:
    key: str
    label: str
    num: str              # SQL over d1_team_games columns, row team on offense
    den: str
    higher_good: bool | None   # for the offense; None = style stat


STATS = [
    Stat("efg",       "Effective FG%",          "fgm + 0.5 * fg3m", "fga",             True),
    Stat("tov_pct",   "Turnover rate",          "tov",              "poss",            False),
    Stat("orb_pct",   "Offensive rebound rate", "oreb",             "oreb + opp_dreb", True),
    Stat("ft_rate",   "Free throw rate (FTA/FGA)", "fta",           "fga",             True),
    Stat("fg3_pct",   "3-point %",              "fg3m",             "fg3a",            True),
    Stat("fg2_pct",   "2-point %",              "fgm - fg3m",       "fga - fg3a",      True),
    Stat("stl_rate",  "Steal rate (poss. ending in a steal)", "opp_stl", "poss",       False),
    Stat("blk_rate",  "Block rate (2PA blocked)", "opp_blk",        "fga - fg3a",      False),
    Stat("fg3a_rate", "3-point attempt rate",   "fg3a",             "fga",             None),
    Stat("ast_rate",  "Assisted share of FGs",  "ast",              "fgm",             None),
]
BY_KEY = {s.key: s for s in STATS}

# Ridge penalty, in units of "average games of weight", toward average.
# Checked out of sample (fit Dec 15 / Feb 1, 2023-2026, predict each game's
# rates over the next 30 days, 20,754 team-games): mean error change vs raw
# season numbers was -4.0% at 1, -6.9% at 4, -7.4% at 8, -6.2% at 16.
STAT_LAMBDA_GAMES = 8.0

STRENGTH_PCT = 80     # percentile at or above which a stat counts as a strength
WEAKNESS_PCT = 20


def _fit_stat(df: pd.DataFrame, teams: np.ndarray, s: Stat) -> tuple[float, np.ndarray, np.ndarray]:
    num, den = df[f"n_{s.key}"].to_numpy(), df[f"d_{s.key}"].to_numpy()
    ok = den > 0
    g = df[ok]
    y, w = num[ok] / den[ok], den[ok]
    idx = {t: i for i, t in enumerate(teams)}
    n, k = len(g), len(teams)
    X = np.zeros((n, 2 + 2 * k))
    rows = np.arange(n)
    X[:, 0] = 1.0
    X[:, 1] = np.where(g["neutral_site"], 0.0, np.where(g["is_home"], 1.0, -1.0))
    X[rows, 2 + g["team_id"].map(idx).to_numpy()] = 1.0
    X[rows, 2 + k + g["opponent_id"].map(idx).to_numpy()] = 1.0
    lam = STAT_LAMBDA_GAMES * w.mean()
    b = ratings._ridge(X, y, w, np.r_[0.0, 0.0, np.full(2 * k, lam)])
    mu, O, D = b[0], b[2:2 + k], b[2 + k:]
    return mu + O.mean() + D.mean(), O - O.mean(), D - D.mean()


def _pctile(x: pd.Series, higher_good: bool | None) -> pd.Series:
    return 100 * x.rank(pct=True, ascending=True if higher_good is None else higher_good)


def adjusted(con: duckdb.DuckDBPyConnection, season: int, as_of: date) -> tuple[pd.DataFrame, dict]:
    """All D1 teams' adjusted stats through as_of.

    Returns (table indexed by team_id, mu per stat). Columns per stat key:
    {key}_off, {key}_def (adjusted), {key}_off_raw, {key}_def_raw,
    {key}_off_pct, {key}_def_pct. Plus ft_pct (raw only: free throws are
    the shooter's alone) and games.
    """
    cols = ", ".join(f"({s.num}) AS n_{s.key}, ({s.den}) AS d_{s.key}" for s in STATS)
    df = con.execute(f"""
        SELECT team_id, opponent_id, is_home, neutral_site, ftm, fta, {cols}
        FROM d1_team_games WHERE season = ? AND start_date::DATE <= ?
    """, [season, as_of]).df()
    if df.empty:
        raise ValueError(f"no D1 games stored for season {season} through {as_of}")
    teams = np.unique(np.r_[df["team_id"].to_numpy(), df["opponent_id"].to_numpy()])
    out = pd.DataFrame(index=pd.Index(teams, name="team_id"))
    mus = {}
    off_sum = df.groupby("team_id").sum(numeric_only=True)
    def_sum = df.groupby("opponent_id").sum(numeric_only=True)
    for s in STATS:
        mu, O, D = _fit_stat(df, teams, s)
        mus[s.key] = mu
        out[f"{s.key}_off"] = mu + O
        out[f"{s.key}_def"] = mu + D
        out[f"{s.key}_off_raw"] = off_sum[f"n_{s.key}"] / off_sum[f"d_{s.key}"].replace(0, np.nan)
        out[f"{s.key}_def_raw"] = def_sum[f"n_{s.key}"] / def_sum[f"d_{s.key}"].replace(0, np.nan)
        hg = s.higher_good
        out[f"{s.key}_off_pct"] = _pctile(out[f"{s.key}_off"], hg)
        out[f"{s.key}_def_pct"] = _pctile(out[f"{s.key}_def"], None if hg is None else not hg)
    out["ft_pct"] = off_sum["ftm"] / off_sum["fta"].replace(0, np.nan)
    out["ft_pct_pct"] = _pctile(out["ft_pct"], True)
    out["games"] = df.groupby("team_id").size()
    return out, mus


def _p(x) -> int:
    """Whole-number percentile, 1-100 (the lowest team is 1st, never 0th)."""
    return max(1, int(round(float(x))))


def _kind(pct: float, higher_good: bool | None) -> str:
    if higher_good is None:
        return "style"
    if pct >= STRENGTH_PCT:
        return "strength"
    if pct <= WEAKNESS_PCT:
        return "weakness"
    return "neutral"


def team_profile(con: duckdb.DuckDBPyConnection, season: int, as_of: date, team_id: int,
                 table: pd.DataFrame | None = None) -> dict:
    """One team's profile as plain data (JSON-ready)."""
    if table is None:
        table, _ = adjusted(con, season, as_of)
    r = con.execute("""SELECT team, conference, rank, games, adj_o, adj_d, adj_em, adj_t
                       FROM ratings WHERE season = ? AND as_of = ? AND team_id = ?""",
                    [season, as_of, team_id]).fetchall()
    if not r:
        raise LookupError(f"no stored rating for team {team_id} as of {as_of}")
    team, conf, rank, games, adj_o, adj_d, adj_em, adj_t = r[0]
    allr = con.execute("SELECT team_id, adj_o, adj_d, adj_t FROM ratings WHERE season = ? AND as_of = ?",
                       [season, as_of]).df().set_index("team_id")
    sched = con.execute("""
        SELECT count(*) AS g, sum((t.pts > t.opp_pts)::INT) AS w, avg(r.adj_em) AS sos,
               sum((r.rank <= 50)::INT) AS top50_g,
               sum((r.rank <= 50 AND t.pts > t.opp_pts)::INT) AS top50_w
        FROM d1_team_games t JOIN ratings r
          ON r.season = t.season AND r.as_of = ? AND r.team_id = t.opponent_id
        WHERE t.season = ? AND t.team_id = ? AND t.start_date::DATE <= ?
    """, [as_of, season, team_id, as_of]).fetchall()[0]
    t = table.loc[team_id]
    stats = []
    for s in STATS:
        for side in ("off", "def"):
            hg = s.higher_good if side == "off" or s.higher_good is None else not s.higher_good
            pct = float(t[f"{s.key}_{side}_pct"])
            stats.append({"key": s.key, "label": s.label, "side": "offense" if side == "off" else "defense",
                          "adjusted": round(float(t[f"{s.key}_{side}"]), 4),
                          "raw": round(float(t[f"{s.key}_{side}_raw"]), 4),
                          "pctile": _p(pct), "kind": _kind(pct, hg)})
    stats.append({"key": "ft_pct", "label": "Free throw %", "side": "offense", "adjusted": None,
                  "raw": round(float(t["ft_pct"]), 4), "pctile": _p(t["ft_pct_pct"]),
                  "kind": _kind(float(t["ft_pct_pct"]), True)})
    rated = lambda col, hg: _p(_pctile(allr[col], hg)[team_id])
    good = [x for x in stats if x["kind"] == "strength"]
    bad = [x for x in stats if x["kind"] == "weakness"]
    return {
        "team": team, "team_id": int(team_id), "conference": conf, "season": season,
        "as_of": str(as_of),
        "record_vs_d1": f"{sched[1]}-{sched[0] - sched[1]}", "games_vs_d1": int(sched[0]),
        "vs_top50": f"{sched[4]}-{sched[3] - sched[4]}",
        "schedule_strength": round(float(sched[2]), 1),   # mean opponent adj_em
        "rating": {"rank": rank, "adj_em": round(adj_em, 1),
                   "adj_o": round(adj_o, 1), "adj_o_pctile": rated("adj_o", True),
                   "adj_d": round(adj_d, 1), "adj_d_pctile": rated("adj_d", False),
                   "adj_t": round(adj_t, 1), "adj_t_pctile": rated("adj_t", None)},
        "stats": stats,
        "strengths": sorted(good, key=lambda x: -x["pctile"]),
        "weaknesses": sorted(bad, key=lambda x: x["pctile"]),
    }


def head_to_head(table: pd.DataFrame, mus: dict, a: int, b: int) -> list[dict]:
    """Each stat with A on offense vs B on defense, and the reverse.

    expected = mu + O[off] + D[def]: the additive model's rate for this matchup
    at a neutral site.
    """
    rows = []
    for off, dfn in ((a, b), (b, a)):
        o, d = table.loc[off], table.loc[dfn]
        for s in STATS:
            exp = o[f"{s.key}_off"] + d[f"{s.key}_def"] - mus[s.key]
            rows.append({"offense_team_id": int(off), "defense_team_id": int(dfn),
                         "key": s.key, "label": s.label, "style": s.higher_good is None,
                         "off_pctile": _p(o[f"{s.key}_off_pct"]),
                         "def_pctile": _p(d[f"{s.key}_def_pct"]),
                         "off_adjusted": round(float(o[f"{s.key}_off"]), 4),
                         "def_adjusted": round(float(d[f"{s.key}_def"]), 4),
                         "d1_average": round(float(mus[s.key]), 4),
                         "expected": round(float(exp), 4)})
    return rows
