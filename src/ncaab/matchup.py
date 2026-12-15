"""Project a game between two teams from stored ratings, and flag style clashes.

Prediction (additive, matching the models fitted in ratings.py):

    possessions = adj_t[A] + adj_t[B] - avg_tempo
    A pts/100   = adj_o[A] + adj_d[B] - avg_eff + hca * site_A
    B pts/100   = adj_o[B] + adj_d[A] - avg_eff - hca * site_A
    A points    = A pts/100 * possessions / 100
    win prob A  = Phi(margin / MARGIN_SD)

    site_A = +1 if A is home, -1 if A is away, 0 at a neutral site (all of March).
"""

from __future__ import annotations

import difflib
import math
import re
from dataclasses import dataclass, field
from datetime import date

import duckdb
import pandas as pd

# SD of (actual margin - predicted margin), measured out of sample: ratings fit
# through Feb 1, predicting every later D1 game, seasons 2022-2026
# (10,252 games): 11.26. Per season 11.0-11.5. Slope of actual on predicted
# margin was 0.96, so predictions are not systematically too timid.
from . import settings as _settings

MARGIN_SD = _settings.load("men").margin_sd   # log-loss-optimal on the regular-season holdout; settings.json


@dataclass
class Side:
    team_id: int
    team: str
    conference: str | None
    rank: int
    adj_o: float
    adj_d: float
    adj_em: float
    adj_t: float
    pts: float = 0.0
    eff: float = 0.0
    win_prob: float = 0.0


@dataclass
class Matchup:
    season: int
    as_of: date
    site: str                     # "neutral", or the home team's name
    possessions: float
    a: Side
    b: Side
    margin: float                 # a.pts - b.pts
    factors: pd.DataFrame = field(default_factory=pd.DataFrame)
    flags: list[str] = field(default_factory=list)
    game: dict | None = None      # the scheduled game this projection is for (schedule.py)


def _phi(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def latest_as_of(con: duckdb.DuckDBPyConnection, season: int) -> date:
    v = con.execute("SELECT max(as_of) FROM rating_fits WHERE season = ?", [season]).fetchall()[0][0]
    if v is None:
        raise LookupError(f"no ratings stored for season {season}; run `ncaab ratings` first")
    return v


def _norm(name: str) -> str:
    """Lowercase, drop punctuation: "St. John's" -> "st johns"."""
    return " ".join(re.sub(r"[^a-z0-9 ]", "", name.lower().replace("&", " and ")).split())


def find_team(con: duckdb.DuckDBPyConnection, season: int, as_of: date, name: str) -> int:
    """Resolve a team name: exact, then unique prefix/substring, then close spelling.

    Matching ignores case and punctuation.
    """
    teams = con.execute("SELECT team_id, team FROM ratings WHERE season = ? AND as_of = ?",
                        [season, as_of]).fetchall()
    by_norm = {_norm(t): (tid, t) for tid, t in teams}
    key = _norm(name)
    if key in by_norm:
        return by_norm[key][0]
    for test in (lambda t: t.startswith(key), lambda t: key in t):
        hits = [t for t in by_norm if test(t)]
        if len(hits) == 1:
            return by_norm[hits[0]][0]
        if len(hits) > 1:
            names = ", ".join(sorted(by_norm[h][1] for h in hits)[:8])
            raise LookupError(f"'{name}' matches several teams: {names}")
    close = difflib.get_close_matches(key, by_norm, n=3, cutoff=0.6)
    hint = f" Did you mean: {', '.join(by_norm[c][1] for c in close)}?" if close else ""
    raise LookupError(f"no team named '{name}' in season {season}.{hint}")


def _side(con, season, as_of, team_id) -> Side:
    r = con.execute("""SELECT team_id, team, conference, rank, adj_o, adj_d, adj_em, adj_t
                       FROM ratings WHERE season = ? AND as_of = ? AND team_id = ?""",
                    [season, as_of, team_id]).fetchall()[0]
    return Side(*r)


def predict(a: Side, b: Side, avg_eff: float, avg_tempo: float, hca: float,
            site_a: int, margin_sd: float = MARGIN_SD) -> tuple[float, float]:
    """Fill a/b points, efficiency, and win probability. Returns (possessions, margin)."""
    poss = a.adj_t + b.adj_t - avg_tempo
    a.eff = a.adj_o + b.adj_d - avg_eff + hca * site_a
    b.eff = b.adj_o + a.adj_d - avg_eff - hca * site_a
    a.pts, b.pts = a.eff * poss / 100, b.eff * poss / 100
    margin = a.pts - b.pts
    a.win_prob = _phi(margin / margin_sd)
    b.win_prob = 1.0 - a.win_prob
    return poss, margin


# --- Style clashes -----------------------------------------------------------

# (label, offense column, defense column, True if a higher offense value is good)
# Defense columns are what opponents did against the team, so for the defense a
# lower value is good except for turnovers forced.
FACTORS = [
    ("Shooting (eFG%)",      "efg",     "def_efg",     True),
    ("Turnovers (TO%)",      "tov_pct", "def_tov_pct", False),
    ("Off. rebounding (OR%)", "orb_pct", "def_orb_pct", True),
    ("Free throws (FTA/FGA)", "ft_rate", "def_ft_rate", True),
]


def _profiles(con, season: int, as_of: date) -> pd.DataFrame:
    """Opponent-adjusted profiles (profile.py) under the column names style_report uses.

    Percentiles: 100 = best in D1 for that side; style columns: 100 = most.
    """
    from . import profile
    t, _ = profile.adjusted(con, season, as_of)
    p = pd.DataFrame(index=t.index)
    for key in ("efg", "tov_pct", "orb_pct", "ft_rate", "fg3a_rate", "fg3_pct"):
        p[key], p[f"{key}_pctile"] = t[f"{key}_off"], t[f"{key}_off_pct"]
        p[f"def_{key}"], p[f"def_{key}_pctile"] = t[f"{key}_def"], t[f"{key}_def_pct"]
    return p


def _ord(x: float) -> str:
    """68 -> '68th', 91 -> '91st', 12 -> '12th'."""
    n = int(round(x))
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def _classify(off_pct: float, def_pct: float) -> str:
    if off_pct >= 75 and def_pct >= 75:
        return "strength vs strength"
    if off_pct <= 25 and def_pct <= 25:
        return "weakness vs weakness"
    if off_pct - def_pct >= 30:
        return "offense edge"
    if def_pct - off_pct >= 30:
        return "defense edge"
    return "even"


def style_report(con, season: int, as_of: date, a: Side, b: Side) -> tuple[pd.DataFrame, list[str]]:
    prof = _profiles(con, season, as_of)
    rows, flags = [], []
    for off_side, def_side in ((a, b), (b, a)):
        o, d = prof.loc[off_side.team_id], prof.loc[def_side.team_id]
        for label, off, dfn, _ in FACTORS:
            op, dp = o[f"{off}_pctile"], d[f"{dfn}_pctile"]
            verdict = _classify(op, dp)
            rows.append({"offense": off_side.team, "factor": label,
                         "off_value": o[off], "off_pctile": op,
                         "def_value": d[dfn], "def_pctile": dp, "verdict": verdict})
            if verdict == "offense edge":
                flags.append(f"{off_side.team} offense has the edge in {label.split(' (')[0].lower()} "
                             f"({_ord(op)} pct vs {def_side.team} defense {_ord(dp)})")
            elif verdict == "defense edge":
                flags.append(f"{def_side.team} defense has the edge in {label.split(' (')[0].lower()} "
                             f"({_ord(dp)} pct vs {off_side.team} offense {_ord(op)})")
            elif verdict == "strength vs strength":
                flags.append(f"Key battle, {label.split(' (')[0].lower()}: {off_side.team} offense "
                             f"({_ord(op)}) vs {def_side.team} defense ({_ord(dp)})")

        # Three-point reliance vs a defense that takes the three away (or gives it up).
        o3, d3 = o["fg3a_rate_pctile"], d["def_fg3a_rate_pctile"]
        if o3 >= 75 and d3 <= 25:
            flags.append(f"{off_side.team} lives on threes ({_ord(o3)} pct in 3PA rate); "
                         f"{def_side.team} allows few ({_ord(d3)} pct in 3PA rate allowed)")
        elif o3 >= 75 and d3 >= 75:
            flags.append(f"{off_side.team} shoots lots of threes and {def_side.team} allows them: "
                         f"high-variance game")

    # Pace clash.
    if abs(a.adj_t - b.adj_t) >= 4:
        fast, slow = (a, b) if a.adj_t > b.adj_t else (b, a)
        flags.append(f"Pace clash: {fast.team} plays fast ({fast.adj_t:.1f}), "
                     f"{slow.team} slow ({slow.adj_t:.1f})")
    return pd.DataFrame(rows), flags


def matchup(con: duckdb.DuckDBPyConnection, team_a: str, team_b: str, season: int,
            home: str | None = None, as_of: date | None = None,
            margin_sd: float = MARGIN_SD) -> Matchup:
    """home: None for a neutral site, or "a" / "b" for the home team."""
    as_of = as_of or latest_as_of(con, season)
    fit = con.execute("SELECT avg_eff, avg_tempo, hca FROM rating_fits WHERE season = ? AND as_of = ?",
                      [season, as_of]).fetchall()
    if not fit:
        raise LookupError(f"no ratings stored for season {season} as of {as_of}")
    avg_eff, avg_tempo, hca = fit[0]

    a = _side(con, season, as_of, find_team(con, season, as_of, team_a))
    b = _side(con, season, as_of, find_team(con, season, as_of, team_b))
    if a.team_id == b.team_id:
        raise ValueError("pick two different teams")
    site_a = {None: 0, "a": 1, "b": -1}[home]
    poss, margin = predict(a, b, avg_eff, avg_tempo, hca, site_a, margin_sd)
    factors, flags = style_report(con, season, as_of, a, b)
    site = "neutral" if home is None else (a.team if home == "a" else b.team)
    return Matchup(season, as_of, site, poss, a, b, margin, factors, flags)


def format_report(m: Matchup) -> str:
    a, b = m.a, m.b
    fav, dog = (a, b) if m.margin >= 0 else (b, a)
    where = "neutral site" if m.site == "neutral" else f"at {m.site}"
    lines = [f"{a.team} vs {b.team}, {where} (ratings through {m.as_of})"]
    if m.game:
        from .schedule import describe
        lines.append(f"  Next meeting: {describe(m.game)}")
    lines += [
        "",
        f"  Projected: {a.team} {a.pts:.0f}, {b.team} {b.pts:.0f} in {m.possessions:.0f} possessions",
        f"  {fav.team} by {abs(m.margin):.1f}, win probability {fav.win_prob:.0%} "
        f"({dog.team} {dog.win_prob:.0%})",
        "",
        f"  {'':18}{'rank':>5}{'adj_em':>8}{'adj_o':>7}{'adj_d':>7}{'adj_t':>7}",
    ]
    for s in (a, b):
        lines.append(f"  {s.team[:18]:18}{s.rank:>5}{s.adj_em:>+8.1f}{s.adj_o:>7.1f}"
                     f"{s.adj_d:>7.1f}{s.adj_t:>7.1f}")
    lines += ["", "  Four Factors (D1 percentile, 100 = best for that side):"]
    for off_team in (a.team, b.team):
        def_team = b.team if off_team == a.team else a.team
        lines.append(f"    {off_team} offense vs {def_team} defense")
        for _, r in m.factors[m.factors["offense"] == off_team].iterrows():
            lines.append(f"      {r['factor']:24}{r['off_value']:>7.3f} ({r['off_pctile']:>3.0f})"
                         f"  vs {r['def_value']:>7.3f} ({r['def_pctile']:>3.0f})   {r['verdict']}")
    lines += ["", "  Style flags:"]
    lines += [f"    - {f}" for f in m.flags] or ["    (none)"]
    lines += ["", "  Four Factors are adjusted for opponents: what each side does against an average D1 team."]
    return "\n".join(lines)


def matchup_data(con: duckdb.DuckDBPyConnection, m: Matchup) -> dict:
    """Everything about a matchup as plain data (JSON-ready), for tools and the scout skill."""
    from . import profile
    table, mus = profile.adjusted(con, m.season, m.as_of)
    side = lambda s: {"team": s.team, "rank": s.rank, "projected_pts": round(s.pts, 1),
                      "projected_pts_per_100": round(s.eff, 1), "win_prob": round(s.win_prob, 3)}
    names = {m.a.team_id: m.a.team, m.b.team_id: m.b.team}
    h2h = profile.head_to_head(table, mus, m.a.team_id, m.b.team_id)
    for r in h2h:
        r["offense"], r["defense"] = names[r.pop("offense_team_id")], names[r.pop("defense_team_id")]
        r["verdict"] = "style" if r["style"] else _classify(r["off_pctile"], r["def_pctile"])
    return {
        "season": m.season, "as_of": str(m.as_of), "site": m.site,
        "scheduled_game": m.game,
        "projection": {"possessions": round(m.possessions, 1), "margin_for_a": round(m.margin, 1),
                       "a": side(m.a), "b": side(m.b)},
        "a": profile.team_profile(con, m.season, m.as_of, m.a.team_id, table),
        "b": profile.team_profile(con, m.season, m.as_of, m.b.team_id, table),
        "head_to_head": h2h,
        "flags": m.flags,
        "notes": ["Stats are opponent-adjusted (profile.py); 'raw' is the plain season number.",
                  "Percentiles are across all D1 teams; 100 = best for that side, or most for style stats.",
                  "Ratings start from 80% of last season and fade toward this season's games.",
                  "No player-level data: injuries, transfers, and lineups are not reflected."],
    }
