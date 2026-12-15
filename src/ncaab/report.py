"""Model report card: is the data complete, and how good are the ratings this season?

Four parts, each failing soft (a part that cannot run says why):

1. Data checks: duplicate rows, games with one side missing, scores that differ
   between the two sides, and teams with few games.
2. Accuracy so far: every game day of this season predicted from ratings fit on
   the days before it (backtest.season_to_date), overall and the last 14 days,
   plus calibration of the win probabilities.
3. Outside rankings: the NCAA NET (ncaa.com) and the latest AP poll (polls table):
   rank correlation, top-25 overlap, and whether each team's D1 game count
   matches NET's record (a completeness check on our data).
4. Poll projections: last week's stored AP projection scored against the poll
   that came out (pollproj, poll_projections table).

`run` returns a dict; `save` keeps it in model_reports so the site can show the trend.
"""

from __future__ import annotations

import json
import re
import urllib.request
from datetime import date, datetime, timedelta, timezone
from html.parser import HTMLParser

import duckdb
import numpy as np
import pandas as pd

NET_URL = {"men": "https://www.ncaa.com/rankings/basketball-men/d1/ncaa-mens-basketball-net-rankings",
           "women": "https://www.ncaa.com/rankings/basketball-women/d1/ncaa-womens-basketball-net-rankings"}
TIMEOUT_S = 20
RECENT_DAYS = 14
MIN_GAMES_WARN = 3

# NCAA's short names -> long words, then exact name matching. Aliases where the names differ.
ABBR = {"St.": "State", "Fla.": "Florida", "Mich.": "Michigan", "Ill.": "Illinois", "Ind.": "Indiana",
        "Colo.": "Colorado", "Tenn.": "Tennessee", "Ark.": "Arkansas", "Caro.": "Carolina", "Ala.": "Alabama",
        "Ariz.": "Arizona", "Mo.": "Missouri", "Ga.": "Georgia", "Ky.": "Kentucky", "Wash.": "Washington",
        "Conn.": "Connecticut", "La.": "Louisiana", "Val.": "Valley", "So.": "Southern", "Miss.": "Mississippi",
        "Va.": "Virginia", "Cal.": "California", "Neb.": "Nebraska", "Okla.": "Oklahoma", "Kan.": "Kansas",
        "Minn.": "Minnesota", "Wis.": "Wisconsin", "Pa.": "Pennsylvania", "Ore.": "Oregon", "Tex.": "Texas",
        "Md.": "Maryland", "Mass.": "Massachusetts", "Col.": "College", "U.": "University"}
ALIASES = {"Southern California": "USC", "Penn": "Pennsylvania", "Army West Point": "Army",
           "LMU (CA)": "Loyola Marymount", "FGCU": "Florida Gulf Coast", "ETSU": "East Tennessee State",
           "UNCW": "UNC Wilmington", "FDU": "Fairleigh Dickinson", "UNI": "Northern Iowa",
           "CSUN": "Cal State Northridge", "Lamar University": "Lamar", "UIW": "Incarnate Word",
           "USC Upstate": "South Carolina Upstate", "SFA": "Stephen F. Austin", "FIU": "Florida International",
           "N.C. A&T": "North Carolina A&T", "UTRGV": "UT Rio Grande Valley", "SIUE": "SIU Edwardsville",
           "IU Indy": "IU Indianapolis", "NIU": "Northern Illinois", "CSU Bakersfield": "Cal State Bakersfield",
           "Southeastern La.": "SE Louisiana", "ULM": "UL Monroe", "LIU": "Long Island University",
           "American": "American University", "Queens (NC)": "Queens University",
           "UMES": "Maryland Eastern Shore", "Boston U.": "Boston University",
           "Central Conn. St.": "Central Connecticut", "N.C. Central": "North Carolina Central",
           "Alcorn": "Alcorn State", "Col. of Charleston": "Charleston", "Southern U.": "Southern",
           "A&M-Corpus Christi": "Texas A&M-Corpus Christi", "Prairie View": "Prairie View A&M",
           "Mississippi Val.": "Mississippi Valley State", "Charleston So.": "Charleston Southern",
           "Ga. Southern": "Georgia Southern", "Southern Ill.": "Southern Illinois",
           "Miami (FL)": "Miami", "Miami (OH)": "Miami (OH)", "St. John's (NY)": "St. John's",
           "St. Thomas (MN)": "St. Thomas-Minnesota", "Southern Miss.": "Southern Miss",
           "Saint Mary's (CA)": "Saint Mary's", "Ark.-Pine Bluff": "Arkansas-Pine Bluff",
           "Mount St. Mary's": "Mount St. Mary's", "St. Bonaventure": "St. Bonaventure",
           "LSU New Orleans": "New Orleans"}


# --- 1. Data checks ----------------------------------------------------------------

def data_checks(con: duckdb.DuckDBPyConnection, season: int) -> list[dict]:
    q = lambda sql: con.execute(sql, [season]).fetchone()[0]
    checks = [
        ("Duplicate team-game rows", q("""SELECT count(*) FROM (SELECT game_id, team_id FROM team_games
                                          WHERE season = ? GROUP BY 1, 2 HAVING count(*) > 1)"""), 0),
        ("Games with one side missing", q("""SELECT count(*) FROM (SELECT game_id FROM d1_team_games
                                             WHERE season = ? GROUP BY 1 HAVING count(*) <> 2)"""), 0),
        ("Scores that differ between the two sides", q("""
            SELECT count(*) FROM d1_team_games a JOIN d1_team_games b
              ON a.game_id = b.game_id AND a.team_id <> b.team_id
            WHERE a.season = ? AND (a.pts <> b.opp_pts OR a.opp_pts <> b.pts)"""), 0),
        (f"D1 teams with fewer than {MIN_GAMES_WARN} games", q(f"""
            SELECT count(*) FROM (SELECT team_id FROM d1_team_games WHERE season = ?
                                  GROUP BY 1 HAVING count(*) < {MIN_GAMES_WARN})"""), 0),
    ]
    out = [{"check": c, "value": int(v), "ok": int(v) <= ok} for c, v, ok in checks]
    last = con.execute("SELECT max(start_date)::DATE FROM team_games WHERE season = ?", [season]).fetchone()[0]
    out.append({"check": "Latest stored game", "value": None if last is None else str(last), "ok": last is not None})
    return out


# --- 2. Accuracy so far ---------------------------------------------------------------

def accuracy(con: duckdb.DuckDBPyConnection, season: int, margin_sd: float, today: date) -> dict:
    from . import backtest as bt
    p = bt.season_to_date(con, season, end=today - timedelta(days=1), margin_sd=margin_sd)
    recent = p[pd.to_datetime(p["date"]) >= pd.Timestamp(today - timedelta(days=RECENT_DAYS))]
    cal = bt.calibration_table(p)
    big = cal[cal["games"] >= 50]
    return {
        "from": str(p["date"].min()), "to": str(p["date"].max()),
        "all": _scores(bt.score(p)), "recent": _scores(bt.score(recent)) if len(recent) > 20 else None,
        "calibration": [{"bin": f"{round(r.bin.left * 100, -1):.0f}–{r.bin.right * 100:.0f}%", "games": int(r.games), "predicted": round(float(r.predicted), 3),
                         "actual": round(float(r.actual), 3)} for r in cal.itertuples()],
        "calibration_max_gap": None if big.empty else round(float((big["predicted"] - big["actual"]).abs().max()), 3),
    }


def _scores(s) -> dict:
    return {"games": s.n, "favorite_won": round(s.accuracy, 4), "log_loss": round(s.log_loss, 4),
            "brier": round(s.brier, 4), "rmse": round(s.rmse, 3), "bias": round(s.bias, 3),
            "slope": round(s.slope, 3), "best_sd": s.best_sd}


# --- 3. Outside rankings ------------------------------------------------------------------

class _Table(HTMLParser):
    """The first <table> on a page, as lists of cell text."""

    def __init__(self):
        super().__init__()
        self.rows, self._row, self._cell, self._depth, self._done = [], None, None, 0, False

    def handle_starttag(self, tag, attrs):
        if self._done:
            return
        if tag == "table":
            self._depth += 1
        elif self._depth and tag == "tr":
            self._row = []
        elif self._depth and tag in ("td", "th"):
            self._cell = []

    def handle_endtag(self, tag):
        if self._done:
            return
        if tag == "table":
            self._depth -= 1
            self._done = self._depth == 0
        elif tag in ("td", "th") and self._cell is not None and self._row is not None:
            self._row.append(" ".join("".join(self._cell).split()))
            self._cell = None
        elif tag == "tr" and self._row is not None:
            self.rows.append(self._row)
            self._row = None

    def handle_data(self, data):
        if self._cell is not None:
            self._cell.append(data)


def parse_net(html: str) -> pd.DataFrame:
    t = _Table()
    t.feed(html)
    head, body = t.rows[0], [r for r in t.rows[1:] if len(r) == len(t.rows[0])]
    df = pd.DataFrame(body, columns=head)
    df["Rank"] = pd.to_numeric(df["Rank"], errors="coerce")
    return df.dropna(subset=["Rank"]).astype({"Rank": int})


def fetch_net(league: str) -> pd.DataFrame:
    req = urllib.request.Request(NET_URL[league], headers={"User-Agent": "Mozilla/5.0 (ncaab-dashboard)"})
    with urllib.request.urlopen(req, timeout=TIMEOUT_S) as r:
        return parse_net(r.read().decode("utf-8", "replace"))


def _key(s: str) -> str:
    from . import odds
    return odds.norm(s)


def match_names(names: pd.Series, ours: pd.DataFrame) -> pd.Series:
    """NCAA school names -> our team_id (NaN when no exact match after expansion)."""
    by = {}
    for t, n in zip(ours["team_id"], ours["team"]):
        by.setdefault(_key(n), t)

    expand = lambda x: " ".join(ABBR.get(w, w) for w in x.split())

    def one(s):
        # First match wins: the name as is, the alias, both with abbreviations
        # expanded, and last the name without its "(state)" suffix.
        a = ALIASES.get(s, s)
        for cand in (s, a, expand(s), expand(a), re.sub(r"\s*\(.*?\)", "", s)):
            if _key(cand) in by:
                return by[_key(cand)]
        return np.nan
    return names.map(one)


def _gaps(n: pd.DataFrame, k: int = 6) -> list[dict]:
    """Largest rank disagreements with NET among either side's top 50."""
    d = n[(n["Rank"] <= 50) | (n["rank"] <= 50)].copy()
    d["diff"] = (d["rank"] - d["Rank"]).abs()
    d = d.sort_values("diff", ascending=False).head(k)
    return [{"team": r.team, "net": int(r.Rank), "ours": int(r.rank)} for r in d.itertuples()]


def _spearman(a: pd.Series, b: pd.Series) -> float:
    return float(a.rank().corr(b.rank()))


def outside(con: duckdb.DuckDBPyConnection, season: int, league: str, net: pd.DataFrame | None) -> dict:
    from .matchup import latest_as_of
    as_of = latest_as_of(con, season)
    ours = con.execute("SELECT team_id, team, rank FROM ratings WHERE season = ? AND as_of = ?",
                       [season, as_of]).df()
    games = dict(con.execute("SELECT team_id, count(*) FROM d1_team_games WHERE season = ? GROUP BY 1",
                             [season]).fetchall())
    out = {"ratings_as_of": str(as_of)}
    if net is not None:
        n = net.assign(team_id=match_names(net["School"], ours)).dropna(subset=["team_id"])
        n = n.astype({"team_id": int}).merge(ours, on="team_id")
        rec = n["Record"].str.extract(r"^(\d+)-(\d+)").astype(float).sum(axis=1)
        n["gap"] = rec - n["team_id"].map(games).fillna(0)
        top = n[n["Rank"] <= 25]
        out["net"] = {
            "teams": len(net), "matched": len(n), "spearman": round(_spearman(n["Rank"], n["rank"]), 3),
            "spearman_top50": round(_spearman(n[n.Rank <= 50]["Rank"], n[n.Rank <= 50]["rank"]), 3),
            "top25_overlap": int((top["rank"] <= 25).sum()),
            "game_count_mismatches": int((n["gap"] != 0).sum()),
            "mismatched_teams": n.loc[n["gap"] != 0, ["team", "Record", "gap"]].head(10).to_dict("records"),
            "unmatched": net.loc[~net["School"].isin(n["School"]), "School"].tolist()[:15],
            "biggest_gaps": _gaps(n),
        }
    w = con.execute("""SELECT season_type, week, poll_date FROM polls WHERE season = ? ORDER BY poll_date DESC LIMIT 1""",
                    [season]).fetchall()
    if w:
        ap = con.execute("""SELECT team_id, rank FROM polls WHERE season = ? AND season_type = ? AND week = ?
                            AND rank BETWEEN 1 AND 25 AND team_id IS NOT NULL""", [season, w[0][0], w[0][1]]).df()
        a = ap.merge(ours, on="team_id", suffixes=("_ap", ""))
        out["ap"] = {"week": int(w[0][1]), "poll_date": str(w[0][2].date()), "teams": len(ap),
                     "spearman": round(_spearman(a["rank_ap"], a["rank"]), 3),
                     "top25_overlap": int((a["rank"] <= 25).sum()),
                     "lowest": a.nlargest(3, "rank")[["team", "rank_ap", "rank"]]
                                .rename(columns={"rank_ap": "ap", "rank": "ours"}).to_dict("records")}
    return out


# --- 4. Poll projections, scored ----------------------------------------------------------

def save_projection(con: duckdb.DuckDBPyConnection, season: int, proj: dict) -> None:
    """Keep the latest projection for each upcoming poll (one per poll; reruns replace it)."""
    sim = proj["sim"].reset_index(names="team_id")
    df = pd.DataFrame({"season": season, "for_week_after": proj["poll_week"],
                       "made_at": datetime.now(timezone.utc).replace(tzinfo=None),
                       "team_id": sim["team_id"], "ap_rank": sim["ap_rank"], "p_top25": sim["p_top25"],
                       "p_top10": sim["p_top10"], "p_1": sim["p_1"], "rank_med": sim["rank_med"],
                       "rank_lo": sim["rank_lo"], "rank_hi": sim["rank_hi"]})
    con.register("new_proj", df)
    try:
        con.execute("DELETE FROM poll_projections WHERE season = ? AND for_week_after = ?",
                    [season, proj["poll_week"]])
        con.execute("INSERT INTO poll_projections BY NAME SELECT * FROM new_proj")
    finally:
        con.unregister("new_proj")


def poll_scores(con: duckdb.DuckDBPyConnection, season: int) -> list[dict]:
    """Each stored projection whose poll has come out, scored against it."""
    weeks = con.execute("""SELECT DISTINCT for_week_after FROM poll_projections WHERE season = ? ORDER BY 1""",
                        [season]).fetchall()
    out = []
    for (w,) in weeks:
        nxt = con.execute("""SELECT season_type, week FROM polls WHERE season = ? AND poll_date >
                               (SELECT max(poll_date) FROM polls WHERE season = ? AND week = ? AND season_type IN (1, 2))
                             ORDER BY poll_date LIMIT 1""", [season, season, w]).fetchall()
        if not nxt:
            continue
        p = con.execute("SELECT * FROM poll_projections WHERE season = ? AND for_week_after = ?", [season, w]).df()
        real = dict(con.execute("""SELECT team_id, rank FROM polls WHERE season = ? AND season_type = ? AND week = ?
                                   AND team_id IS NOT NULL""", [season, nxt[0][0], nxt[0][1]]).fetchall())
        p["next_rank"] = p["team_id"].map(real).fillna(0).astype(int)
        in25 = ((p["next_rank"] >= 1) & (p["next_rank"] <= 25)).astype(float)
        both = p[(p["next_rank"] >= 1) & (p["ap_rank"] >= 1)]
        out.append({"week": int(nxt[0][1]), "teams": len(p),
                    "brier_top25": round(float(((p["p_top25"] - in25) ** 2).mean()), 4),
                    "top25_hits": len(set(p.nlargest(25, "p_top25")["team_id"]) & set(p.loc[in25 > 0, "team_id"])),
                    "rank_mae": round(float((both["rank_med"] - both["next_rank"]).abs().mean()), 2),
                    "covered80": round(float(((both["next_rank"] >= both["rank_lo"]) &
                                              (both["next_rank"] <= both["rank_hi"])).mean()), 3)})
    return out


# --- Run and store ------------------------------------------------------------------------

def run(con: duckdb.DuckDBPyConnection, season: int, league: str, margin_sd: float,
        today: date | None = None, fetch: bool = True) -> dict:
    today = today or date.today()
    rep = {"league": league, "season": season, "run_at": datetime.now(timezone.utc).isoformat(timespec="minutes"),
           "checks": data_checks(con, season)}
    for name, fn in [("accuracy", lambda: accuracy(con, season, margin_sd, today)),
                     ("outside", lambda: outside(con, season, league, fetch_net(league) if fetch else None)),
                     ("polls", lambda: poll_scores(con, season))]:
        try:
            rep[name] = fn()
        except Exception as e:                                  # one part failing leaves the rest
            rep[name] = {"error": f"{type(e).__name__}: {e}"[:300]}
    return rep


def save(con: duckdb.DuckDBPyConnection, rep: dict) -> None:
    con.execute("INSERT INTO model_reports VALUES (?, ?, ?, ?)",
                [datetime.now(timezone.utc).replace(tzinfo=None), rep["league"], rep["season"],
                 json.dumps(rep, default=str)])


def history(con: duckdb.DuckDBPyConnection, season: int, limit: int = 60) -> list[dict]:
    """Key numbers from past reports, oldest first, one per day (the last run of the day)."""
    rows = con.execute("""SELECT run_at, report FROM model_reports WHERE season = ? ORDER BY run_at""",
                       [season]).fetchall()
    by_day = {}
    for run_at, rep in rows:
        r = json.loads(rep)
        acc = r.get("accuracy", {})
        a = acc.get("all") if isinstance(acc, dict) else None
        net = (r.get("outside") or {}).get("net") if isinstance(r.get("outside"), dict) else None
        by_day[run_at.date()] = {
            "date": str(run_at.date()),
            "rmse": a and a["rmse"], "log_loss": a and a["log_loss"], "favorite_won": a and a["favorite_won"],
            "recent_rmse": (acc.get("recent") or {}).get("rmse") if isinstance(acc, dict) else None,
            "net_spearman": net and net["spearman"],
            "checks_failed": sum(not c["ok"] for c in r.get("checks", [])),
        }
    return list(by_day.values())[-limit:]


def text(rep: dict) -> str:
    """Plain-text summary for the command line and the job log."""
    L = [f"{rep['league']} {rep['season']} model report ({rep['run_at']})", "", "Data checks:"]
    for c in rep["checks"]:
        L.append(f"  {'ok ' if c['ok'] else 'BAD'} {c['check']}: {c['value']}")
    a = rep.get("accuracy", {})
    if "error" in a:
        L.append(f"Accuracy: not run ({a['error']})")
    else:
        s = a["all"]
        L += ["", f"Accuracy, {a['from']} to {a['to']} (each day predicted from the days before it):",
              f"  {s['games']} games: favorite won {s['favorite_won']:.1%}, margin RMSE {s['rmse']:.2f}, "
              f"log loss {s['log_loss']:.3f}, slope {s['slope']:.2f}"]
        if a.get("recent"):
            r = a["recent"]
            L.append(f"  last {RECENT_DAYS} days, {r['games']} games: favorite won {r['favorite_won']:.1%}, "
                     f"RMSE {r['rmse']:.2f}")
        if a.get("calibration_max_gap") is not None:
            L.append(f"  calibration: largest gap between predicted and actual win rate {a['calibration_max_gap']:.1%}")
    o = rep.get("outside", {})
    if "error" in o:
        L.append(f"Outside rankings: not run ({o['error']})")
    else:
        if "net" in o:
            n = o["net"]
            L += ["", f"NET ({n['matched']}/{n['teams']} teams matched): rank correlation {n['spearman']:.3f}, "
                      f"top 50 {n['spearman_top50']:.3f}, {n['top25_overlap']}/25 of NET's top 25 in ours; "
                      f"D1 game counts differ for {n['game_count_mismatches']} teams"]
        if "ap" in o:
            p = o["ap"]
            L.append(f"AP week {p['week']}: rank correlation {p['spearman']:.3f}, {p['top25_overlap']}/25 in our top 25")
    ps = rep.get("polls")
    if isinstance(ps, list) and ps:
        last = ps[-1]
        L.append(f"Last AP projection (week {last['week']}): {last['top25_hits']}/25 top 25 correct, "
                 f"Brier {last['brier_top25']}, rank error {last['rank_mae']}")
    return "\n".join(L)
