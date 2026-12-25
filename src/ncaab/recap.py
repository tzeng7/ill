"""Recaps of finished games: shot chart, game flow, and takeaways for each team.

Two steps, so the analysis can improve without downloading games again:

    extract(summary)  ESPN game summary -> a compact "sheet": every shot, every score
                      change, both box scores. Stored in pbp_recaps (ncaab.pbp.refresh).
    analyze(sheet)    sheet + season context -> what the recap page shows. Runs at
                      site build. The paragraphs are written in ncaab.writeup.

**Where the margin came from.** Points split exactly into five sources. With
c = points per shot over both teams in this game, and per team

    points     = field-goal points + FTM
    FGA        = possessions + OREB - TOV - 0.475 * FTA      (the possession formula)

the margin (home - away) is the sum of these differences:

    shot quality    expected points of the shots taken - c * FGA
    shot making     field-goal points - expected points
    turnovers       -c * TOV
    off. rebounds   +c * OREB
    free throws     FTM - 0.475 * c * FTA                    (net of the shots given up)
    pace/other      +c * possessions                         (rounding of the estimate)

A shot's expected points are the D1 average for its zone this season. Shot quality is the
stable part and shot making the noisy one: shooting percentages by zone barely repeat
(docs/pbp_study.md).

**Better or worse than usual.** Each rate is compared with what this offense does against
this defense on opponent-adjusted season numbers (ncaab.profile, ncaab.ratings), in units of
the usual game-to-game spread. The season numbers include the game itself, which makes the
gaps slightly smaller than they would be against the other games alone.

Everything is computed; no text comes from a language model.
"""

from __future__ import annotations

import json
import math
from datetime import date

import duckdb
import numpy as np
import pandas as pd

from . import flatten, profile, writeup

VERSION = 2                 # raise it when extract() changes: older sheets are fetched again
ZONES = ["rim", "short", "mid", "corner3", "above3"]
ZONE_LABEL = {"rim": "At the rim", "short": "Short (4–10 ft)", "mid": "Mid-range",
              "corner3": "Corner 3", "above3": "Above-the-break 3"}
# D1 points per shot by zone, used until BASE_MIN_GAMES games of this season are stored.
FALLBACK_PPS = {"rim": 1.30, "short": 0.89, "mid": 0.73, "corner3": 1.06, "above3": 0.98}
BASE_MIN_GAMES = 100
MIN_XY_SHARE = 0.9          # below this share of located shots, no shot-quality split
RUN_MIN = 8                 # unanswered points that count as a run
CLOSE = 6                   # a margin this small at CLOSING_S left makes a close finish
CLOSING_S = 300
LATE_S = 180                # a go-ahead score this late goes in the headline
DROUGHT_S = 300
DECIDED = 20                # a run or drought with the lead already this big changed nothing
CLOSING_GAP = 4
RECENT = 3                  # a regular last seen within this many games is worth reporting as absent
SWING_PTS = 8               # points from shooting above or below expected worth a comment
NOTABLE_Z = 1.0             # a gap this many usual game-to-game spreads is worth a takeaway
MAX_STATS = 3
BOX = {"FG": ("fgm", "fga"), "3PT": ("fg3m", "fg3a"), "FT": ("ftm", "fta")}
TEAM_BOX = {"offensiveRebounds": "oreb", "defensiveRebounds": "dreb", "assists": "ast", "steals": "stl",
            "blocks": "blk", "totalTurnovers": "tov", "fouls": "pf", "turnoverPoints": "pts_off_tov",
            "fastBreakPoints": "fast_break", "pointsInPaint": "paint"}


# --- Extraction -------------------------------------------------------------------

def _num(x) -> int:
    try:
        return int(float(x))
    except (TypeError, ValueError):
        return 0


def _pair(v: str) -> tuple[int, int]:
    a, _, b = (v or "").partition("-")
    return _num(a), _num(b)


def _team_box(stats: list[dict]) -> dict:
    out = {}
    for s in stats:
        v = s.get("displayValue")
        if s.get("label") in BOX:
            out.update(zip(BOX[s["label"]], _pair(v)))
        elif s.get("name") in TEAM_BOX:
            out[TEAM_BOX[s["name"]]] = _num(v)
    return out


def _players(block: dict) -> list[dict]:
    out = []
    for st in (block.get("statistics") or [])[:1]:
        for a in st.get("athletes") or []:
            v = dict(zip(st["names"], a.get("stats") or []))
            if a.get("didNotPlay") or not v:
                continue
            fg, th, ft = (_pair(v.get(k, "")) for k in ("FG", "3PT", "FT"))
            out.append({"id": a["athlete"]["id"], "name": a["athlete"].get("displayName", ""),
                        "st": bool(a.get("starter")), "min": _num(v.get("MIN")), "pts": _num(v.get("PTS")),
                        "fgm": fg[0], "fga": fg[1], "fg3m": th[0], "fg3a": th[1], "ftm": ft[0], "fta": ft[1],
                        "oreb": _num(v.get("OREB")), "reb": _num(v.get("REB")), "ast": _num(v.get("AST")),
                        "stl": _num(v.get("STL")), "blk": _num(v.get("BLK")), "tov": _num(v.get("TO")),
                        "pf": _num(v.get("PF"))})
    return out


def ordered(plays: list[dict]) -> list[dict]:
    """Plays in game order. ESPN's sequence numbers are entry order: a play corrected later
    is numbered late, so the clock decides and the number only breaks ties."""
    from . import pbp
    return sorted(plays, key=lambda p: ((p.get("period") or {}).get("number") or 1, -pbp._secs(p.get("clock")),
                                        int(p.get("sequenceNumber") or 0)))


def extract(game: dict) -> dict | None:
    """The sheet for one ESPN summary; None when it lacks two teams, plays, or a box score."""
    from . import pbp
    head = game["header"]
    comp = head["competitions"][0]
    by_side = {c.get("homeAway"): c for c in comp["competitors"]}
    if set(by_side) != {"home", "away"} or not game.get("plays"):
        return None
    sides = [by_side["away"], by_side["home"]]
    ids = [c["team"]["id"] for c in sides]
    box = {b["team"]["id"]: _team_box(b.get("statistics") or [])
           for b in (game.get("boxscore") or {}).get("teams") or []}
    if any(not {"fga", "fta", "oreb", "tov"} <= set(box.get(t, {})) for t in ids):
        return None
    roster = {b["team"]["id"]: _players(b) for b in game["boxscore"].get("players") or []}
    fmt = game.get("format") or {}
    reg = fmt.get("regulation") or {}
    n_reg, reg_s = int(reg.get("periods") or 2), float(reg.get("clock") or 1200)
    ot_s = float((fmt.get("overtime") or {}).get("clock") or 300)

    def elapsed(per: int, clk: float) -> int:
        full = min(per - 1, n_reg) * reg_s + max(per - 1 - n_reg, 0) * ot_s
        return int(round(full + (reg_s if per <= n_reg else ot_s) - clk))

    shots, score = [], [[0, 0, 0]]
    scored, tovs, fouls = [], [], []               # [team, second, (points,) player]
    second, live = [0, 0], [False, False]          # second-chance points; possession extended by an OREB
    periods = 1
    for p in ordered(game["plays"]):
        per = (p.get("period") or {}).get("number") or 1
        periods = max(periods, per)
        t = (p.get("team") or {}).get("id")
        if t not in ids:
            continue
        i, typ, at = ids.index(t), p["type"]["text"], elapsed(per, pbp._secs(p.get("clock")))
        who = next(((a.get("athlete") or {}).get("id") for a in p.get("participants") or []), None)
        shoot, worth = bool(p.get("shootingPlay")), p.get("pointsAttempted")
        made = bool(p.get("scoringPlay"))
        if shoot or "Rebound" in typ and typ != "Dead Ball Rebound" or "Turnover" in typ:
            live[1 - i] = False
        if typ == "Offensive Rebound":
            live[i] = True
        elif "Turnover" in typ:
            live[i] = False
            tovs.append([i, at, who])
        elif typ == "PersonalFoul":
            fouls.append([i, at, who])
        if shoot and worth in (2, 3):
            where = pbp._where(p)
            c = p.get("coordinate") or {}
            shots.append([i, at, c["x"] if where else None, c["y"] if where else None, worth, int(made), who])
        if made and shoot:
            # Add up the points: the score ESPN prints on a play can lag or jump.
            got, (_, a, h) = p.get("scoreValue") or worth or 0, score[-1]
            if live[i]:
                second[i] += got
            scored.append([i, at, got, who])
            score.append([at, a + got * (i == 0), h + got * (i == 1)])
    lines = [[_num(x.get("displayValue")) for x in c.get("linescores") or []] for c in sides]
    ven = (game.get("gameInfo") or {}).get("venue") or {}
    return {
        "id": str(head["id"]), "start": comp.get("date"), "neutral": bool(comp.get("neutralSite")),
        "venue": ven.get("fullName"), "periods": periods, "reg": [n_reg, int(reg_s), int(ot_s)],
        "teams": [{"espn": c["team"]["id"], "name": c["team"].get("location") or c["team"].get("displayName", ""),
                   "abbr": c["team"].get("abbreviation", ""), "pts": _num(c.get("score")), "by_period": lines[i],
                   "box": {**box[c["team"]["id"]], "second_chance": second[i]},
                   "players": roster.get(c["team"]["id"], [])} for i, c in enumerate(sides)],
        "shots": shots, "score": score, "scored": scored, "tovs": tovs, "fouls": fouls}


# --- Season context ---------------------------------------------------------------

def zone_of(shot: list) -> str | None:
    from . import pbp
    if shot[2] is None:
        return None
    return pbp.zone(math.hypot(shot[2] - pbp.BASKET[0], shot[3] - pbp.BASKET[1]), shot[3], shot[4])


def zone_pps(sheets: list[dict]) -> dict[str, float]:
    """D1 points per shot by zone, over the stored games."""
    if len(sheets) < BASE_MIN_GAMES:
        return dict(FALLBACK_PPS)
    n, p = dict.fromkeys(ZONES, 0), dict.fromkeys(ZONES, 0)
    for sh in sheets:
        for s in sh["shots"]:
            z = zone_of(s)
            if z:
                n[z] += 1
                p[z] += s[4] * s[5]
    return {z: p[z] / n[z] if n[z] else FALLBACK_PPS[z] for z in ZONES}


# key, label, better-for-the-offense direction, text when high, text when low (offense),
# text when high, text when low (the same number seen from the defense)
RATES = [
    ("tov_pct", -1, "Turned it over on {v} of possessions", "Protected the ball: turnovers on {v} of possessions",
     "Forced turnovers on {v} of possessions", "Forced few turnovers: {v} of possessions"),
    ("orb_pct", 1, "Rebounded {v} of its own misses", "Rebounded only {v} of its own misses",
     "Gave up offensive rebounds on {v} of misses", "Kept {o} off the offensive glass: {v} of misses"),
    ("ft_rate", 1, "Got to the line: made {ftm} of {fta} free throws, {v} attempts per 100 shots", "Rarely got to the line: {fta} free throws, {v} per 100 shots",
     "Fouled too much: {fta} free throws allowed, {v} per 100 shots", "Defended without fouling: {fta} free throws allowed, {v} per 100 shots"),
    ("fg3_pct", 1, "Hot from three: {fg3m} of {fg3a}, {v}", "Cold from three: {fg3m} of {fg3a}, {v}",
     "Let {o} make {fg3m} of {fg3a} threes, {v}", "Held {o} to {fg3m} of {fg3a} from three, {v}"),
    ("fg2_pct", 1, "Finished inside the arc: {fg2m} of {fg2a} on twos, {v}", "Struggled inside the arc: {fg2m} of {fg2a} on twos, {v}",
     "Gave up {fg2m} of {fg2a} on twos, {v}", "Held {o} to {fg2m} of {fg2a} on twos, {v}"),
    ("fg3a_rate", 0, "Lived behind the arc: {v} of shots were threes", "Took few threes: {v} of shots",
     None, None),
]


class Context:
    """Season numbers every recap is compared with. Missing data leaves comparisons out."""

    def __init__(self, con: duckdb.DuckDBPyConnection, season: int, as_of: date, table: pd.DataFrame, mus: dict,
                 rt: pd.DataFrame, fit: dict, pps: dict[str, float]):
        from . import pbp
        self.table, self.mus, self.rt, self.fit, self.pps = table, mus, rt, fit, pps
        self.ids = pbp.espn_to_team_ids(con, season)
        keys = [r[0] for r in RATES]
        cols = ", ".join(f"({s.num}) / nullif({s.den}, 0) AS {s.key}" for s in profile.STATS if s.key in keys)
        g = con.execute(f"""SELECT game_id, team_id, opponent_id, is_home, neutral_site, start_date,
                                   100 * pts / poss AS eff, {cols}
                            FROM d1_team_games WHERE season = ? AND start_date::DATE <= ?""", [season, as_of]).df()
        g = g[g["team_id"].isin(table.index) & g["opponent_id"].isin(table.index)]
        self.sd = {}
        for k in keys:
            gap = g[k] - (g["team_id"].map(table[f"{k}_off"]) + g["opponent_id"].map(table[f"{k}_def"]) - mus[k])
            self.sd[k] = float(gap.std())
        site = np.where(g["neutral_site"], 0, np.where(g["is_home"], 1, -1))
        exp = (g["team_id"].map(rt["adj_o"]) + g["opponent_id"].map(rt["adj_d"]) - fit["avg_eff"] + site * fit["hca"])
        self.sd["eff"] = float((g["eff"] - exp).std())
        spread = con.execute("""SELECT home_team_id, away_team_id, start_date, median(spread) AS spread FROM lines
                                WHERE season = ? AND spread IS NOT NULL GROUP BY ALL""", [season]).df()
        self.lines: dict[tuple, list] = {}
        for r in spread.itertuples():
            self.lines.setdefault(frozenset((r.home_team_id, r.away_team_id)), []).append(
                (r.start_date, r.home_team_id, r.spread))

        self._ranks: dict[tuple, pd.Series] = {}

    def rank(self, key: str, side: str, tid: int | None) -> tuple[int, int] | None:
        """(national rank, 1 = best at this end; teams ranked) for an adjusted stat."""
        if tid not in self.table.index:
            return None
        if (key, side) not in self._ranks:
            high = (key != "tov_pct") == (side == "off")               # more is better for this side
            self._ranks[key, side] = self.table[f"{key}_{side}"].rank(ascending=not high, method="min")
        r = self._ranks[key, side]
        return (int(r[tid]), int(r.count())) if pd.notna(r[tid]) else None

    def expected(self, key: str, off: int | None, dfn: int | None) -> float | None:
        if off not in self.table.index or dfn not in self.table.index:
            return None
        return float(self.table.at[off, f"{key}_off"] + self.table.at[dfn, f"{key}_def"] - self.mus[key])

    def expected_eff(self, off, dfn, site: int) -> float | None:
        if off not in self.rt.index or dfn not in self.rt.index:
            return None
        return float(self.rt.at[off, "adj_o"] + self.rt.at[dfn, "adj_d"] - self.fit["avg_eff"] + site * self.fit["hca"])

    def line(self, away, home, start: str | None) -> float | None:
        """The closing line from the home side (-6.5: home favored by 6.5)."""
        if not start or away is None or home is None:
            return None
        at = pd.Timestamp(start).tz_convert(None)
        for d, h, s in self.lines.get(frozenset((home, away)), []):
            if abs((d - at).total_seconds()) < 36 * 3600:
                return float(s if h == home else -s)
        return None


# --- Analysis ---------------------------------------------------------------------

def sources(sheet: dict, pps: dict[str, float]) -> tuple[list[dict], list[dict]]:
    """(margin by source, home - away; per-team shooting: zones, expected and actual points)."""
    T = sheet["teams"]
    fgpts = [t["pts"] - t["box"]["ftm"] for t in T]
    fga = [t["box"]["fga"] for t in T]
    c = sum(fgpts) / max(sum(fga), 1)
    shooting = []
    for i in range(2):
        z = {k: [0, 0, 0] for k in ZONES}                      # made, attempted, points
        located = 0
        for s in sheet["shots"]:
            k = zone_of(s) if s[0] == i else None
            if k:
                located += 1
                z[k][0] += s[5]; z[k][1] += 1; z[k][2] += s[4] * s[5]
        xp = sum(z[k][1] * pps[k] for k in ZONES)
        # Scale to every attempt: a few shots have no location.
        ok = located >= MIN_XY_SHARE * fga[i] and located > 0
        shooting.append({"zones": {k: {"m": v[0], "a": v[1], "pps": v[2] / v[1] if v[1] else None} for k, v in z.items()},
                         "expected": xp / located * fga[i] if ok else None, "points": fgpts[i], "fga": fga[i]})
    poss = [flatten.FTA_POSS_WEIGHT * t["box"]["fta"] + t["box"]["fga"] - t["box"]["oreb"] + t["box"]["tov"] for t in T]

    def diff(f):
        return f(1) - f(0)
    parts = []
    if all(s["expected"] is not None for s in shooting):
        parts += [("quality", "Shot quality", diff(lambda i: shooting[i]["expected"] - c * fga[i])),
                  ("making", "Shot making", diff(lambda i: fgpts[i] - shooting[i]["expected"]))]
    else:
        parts += [("making", "Shooting", diff(lambda i: fgpts[i] - c * fga[i]))]
    parts += [("tov", "Turnovers", diff(lambda i: -c * T[i]["box"]["tov"])),
              ("oreb", "Offensive rebounds", diff(lambda i: c * T[i]["box"]["oreb"])),
              ("ft", "Free throws", diff(lambda i: T[i]["box"]["ftm"] - flatten.FTA_POSS_WEIGHT * c * T[i]["box"]["fta"])),
              ("other", "Extra possessions", diff(lambda i: c * poss[i]))]
    return [{"key": k, "label": lb, "pts": v} for k, lb, v in parts], shooting


def clock(sheet: dict, t: int) -> str:
    """'6:12 2nd half' for a time in seconds from the opening tip."""
    n, reg, ot = sheet["reg"]
    if t <= n * reg:
        per = min(int((t - 1) // reg) if t else 0, n - 1)
        left = (per + 1) * reg - t
        name = f"{['1st', '2nd', '3rd', '4th'][per]} {'half' if n == 2 else 'quarter'}"
    else:
        k = int((t - n * reg - 1) // ot)
        left, name = n * reg + (k + 1) * ot - t, "OT" if k == 0 else f"{k + 1}OT"
    return f"{left // 60}:{left % 60:02d} {name}"


def flow(sheet: dict) -> dict:
    """Runs, leads and closing stretch, from the score changes."""
    sc = sheet["score"]
    end = sheet["reg"][0] * sheet["reg"][1] + max(sheet["periods"] - sheet["reg"][0], 0) * sheet["reg"][2]
    best = [None, None]
    lead = [0, 0]
    led = [0, 0]
    changes = ties = 0
    leader, for_good = None, 0
    cur, pts, t0 = None, 0, 0
    for (ta, a0, h0), (tb, a1, h1) in zip(sc, sc[1:]):
        i = 1 if h1 > h0 else 0
        gain = (h1 - h0) + (a1 - a0)
        if i == cur:
            pts += gain
        else:
            cur, pts, t0 = i, gain, tb
        gap = abs((h1 - a1) - (pts if i else -pts))
        if best[i] is None or pts > best[i]["pts"] or (pts == best[i]["pts"] and gap <= DECIDED):      # of equals, the later
            best[i] = {"pts": pts, "from": t0, "to": tb, "gap": gap}
        m0, m1 = h0 - a0, h1 - a1
        if m0:
            led[1 if m0 > 0 else 0] += tb - ta
        lead = [max(lead[0], -m1), max(lead[1], m1)]
        if m1 == 0:
            ties += 1
        else:
            now = 1 if m1 > 0 else 0
            if leader is not None and now != leader:
                changes += 1
            if m0 == 0 or now != (1 if m0 > 0 else 0):
                for_good = tb
            leader = now
    if sc[-1][1] != sc[-1][2]:
        led[1 if sc[-1][2] > sc[-1][1] else 0] += end - sc[-1][0]
    drought = [None, None]
    for i in range(2):
        makes = [s[1] for s in sheet["shots"] if s[0] == i and s[5]]
        for a, b in zip([0] + makes, makes + [end]):
            if b - a >= DROUGHT_S and (drought[i] is None or b - a > drought[i]["to"] - drought[i]["from"]):
                drought[i] = {"from": a, "to": b}
        if drought[i]:                             # the lead when it began, and what it cost
            at = [next(r for r in reversed(sc) if r[0] <= t) for t in (drought[i]["from"], max(drought[i]["to"] - 1, 0))]
            m = [(r[2] - r[1]) * (1 if i else -1) for r in at]
            drought[i] |= {"gap": abs(m[0]), "lost": m[0] - m[1]}
    late = next((r for r in reversed(sc) if r[0] <= end - CLOSING_S), sc[0])
    return {"runs": best, "largest_lead": lead, "led_s": led, "lead_changes": changes, "ties": ties,
            "for_good": for_good, "drought": drought, "end": end,
            "closing": {"from": [late[1], late[2]], "scored": [sc[-1][1] - late[1], sc[-1][2] - late[2]]}}


WON_BY = {"quality": "better shot selection", "making": "better shot making", "tov": "winning the turnover battle",
          "oreb": "offensive rebounding", "ft": "free throws", "other": "extra possessions"}


def _shots(b: dict, o: dict, sign: int) -> str:
    """What to quote for a hot (sign 1) or cold (-1) night: threes or twos if one of them was most of it
    against D1's usual 34% and 50%, and the other team did not do better (worse) at the same shot."""
    def split(x):
        return {" from three": (x["fg3m"], x["fg3a"]), " on twos": (x["fgm"] - x["fg3m"], x["fga"] - x["fg3a"])}
    mine, theirs = split(b), split(o)
    worth = {k: sign * v * (m - usual * a) for (k, (m, a)), v, usual in zip(mine.items(), (3, 2), (0.34, 0.5))}
    top, low = sorted(worth, key=worth.get, reverse=True)
    (m, a), (n, c) = mine[top], theirs[top]
    if worth[top] > 0 and worth[top] >= 2 * worth[low] and sign * (m * c - n * a) > 0:
        return f"{m} of {a}{top}"
    return f"{b['fgm']} of {b['fga']}"


def headline(sheet: dict, parts: list[dict], fl: dict, sw: list[float | None] = (None, None)) -> str:
    """Who won, the one or two things that made the margin, what went the other way, and how it unfolded.
    `sw`: points each team's shooting was worth against what it should shoot here. When known, it
    says whose shooting mattered; the split alone only compares the two teams with each other."""
    T = sheet["teams"]
    w = 1 if T[1]["pts"] > T[0]["pts"] else 0
    sign = 1 if w else -1
    ranked = sorted(({**p, "pts": p["pts"] * sign} for p in parts if p["key"] != "other"), key=lambda p: -p["pts"])
    split, known = ranked, None not in sw
    if known:
        b, o = T[w]["box"], T[1 - w]["box"]
        ranked = [p for p in ranked if p["key"] not in ("making", "quality")]
        both = sw[w] - sw[1 - w]                       # one reason, named for whoever's shooting made it
        if both >= writeup.SHOOT:
            hot = f"hot shooting ({_shots(b, o, 1)})"
            cold = f"holding {T[1 - w]['name']} to {_shots(o, b, -1)}"
            cold += "" if cold[-1].isalpha() else " shooting"
            share = sw[w] / both
            ranked.append({"pts": both, "key": "shooting", "text": hot if share >= 0.65 else cold if share <= 0.35 else [hot, cold]})
        ranked.sort(key=lambda p: -p["pts"])
        if ranked[0]["pts"] < 4:                       # nothing unusual: compare the teams with each other
            ranked = split
    top = [p for p in ranked[:2] if p["pts"] >= 3 and p["pts"] >= 0.4 * ranked[0]["pts"]] or ranked[:1]
    margin = abs(T[1]["pts"] - T[0]["pts"])
    ot = sheet["periods"] - sheet["reg"][0]
    out = (f"{T[w]['name']} won by {margin}{' in overtime' if ot == 1 else f' in {ot} overtimes' if ot > 1 else ''} behind "
           + writeup.join([x for p in top for x in ([p["text"]] if isinstance(p.get("text"), str) else p.get("text") or [f"{WON_BY[p['key']]} ({p['pts']:+.0f} points)"])]) + ".")
    worst = min((p for p in ranked if p["key"] in WORST), key=lambda p: p["pts"])
    if worst["pts"] <= -4:
        out += f" {T[1 - w]['name']} had the edge in {WORST[worst['key']]} ({-worst['pts']:+.0f})."
    left = fl["end"] - fl["for_good"]
    if fl["largest_lead"][1 - w] >= 10:
        out += f" {T[w]['name']} trailed by {fl['largest_lead'][1 - w]}."
    elif left <= LATE_S:
        out += f" {T[w]['name']} took the lead for good with {left // 60}:{left % 60:02d} left." if left else f" {T[w]['name']} won at the buzzer."
    elif fl["largest_lead"][1 - w] == 0:
        out += f" {T[1 - w]['name']} never led."
    return out


WORST = {"quality": "shot quality", "making": "shot making", "tov": "turnovers", "oreb": "offensive rebounding",
         "ft": "free throws"}


def _rates(sheet: dict, i: int) -> dict[str, float | None]:
    b, o = sheet["teams"][i]["box"], sheet["teams"][1 - i]["box"]
    poss = _poss(sheet)

    def r(n, d):
        return n / d if d else None
    return {"efg": r(b["fgm"] + 0.5 * b["fg3m"], b["fga"]), "tov_pct": r(b["tov"], poss), "orb_pct": r(b["oreb"], b["oreb"] + o["dreb"]),
            "ft_rate": r(b["fta"], b["fga"]), "fg3_pct": r(b["fg3m"], b["fg3a"]),
            "fg2_pct": r(b["fgm"] - b["fg3m"], b["fga"] - b["fg3a"]), "fg3a_rate": r(b["fg3a"], b["fga"])}


def _poss(sheet: dict) -> float:
    return sum(flatten.FTA_POSS_WEIGHT * t["box"]["fta"] + t["box"]["fga"] - t["box"]["oreb"] + t["box"]["tov"]
               for t in sheet["teams"]) / 2


def _p(x: float) -> str:
    return f"{100 * x:.0f}%"


def _at(sheet: dict, t: int) -> str:
    c = clock(sheet, t)
    return "halftime" if c == "0:00 1st half" else c


def takeaways(sheet: dict, i: int, ours: list[int | None], rates: list[dict], shooting: list[dict], fl: dict,
              ctx: Context, form: dict) -> list[dict]:
    """The few things about team i worth remembering, most unusual first within each group.
    Each has kind: good, bad or note (for team i)."""
    T = sheet["teams"]
    me, opp = T[i], T[1 - i]
    out = []
    site = [0, 0] if sheet["neutral"] else [-1, 1]
    poss = _poss(sheet)

    # 1. Points per possession, each end, against what the ratings expect.
    for off, dfn, side in ((i, 1 - i, "offense"), (1 - i, i, "defense")):
        exp = ctx.expected_eff(ours[off], ours[dfn], site[off])
        if exp is None or poss <= 0 or not ctx.sd["eff"] > 0:
            continue
        eff = 100 * T[off]["pts"] / poss
        z = (eff - exp) / ctx.sd["eff"] * (1 if side == "offense" else -1)
        word = "well above" if z >= 1 else "above" if z >= 0.35 else "well below" if z <= -1 else "below" if z <= -0.35 else "in line with"
        if side == "offense":
            text = f"Scored {eff / 100:.2f} points per possession, {word} the {exp / 100:.2f} its rating expects against {opp['name']}."
        else:
            word = {"well above": "far better than", "above": "better than", "below": "worse than",
                    "well below": "far worse than"}.get(word, word)
            text = f"Allowed {eff / 100:.2f} points per possession, {word} the {exp / 100:.2f} expected."
        out.append({"tag": side.capitalize(), "kind": "good" if z >= 0.35 else "bad" if z <= -0.35 else "note", "text": text})

    # 2. The rates furthest from normal for this pairing.
    found = []
    for key, better, hi, lo, dhi, dlo in RATES:
        for off, dfn, own in ((i, 1 - i, True), (1 - i, i, False)):
            v, exp = rates[off][key], ctx.expected(key, ours[off], ours[dfn])
            if v is None or exp is None or not ctx.sd[key] > 0:      # no spread yet: opening days
                continue
            z = (v - exp) / ctx.sd[key]
            if abs(z) < NOTABLE_Z or (not own and dhi is None):
                continue
            b = T[off]["box"]
            tmpl = (hi if z > 0 else lo) if own else (dhi if z > 0 else dlo)
            per100 = key == "ft_rate"
            text = tmpl.format(v=f"{100 * v:.0f}" if per100 else _p(v), o=opp["name"], fg2m=b["fgm"] - b["fg3m"],
                               fg2a=b["fga"] - b["fg3a"], **{k: b[k] for k in ("fta", "ftm", "fg3m", "fg3a")})
            text += f" (expected {100 * exp:.0f})." if per100 else f" (expected {_p(exp)})."
            sign = better * (1 if own else -1) * (1 if z > 0 else -1)
            found.append((abs(z), key, own, {"tag": "Offense" if own else "Defense", "text": text,
                                             "kind": "good" if sign > 0 else "bad" if sign < 0 else "note"}))
    found.sort(key=lambda f: (-f[0], not f[2]))
    out += [f[3] for f in found[:MAX_STATS]]

    # 3. Shooting against this pairing's norm, and whether the looks were there. The gap from a
    #    team's own norm is the part that tends to go away.
    sh, efg, exp = shooting[i], rates[i]["efg"], ctx.expected("efg", ours[i], ours[1 - i])
    if efg is not None and exp is not None:
        d = 2 * sh["fga"] * (efg - exp)
        if abs(d) >= SWING_PTS:
            text = (f"Shot {'better' if d > 0 else 'worse'} than usual, worth about {abs(d):.0f} points: {_p(efg)} effective field goals "
                    f"against {_p(exp)} expected.")
            if sh["expected"] is not None:
                q, avg = sh["expected"] / sh["fga"], ctx.pps["avg"]
                looks = "better" if q >= avg + 0.03 else "worse" if q <= avg - 0.03 else "about the same"
                text += f" Its shot locations were {looks} {'as' if looks == 'about the same' else 'than'} the D1 average ({q:.2f} points per shot, average {avg:.2f})."
            text += " Shooting this far above its norm rarely lasts." if d > 0 else " A gap this big from its own norm usually closes."
            out.append({"tag": "Shooting", "kind": "good" if d > 0 else "bad", "text": text})

    # 4. Flow.
    run, dr = fl["runs"][i], fl["drought"][i]
    if run and run["pts"] >= RUN_MIN and run["gap"] <= DECIDED:
        out.append({"tag": "Run", "kind": "good",
                    "text": f"Best stretch: {run['pts']} straight points from {_at(sheet, run['from'])} to {_at(sheet, run['to'])}."})
    if dr and dr["gap"] <= DECIDED and dr["lost"] > 0:
        mins = (dr["to"] - dr["from"]) / 60
        out.append({"tag": "Drought", "kind": "bad",
                    "text": f"Went {mins:.1f} minutes without a field goal, from {clock(sheet, dr['from']) if dr['from'] else 'the opening tip'} to "
                            f"{'the final buzzer' if dr['to'] == fl['end'] else clock(sheet, dr['to'])}."})
    hole = fl["largest_lead"][1 - i]
    won = me["pts"] > opp["pts"]
    if won and hole >= 10:
        out.append({"tag": "Comeback", "kind": "good", "text": f"Came back from {hole} down."})
    elif not won and fl["largest_lead"][i] >= 10:
        out.append({"tag": "Lost lead", "kind": "bad", "text": f"Led by as many as {fl['largest_lead'][i]}."})
    a, h = fl["closing"]["from"]
    if abs(a - h) <= CLOSE:
        mine, theirs = fl["closing"]["scored"][i], fl["closing"]["scored"][1 - i]
        if abs(mine - theirs) >= CLOSING_GAP:
            out.append({"tag": "Closing", "kind": "good" if mine > theirs else "bad",
                        "text": f"{'Won' if mine > theirs else 'Lost'} the last five minutes {max(mine, theirs)}–{min(mine, theirs)}."})

    # 5. Players: the best line, and whoever was furthest from their usual scoring.
    ps = sorted(me["players"], key=game_score, reverse=True)
    if ps:
        lead = max(me["players"], key=lambda q: q["pts"])
        p = lead if lead["pts"] >= ps[0]["pts"] + 3 else ps[0]       # a clearly bigger scorer is the story
        out.append({"tag": "Top player", "kind": "good" if p["fga"] == 0 or (p["fgm"] + 0.5 * p["fg3m"]) / p["fga"] >= 0.4 else "note", "text": player_line(p, form.get(p["id"]))})
        rest = [(abs(d), d, q) for q in me["players"] if q is not p and (d := _surprise(q, form.get(q["id"]))) is not None]
        if rest:
            _, d, q = max(rest, key=lambda r: r[0])
            foul = f" The night included {q['pf']} fouls." if d < 0 and q["pf"] >= 4 else ""
            avg = form[q["id"]]["ppg"]
            out.append({"tag": "Stepped up" if d > 0 else "Quiet night", "kind": "good" if d > 0 else "bad",
                        "text": f"{q['name']} scored {q['pts']} on {q['fgm']} of {q['fga']} shooting in {q['min']} minutes, against {writeup.an(round(avg, 1))} average in other games.{foul}"})
    return out


def game_score(p: dict) -> float:
    """Hollinger's game score: one number for a box-score line."""
    return (p["pts"] + 0.4 * p["fgm"] - 0.7 * p["fga"] - 0.4 * (p["fta"] - p["ftm"]) + 0.7 * p["oreb"]
            + 0.3 * (p["reb"] - p["oreb"]) + p["stl"] + 0.7 * p["ast"] + 0.7 * p["blk"] - 0.4 * p["pf"] - p["tov"])


def player_line(p: dict, form: dict | None) -> str:
    bits = [f"{p['pts']} points on {p['fgm']} of {p['fga']} shooting"]
    bits += [f"{p['ftm']} of {p['fta']} free throws"] if p["ftm"] >= 6 else []
    bits += [f"{p[k]} {n}" for k, n, least in (("reb", "rebounds", 5), ("ast", "assists", 4), ("stl", "steals", 3), ("blk", "blocks", 3))
             if p[k] >= least]
    text = f"{p['name']}: {', '.join(bits)}."
    if form and form["gp"] >= 4 and p["pts"] > form["high"]:
        text += f" A season high (was {form['high']})."
    return text


def _surprise(p: dict, form: dict | None) -> float | None:
    """How far a rotation player's points were from their other games, in their own spreads."""
    if not form or form["gp"] < 4 or form["mpg"] < 15 or p["min"] < 10:
        return None
    d = p["pts"] - form["ppg"]
    z = d / max(form["sd"], 3.0)
    if d > 0 and p["fga"] and (p["fgm"] + 0.5 * p["fg3m"]) / p["fga"] < 0.4:
        return None                                # more points on poor shooting is not a good night
    return z if abs(z) >= 1.5 and abs(d) >= 7 else None


def scoring_form(sheets: list[dict]) -> dict[str, dict[str, tuple]]:
    """Per player: [(game id, minutes, points)] over the stored games."""
    out: dict[str, list] = {}
    for sh in sheets:
        for t in sh["teams"]:
            for p in t["players"]:
                out.setdefault(p["id"], []).append((sh["id"], sh["start"] or "", p["min"], p["pts"], t["espn"], p["name"]))
    return out


def absences(sheet: dict, i: int, players: dict[str, list], team_games: list[tuple[str, str]]) -> list[dict]:
    """Regulars of team i who did not play here but did in one of its previous RECENT games.
    The box score does not say why."""
    start = sheet["start"] or ""
    before = [g for s, g in team_games if s < start]
    here, recent, tid = {p["id"] for p in sheet["teams"][i]["players"]}, set(before[-RECENT:]), sheet["teams"][i]["espn"]
    out = []
    if len(before) < 3 or not here:
        return out
    for pid, games in players.items():
        if pid in here:
            continue
        past = [g for g in games if g[4] == tid and g[1] < start]
        if len(past) >= 3 and any(g[0] in recent for g in past):
            mpg = float(np.mean([g[2] for g in past]))
            if mpg >= 20:
                out.append({"name": past[-1][5], "mpg": mpg, "ppg": float(np.mean([g[3] for g in past]))})
    return sorted(out, key=lambda a: -a["ppg"])


def _form(games: list[tuple], gid: str, start: str) -> dict:
    """A player's scoring in other games; `high` covers earlier games only."""
    other = [g for g in games if g[0] != gid]
    if not other:
        return {"gp": 0, "ppg": 0.0, "sd": 0.0, "mpg": 0.0, "high": 0}
    pts = [g[3] for g in other]
    before = [g[3] for g in other if g[1] < start]
    return {"gp": len(other), "ppg": float(np.mean(pts)), "sd": float(np.std(pts)), "mpg": float(np.mean([g[2] for g in other])),
            "high": max(before) if len(before) >= 4 else math.inf}


def analyze(sheet: dict, ctx: Context, players: dict[str, list], team_games: dict[str, list] | None = None) -> dict:
    """Everything the recap page shows for one game."""
    T = sheet["teams"]
    ours = [ctx.ids.get(t["espn"]) for t in T]
    parts, shooting = sources(sheet, ctx.pps)
    rates = [_rates(sheet, i) for i in range(2)]
    fl = flow(sheet)
    form = {p["id"]: _form(players.get(p["id"], []), sheet["id"], sheet["start"] or "") for t in T for p in t["players"]}
    poss = _poss(sheet)
    teams = []
    for i, t in enumerate(T):
        opp = ours[1 - i]
        teams.append({
            "id": ours[i] if ours[i] in ctx.rt.index else None, "name": t["name"], "abbr": t["abbr"],
            "rank": int(ctx.rt.at[ours[i], "rank"]) if ours[i] in ctx.rt.index else None,
            "pts": t["pts"], "by_period": t["by_period"],
            "box": {**t["box"], "bench": sum(p["pts"] for p in t["players"] if not p["st"])},
            "rates": {k: {"v": v, "exp": ctx.expected(k, ours[i], opp)} for k, v in rates[i].items()},
            "zones": shooting[i]["zones"],
            "xpts": shooting[i]["expected"], "fg_pts": shooting[i]["points"],
            "takeaways": takeaways(sheet, i, ours, rates, shooting, fl, ctx, form),
            "players": sorted(t["players"], key=lambda p: (not p["st"], -p["min"]))})
    final = sheet["score"][-1]
    exp_efg = [ctx.expected("efg", ours[i], ours[1 - i]) for i in range(2)]
    sw = [writeup.swing(rates[i]["efg"], exp_efg[i], T[i]["box"]["fga"]) for i in range(2)]
    site = [0, 0] if sheet["neutral"] else [-1, 1]
    line = ctx.line(ours[0], ours[1], sheet["start"])
    text = writeup.write(sheet, ours, rates, exp_efg, [100 * t["pts"] / poss for t in T],
                         [ctx.expected_eff(ours[i], ours[1 - i], site[i]) for i in range(2)], poss, fl, line, ctx, form,
                         [absences(sheet, i, players, (team_games or {}).get(T[i]["espn"], [])) for i in range(2)])
    return {"id": sheet["id"], "start": sheet["start"], "neutral": sheet["neutral"], "venue": sheet["venue"],
            "periods": sheet["periods"], "reg": sheet["reg"], "poss": poss, "line": line, "writeup": text,
            "headline": headline(sheet, parts, fl, sw), "teams": teams, "sources": parts, "flow": fl,
            "zone_pps": {k: ctx.pps[k] for k in ZONES}, "shots": sheet["shots"], "score": sheet["score"],
            "complete": final[1] == T[0]["pts"] and final[2] == T[1]["pts"]}


# --- Storage and site -------------------------------------------------------------

def store(con: duckdb.DuckDBPyConnection, sheets: list[tuple[str, dict | None]]) -> None:
    """Keep each game's sheet; None (nothing to recap) is kept too, so it is not fetched again."""
    for gid, sh in sheets:
        con.execute("INSERT OR REPLACE INTO pbp_recaps VALUES (?, ?, ?)",
                    [gid, VERSION, None if sh is None else json.dumps(sh, separators=(",", ":"))])


def missing(con: duckdb.DuckDBPyConnection, season: int) -> list[tuple[str, date]]:
    """Stored games with plays but no current sheet, newest first."""
    return con.execute("""SELECT g.espn_game_id, g.game_date FROM pbp_games g LEFT JOIN pbp_recaps r USING (espn_game_id)
                          WHERE g.season = ? AND g.n_plays > 0 AND coalesce(r.version, 0) < ?
                          ORDER BY g.game_date DESC, g.espn_game_id""", [season, VERSION]).fetchall()


def pages(con: duckdb.DuckDBPyConnection, season: int, as_of: date, table: pd.DataFrame, mus: dict,
          rt: pd.DataFrame, fit: dict) -> tuple[list[dict], dict[str, dict], list[str]]:
    """(index rows, newest first; recap per ESPN game id; ids that could not be analyzed)
    for the season's stored games. One odd game never stops the site."""
    rows = con.execute("""SELECT g.game_date, r.sheet FROM pbp_recaps r JOIN pbp_games g USING (espn_game_id)
                          WHERE g.season = ? AND r.sheet IS NOT NULL ORDER BY g.game_date DESC, r.espn_game_id""", [season]).fetchall()
    if not rows:
        return [], {}, []
    sheets = [json.loads(s) for _, s in rows]
    pps = zone_pps(sheets)
    n = {z: 0 for z in ZONES}
    for sh in sheets:
        for s in sh["shots"]:
            if (z := zone_of(s)):
                n[z] += 1
    pps["avg"] = sum(n[z] * pps[z] for z in ZONES) / max(sum(n.values()), 1)
    ctx = Context(con, season, as_of, table, mus, rt, fit, pps)
    form = scoring_form(sheets)
    team_games: dict[str, list] = {}
    for sh in sheets:
        for t in sh["teams"]:
            team_games.setdefault(t["espn"], []).append((sh["start"] or "", sh["id"]))
    for v in team_games.values():
        v.sort()
    for v in form.values():
        v.sort(key=lambda g: g[1])
    index, out, failed = [], {}, []
    for (day, _), sh in zip(rows, sheets):
        try:
            r = analyze(sh, ctx, form, team_games)
        except (ArithmeticError, IndexError, KeyError, TypeError, ValueError):
            failed.append(sh["id"])
            continue
        r["date"] = day
        out[sh["id"]] = r
        index.append({"id": sh["id"], "date": day, "headline": r["headline"], "neutral": sh["neutral"],
                      "ot": sh["periods"] - sh["reg"][0],
                      "teams": [{k: t[k] for k in ("id", "name", "rank", "pts")} for t in r["teams"]]})
    return index, out, failed
