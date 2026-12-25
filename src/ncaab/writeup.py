"""The written recap of one game: a few short paragraphs, in the order an analyst would tell it.

    How it unfolded     the swings of the lead, who scored in them, and how it closed
    Why X won           efficiency against expectation, scoring chances, where the points came from
    Strengths tested    what each team is nationally good or bad at, and whether it showed; pace
    <team>              who carried it, by half; absences, foul trouble, quiet nights
    What carries over   how much of the margin was shooting, which rarely repeats

Every sentence is a template filled from the sheet and the season numbers, and appears only when
its condition holds. Nothing is guessed: an absence is reported, its cause is not known here.
"""

from __future__ import annotations

from . import flatten

LEG = 8                     # points the lead must move back to count as a swing
MAX_LEGS = 5
STRONG = 60                 # national rank (of about 365) that makes a trait part of a team's identity
SHOOT = 6                   # points of shooting above or below expected worth naming
EDGE = {"arc": 9, "paint": 10, "line": 8, "tov": 10, "bench": 15}
BURST_S = 360               # inside a long swing, the stretch of up to this many seconds that did the most
BURST = 8
WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]

# key: (offense's trait, defense's trait, what happened with {v})
TRAITS = {
    "tov_pct": ("protecting the ball", "forcing turnovers", "{o} turned it over on {v} of possessions"),
    "orb_pct": ("offensive rebounding", "keeping opponents off the offensive glass", "{o} rebounded {v} of its misses"),
    "ft_rate": ("getting to the line", "defending without fouling", "{o} took {n} free throws per 100 shots"),
    "fg3_pct": ("three-point accuracy", "three-point defense", "{o} shot {v} from three"),
    "fg2_pct": ("finishing inside the arc", "defending inside the arc", "{o} shot {v} on twos"),
}


def join(xs: list[str]) -> str:
    return "" if not xs else xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


def nth(n: int) -> str:
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def word(n: int) -> str:
    return WORDS[n] if 0 <= n < len(WORDS) else str(n)


def an(n: float) -> str:
    """'an 8', 'a 7': the article a number takes when read aloud."""
    return f"{'an' if str(n).startswith('8') or int(n) in (11, 18) else 'a'} {n:g}"


def plural(n: int, one: str) -> str:
    return f"{n} {one}{'' if n == 1 else 's'}"


def pct(x: float) -> str:
    return f"{100 * x:.0f}%"


def when(sheet: dict, t: int) -> str:
    """'with 6:12 left in the first half', 'at halftime'."""
    from .recap import clock
    c, _, per = clock(sheet, t).partition(" ")
    per = {"1st half": "the first half", "2nd half": "the second half", "OT": "overtime"}.get(per, f"the {per}")
    if c == "0:00" and per in ("the first half", "the second half"):
        return "at halftime" if per == "the first half" else "at the end of regulation"
    return f"with {c} left in {per}"


def poss_name(n: str) -> str:
    return f"{n}'" if n.endswith("s") else f"{n}'s"


# --- How it unfolded ---------------------------------------------------------------

def legs(score: list[list[int]], least: int = LEG, most: int = MAX_LEGS) -> list[tuple[int, int]]:
    """The swings of the lead, as (from, to) positions in `score`: turning points at least
    `least` points apart. The size asked for rises until at most `most` swings are left."""
    m, more = [h - a for _, a, h in score], []
    while True:
        turns, way, ext, hi, lo = [0], 0, 0, 0, 0
        for k, x in enumerate(m):
            if way == 0:
                hi, lo = (k if x > m[hi] else hi), (k if x < m[lo] else lo)
                if x - m[lo] >= least or m[hi] - x >= least:
                    way = 1 if x - m[lo] >= least else -1
                    start, ext = (lo if way > 0 else hi), k
                    turns += [start] if start else []
            elif (x - m[ext]) * way > 0:
                ext = k
            elif (m[ext] - x) * way >= least:
                turns.append(ext)
                way, ext = -way, k
        if way:
            turns.append(ext)
        path = list(zip(turns, turns[1:]))
        if not path and more:                          # many equal swings: the latest ones decided it
            return more[-most:]
        if len(path) <= most:
            return path
        more = path
        least += 1


def _detail(sheet: dict, i: int, t0: int, t1: int, gained: int, names: dict[str, str]) -> str:
    """Who scored in team i's stretch (t0, t1], and what the other team was doing."""
    by: dict[str, int] = {}
    for j, t, n, p in sheet["scored"]:
        if j == i and t0 < t <= t1 and p in names:
            by[p] = by.get(p, 0) + n
    out = []
    if by:
        p = max(by, key=by.get)
        if by[p] >= 6 and by[p] >= 0.35 * gained:
            out.append(f"{names[p]} scored {by[p]} of those {gained}")
    them = [s for s in sheet["shots"] if s[0] == 1 - i and t0 < s[1] <= t1]
    made = sum(s[5] for s in them)
    opp = sheet["teams"][1 - i]["name"]
    lost = sum(1 for j, t, _ in sheet["tovs"] if j == 1 - i and t0 < t <= t1)
    cold = len(them) >= 6 and made / len(them) <= 0.28
    if cold and lost >= 4:
        out.append(f"{opp} shot {made} of {len(them)} with {lost} turnovers")
    elif cold:
        out.append(f"{opp} shot {made} of {len(them)}")
    elif lost >= 4 and t1 - t0 <= 600:
        out.append(f"{opp} turned it over {lost} times")
    return f" {', and '.join(out)}." if out else ""


def burst(score: list[list[int]], i: int, x: int, y: int) -> tuple[int, int] | None:
    """Within score[x:y], the stretch of at most BURST_S in which team i gained the most."""
    best, span = BURST - 1, None
    for p in range(x, y):
        for q in range(p + 1, y + 1):
            if score[q][0] - score[p + 1][0] > BURST_S:
                break
            gain = ((score[q][2] - score[q][1]) - (score[p][2] - score[p][1])) * (1 if i else -1)
            if gain > best:
                best, span = gain, (p, q)
    return span


def unfolded(sheet: dict, fl: dict, line: float | None) -> str:
    T, sc = sheet["teams"], sheet["score"]
    names = {p["id"]: p["name"] for t in T for p in t["players"]}
    w = 1 if T[1]["pts"] > T[0]["pts"] else 0
    W, L = T[w]["name"], T[1 - w]["name"]
    margin = T[w]["pts"] - T[1 - w]["pts"]
    out = []
    if line is not None:
        edge = -line if w else line                    # points the winner was favored by
        out.append(f"{W} was favored by {edge:g} and won by {margin}." if edge > 0 else
                   f"{W} was {an(-edge)}-point underdog and won by {margin}." if edge < 0 else
                   f"The line had it even, and {W} won by {margin}.")
    half, half_at = "", sheet["reg"][1]
    if sheet["reg"][0] == 2 and all(len(t["by_period"]) >= 2 for t in T):
        (a, c), (b, d) = T[w]["by_period"][:2], T[1 - w]["by_period"][:2]
        ahead, after = (W if a > b else L), (W if c > d else L)
        half = f"It was tied at {a} at the half" if a == b else f"{ahead} led {max(a, b)}–{min(a, b)} at the half"
        half += f", and the second half was even at {c}." if c == d else \
            f" and won the second {max(c, d)}–{min(c, d)}." if a != b and ahead == after else \
            f", and {after} won the second {max(c, d)}–{min(c, d)}."
    first = True
    for x, y in legs(sc):
        (t0, a0, h0), (t1, a1, h1) = sc[x], sc[y]
        i = 1 if (h1 - a1) > (h0 - a0) else 0
        me, opp = T[i]["name"], T[1 - i]["name"]
        was, now = ((h0 - a0), (h1 - a1)) if i else ((a0 - h0), (a1 - h1))
        got, gave = ((h1 - h0), (a1 - a0)) if i else ((a1 - a0), (h1 - h0))
        if now - was < LEG:
            continue
        span = burst(sc, i, x, y) if t1 - t0 > BURST_S and now - was >= 12 else None
        if span:                                       # a stretch that was nearly the whole swing adds nothing
            (_, a2, h2), (_, a3, h3) = sc[span[0]], sc[span[1]]
            if ((h3 - a3) - (h2 - a2)) * (1 if i else -1) >= 0.8 * (now - was):
                span = None
        if half and (sc[span[1]][0] if span else t1) > half_at:      # tell the half in its place
            out.append(half)
            half = ""
        hi, lo = max(a1, h1), min(a1, h1)
        at = "at the buzzer" if t1 >= fl["end"] - 1 else when(sheet, t1)
        if first and was > -LEG:
            text = f"{me} built {an(hi)}–{lo} lead {at}."
        elif now < 0:
            text = f"{me} answered with {an(got)}–{gave} stretch to get within {-now} {at}."
        elif now == 0:
            text = f"{me} answered with {an(got)}–{gave} stretch to tie it at {hi} {at}."
        elif was < 0:
            text = f"Down {-was}, {me} outscored {opp} {got}–{gave} to lead {hi}–{lo} {at}."
        else:
            text = f"{me} answered, {got}–{gave}, and led {hi}–{lo} {at}."
        if span:
            p, q = span
            g, v = sc[q][1 + i] - sc[p][1 + i], sc[q][2 - i] - sc[p][2 - i]
            before = sc[p][1 + i] - sc[p][2 - i]
            text += (f" The biggest burst, {g}–{v}, ended {when(sheet, sc[q][0])} and took {me} from "
                     f"{f'{-before} down' if before < 0 else f'{before} up' if before else 'even'} to "
                     f"{f'{-(before + g - v)} down' if before + g < v else f'{before + g - v} up' if before + g > v else 'even'}.")
            text += _detail(sheet, i, sc[p][0] if g else t0, sc[q][0], g, names)
        else:
            text += _detail(sheet, i, t0, t1, got, names)
        out.append(text)
        first = False
    if half:
        out.append(half)
    out.append(closing(sheet, fl, w, names))
    return " ".join(x for x in out if x)


def closing(sheet: dict, fl: dict, w: int, names: dict[str, str]) -> str:
    """How a game still open late was finished."""
    from .recap import CLOSE, CLOSING_S
    T, end = sheet["teams"], fl["end"]
    a, h = fl["closing"]["from"]
    if abs(a - h) > CLOSE:
        return ""
    W, L = T[w]["name"], T[1 - w]["name"]
    mine, theirs = fl["closing"]["scored"][w], fl["closing"]["scored"][1 - w]
    n, reg, ot = sheet["reg"]
    part = "Overtime" if sheet["periods"] == n + 1 and ot == CLOSING_S else "The last five minutes"
    out = f"{part} began {f'tied at {a}' if a == h else f'with {T[1 if h > a else 0]['name']} up {max(a, h)}–{min(a, h)}'}."
    left = end - fl["for_good"]
    if 0 < left < CLOSING_S:
        out += f" {W} went ahead for good with {left // 60}:{left % 60:02d} to go and closed {mine}–{theirs}."
    elif mine > theirs:
        out += f" {W} closed {mine}–{theirs}."
    elif mine < theirs:
        out += f" {L} won the rest {theirs}–{mine}, which was not enough."
    late = [e for e in sheet["scored"] if e[1] > end - CLOSING_S and e[3] in names]
    by: dict[str, int] = {}
    for i, _, n, p in late:
        if i == w:
            by[p] = by.get(p, 0) + n
    if by and by[p := max(by, key=by.get)] >= 5:
        out += f" {names[p]} scored {by[p]} of {poss_name(W)} last {mine}."
    lost = sum(1 for i, t, _ in sheet["tovs"] if i == 1 - w and t > end - CLOSING_S)
    if lost >= 3:
        out += f" {L} had {lost} turnovers in that stretch."
    ft = sum(1 for i, _, n, _ in late if i == w and n == 1)
    if ft >= 6:
        out += f" {W} made {ft} free throws in it."
    return out


# --- Why, and what was tested ------------------------------------------------------

def swing(efg: float | None, exp: float | None, fga: int) -> float | None:
    """Points a team's shooting was worth above what it should shoot against this opponent."""
    return None if efg is None or exp is None else 2 * fga * (efg - exp)


def _arc(x: dict, y: dict) -> str:
    """Accuracy when it was the difference; otherwise the points, which came from volume."""
    if x["fg3m"] / max(x["fg3a"], 1) >= y["fg3m"] / max(y["fg3a"], 1) + 0.05:
        return f"{x['fg3m']} of {x['fg3a']} from three to {y['fg3m']} of {y['fg3a']}"
    return f"{3 * x['fg3m']} points from three to {3 * y['fg3m']}, on {x['fg3a']} attempts to {y['fg3a']}"


def why(sheet: dict, w: int, eff: list[float], exp: list[float | None]) -> str:
    T = sheet["teams"]
    win, los = T[w], T[1 - w]
    W, L, b, o = win["name"], los["name"], win["box"], los["box"]
    out = []
    if None not in exp:
        off, dfn = eff[w] - exp[w], exp[1 - w] - eff[1 - w]
        one = f"{W} scored {eff[w] / 100:.2f} points per possession against an expected {exp[w] / 100:.2f}"
        two = f"held {L} to {eff[1 - w] / 100:.2f} against an expected {exp[1 - w] / 100:.2f}"
        if off >= 5 and dfn >= 5:
            lead = "offense" if off > 1.5 * dfn else "defense" if dfn > 1.5 * off else None
            out.append(f"{W} was better than expected at both ends{f', the {lead} most of all' if lead else ''}. {one} and {two}.")
        elif off >= 5:
            out.append(f"{poss_name(W)} offense beat expectations. {one}, while {L} scored {eff[1 - w] / 100:.2f}, {'more than' if dfn <= -5 else 'about'} the {exp[1 - w] / 100:.2f} expected.")
        elif dfn >= 5:
            out.append(f"{poss_name(W)} defense beat expectations. It {two}. Its own offense managed {eff[w] / 100:.2f}, {'below' if off <= -5 else 'about'} the {exp[w] / 100:.2f} expected.")
        else:
            level = "played about to its rating" if min(off, dfn) > -5 else "won without its best at either end" if max(off, dfn) <= -5 else \
                "won on a below-par night for its " + ("offense" if off < dfn else "defense")
            out.append(f"{W} {level}: it scored {eff[w] / 100:.2f} points per possession ({exp[w] / 100:.2f} expected) and allowed {eff[1 - w] / 100:.2f} ({exp[1 - w] / 100:.2f} expected).")
    # Scoring chances: shots, with free throws counted at what they use up.
    vol = [t["box"]["fga"] + flatten.FTA_POSS_WEIGHT * t["box"]["fta"] for t in (win, los)]
    d = round(vol[0]) - round(vol[1])
    bits = f"{b['oreb']} offensive rebounds to {o['oreb']}, {plural(b['tov'], 'turnover')} to {o['tov']}"
    x, y = (b, o) if d > 0 else (o, b)
    if abs(d) >= 4:
        out.append(f"{W if d > 0 else L} also got about {abs(d)} more scoring chances ({x['fga']} shots and {x['fta']} free throws to {y['fga']} and {y['fta']}; {x['oreb']} offensive rebounds to {y['oreb']}, {plural(x['tov'], 'turnover')} to {y['tov']}).")
    else:
        out.append(f"Scoring chances were about even ({bits} for {W}).")
    fg = [t["box"]["fgm"] / t["box"]["fga"] if t["box"]["fga"] else 0 for t in (win, los)]
    if abs(fg[0] - fg[1]) >= 0.08:
        i = 0 if fg[0] > fg[1] else 1
        out.append(f"{(W, L)[i]} shot {pct(fg[i])} from the field to {pct(fg[1 - i])}.")
    edges = []
    for d, least, text in (
            (3 * (b["fg3m"] - o["fg3m"]), EDGE["arc"], _arc),
            ((b.get("pts_off_tov") or 0) - (o.get("pts_off_tov") or 0), EDGE["tov"], lambda x, y: f"{x['pts_off_tov']}–{y['pts_off_tov'] or 0} in points off turnovers"),
            ((b.get("bench") or 0) - (o.get("bench") or 0), EDGE["bench"], lambda x, y: f"{x['bench']}–{y['bench'] or 0} in bench points"),
            ((b.get("paint") or 0) - (o.get("paint") or 0), EDGE["paint"], lambda x, y: f"{x['paint']}–{y['paint']} in the paint"),
            (b["ftm"] - o["ftm"], EDGE["line"], lambda x, y: f"{x['ftm']} of {x['fta']} at the line to {y['ftm']} of {y['fta']}")):
        if abs(d) >= least:
            edges.append((abs(d), d > 0, text(b, o) if d > 0 else text(o, b)))
    edges.sort(key=lambda e: -e[0])
    ups, downs = [e[2] for e in edges if e[1]][:3], [e[2] for e in edges if not e[1]]
    if ups:
        out.append(f"The biggest gaps in {poss_name(W)} favor: {join(ups)}." if len(ups) > 1 else f"The biggest gap in {poss_name(W)} favor: {ups[0]}.")
    if downs:
        out.append(f"{L} had the better of it {'elsewhere' if ups else 'in one place' if len(downs) == 1 else 'in places'}: {join(downs)}.")
    for n, t in ((W, b), (L, o)):
        if t["fta"] - t["ftm"] >= 9:
            out.append(f"{n} missed {t['fta'] - t['ftm']} of its {t['fta']} free throws.")
    return " ".join(out)


def tested(sheet: dict, ours: list[int | None], rates: list[dict], poss: float, ctx) -> str:
    """Each team's most extreme national traits, and whether this game showed them."""
    T = sheet["teams"]
    found = []
    for i in range(2):
        opp = 1 - i
        for key, (own, against, fact) in TRAITS.items():
            for side, shooter in (("off", i), ("def", opp)):
                rk = ctx.rank(key, side, ours[i])
                v = rates[shooter][key]
                if rk is None or v is None:
                    continue
                r, n = rk
                strength = r <= STRONG
                if not strength and r <= n - STRONG:
                    continue
                mu, usual = ctx.mus[key], float(ctx.table.at[ours[i], f"{key}_{side}"])
                shown = (v - mu) / (usual - mu) if usual != mu else 0          # 1: as usual; below 0: the opposite
                if 0 < shown < 0.5:
                    continue
                trait = own if side == "off" else against
                what = fact.format(o=T[shooter]["name"], v=pct(v), n=f"{100 * v:.0f}")
                ext = r if strength else n - r + 1
                if shown >= 0.5:
                    verdict = "and it showed"
                else:
                    verdict = "but not in this game" if strength else "but this was a better night"
                found.append((ext, shooter, key, i, f"{T[i]['name']} ranks {nth(r)} in {trait}, {verdict}: {what}."))
    found.sort(key=lambda f: f[0])
    out, seen, count = [], set(), [0, 0]
    for ext, shooter, key, i, text in found:           # one line per number, two per team
        if (shooter, key) in seen or count[i] >= 2:
            continue
        seen.add((shooter, key))
        count[i] += 1
        out.append(text)
    return " ".join(out + [p for p in [pace(sheet, ours, poss, ctx)] if p])


def pace(sheet: dict, ours: list[int | None], poss: float, ctx) -> str:
    if any(t not in ctx.rt.index for t in ours) or "adj_t" not in ctx.rt:
        return ""
    n, reg, ot = sheet["reg"]
    p = poss * n * reg / (n * reg + max(sheet["periods"] - n, 0) * ot)          # per regulation game
    t = [float(ctx.rt.at[x, "adj_t"]) for x in ours]
    fast = 0 if t[0] > t[1] else 1
    F, S = sheet["teams"][fast]["name"], sheet["teams"][1 - fast]["name"]
    if abs(t[0] - t[1]) < 3:
        return ""
    if p < min(t) - 3:
        return f"The game had only {p:.0f} possessions, slower than either team usually plays ({F} {t[fast]:.0f}, {S} {t[1 - fast]:.0f})."
    if p > max(t) + 3:
        return f"The game had {p:.0f} possessions, faster than either team usually plays ({F} {t[fast]:.0f}, {S} {t[1 - fast]:.0f})."
    share = (p - t[1 - fast]) / (t[fast] - t[1 - fast])
    if share >= 0.67:
        verdict = f"it was played at {poss_name(F)} pace"
    elif share <= 0.33:
        verdict = f"it was played at {poss_name(S)} pace"
    else:
        return ""
    return f"The game had {p:.0f} possessions. {F} usually plays at {t[fast]:.0f} and {S} at {t[1 - fast]:.0f}, so {verdict}."


# --- Players -----------------------------------------------------------------------

def _line(p: dict, half: list[int], high: bool) -> str:
    """'Allen had 23 (7 of 15, 4 of 8 from three; 18 before halftime) with 8 rebounds'."""
    inside = f"{p['fgm']} of {p['fga']}"
    if p["fg3m"] >= 4:
        inside += f", {p['fg3m']} of {p['fg3a']} from three"
    if p["ftm"] >= 6:
        inside += f", {p['ftm']} of {p['fta']} at the line"
    if p["pts"] >= 10 and sum(half) == p["pts"]:
        if max(half) == p["pts"]:
            inside += f"; all {'after' if half[1] else 'before'} halftime"
        elif max(half) >= 0.75 * p["pts"]:
            inside += f"; {max(half)} {'after' if half[1] > half[0] else 'before'} halftime"
    more = [f"{p[k]} {n}" for k, n, least in (("reb", "rebounds", 8), ("ast", "assists", 6), ("stl", "steals", 4), ("blk", "blocks", 4)) if p[k] >= least]
    return f"{p['name']} had {'a season-high ' if high else ''}{p['pts']} ({inside})" + (f" with {join(more)}" if more else "")


def players(sheet: dict, i: int, form: dict, absent: list[dict]) -> str:
    me = sheet["teams"][i]
    ps = sorted(me["players"], key=lambda p: (-p["pts"], -p["reb"]))
    if not ps:
        return ""
    half = sheet["reg"][0] * sheet["reg"][1] / 2
    pts = {p["id"]: [0, 0] for p in ps}
    for j, t, n, q in sheet["scored"]:
        if j == i and q in pts:
            pts[q][t > half] += n
    out = []
    if absent:
        out.append(f"{me['name']} played without {join([f'{a['name']} ({a['ppg']:.1f} points in {a['mpg']:.0f} minutes a game)' for a in absent])}.")
    tops = [p for p in ps if p["pts"] >= 10]
    lead = [p for p in tops[:3]] or ps[:1]
    lines = [_line(p, pts[p["id"]], bool((f := form.get(p["id"])) and f["gp"] >= 4 and p["pts"] > f["high"])) for p in lead]
    out.append("; ".join(lines) + ".")
    big = next((p for p in ps if p["reb"] >= 12 and p not in lead), None)
    if big:
        out.append(f"{big['name']} had {big['pts']} points and {big['reb']} rebounds.")
    if len(tops) >= 5:
        out.append(f"{word(len(tops)).capitalize()} players reached double figures.")
    elif len(ps) >= 6 and sum(p["pts"] for p in ps[:3]) >= 0.75 * max(me["pts"], 1):
        out.append(f"Those three scored {sum(p['pts'] for p in ps[:3])} of its {me['pts']}." if len(lead) == 3 else
                   f"Three players scored {sum(p['pts'] for p in ps[:3])} of its {me['pts']}.")
    bench = sum(p["pts"] for p in me["players"] if not p["st"])
    if me["pts"] and bench >= 0.4 * me["pts"]:
        out.append(f"The bench gave it {bench} points.")
    elif bench <= 4 and len(ps) >= 6:
        out.append(f"The bench scored {bench or 'nothing'}.")
    said = {p["id"] for p in lead} | ({big["id"]} if big else set())
    foul = []
    for p in ps:
        f = form.get(p["id"])
        if p["pf"] >= 4 and f and f["gp"] >= 3 and f["mpg"] >= 18 and p["min"] <= f["mpg"] - 6:
            foul.append(f"{p['name']} played {p['min']} minutes with {word(p['pf'])} fouls (usually {f['mpg']:.0f} minutes)")
            said.add(p["id"])
    if foul:
        out.append(f"{join(foul[:2])}.")
    quiet = [(f["ppg"] - p["pts"], p, f) for p in ps if (f := form.get(p["id"])) and p["id"] not in said
             and f["gp"] >= 4 and f["ppg"] >= 10 and p["min"] >= 10 and f["ppg"] - p["pts"] >= 6]
    for _, p, f in sorted(quiet, key=lambda q: -q[0])[:1]:
        short = p["min"] <= f["mpg"] - 10
        text = f"{p['name']}, who averages {f['ppg']:.1f} {f'in {f['mpg']:.0f} minutes ' if short else ''}otherwise, {f'played only {p['min']} and had' if short else 'had' if p['pts'] else 'was held to'} {p['pts']} on {p['fgm']} of {p['fga']} shooting"
        if p["pts"] and pts[p["id"]] == [0, p["pts"]]:
            text += " and did not score before halftime"
        out.append(text + ".")
    return " ".join(out)


def carries(sheet: dict, w: int, sw: list[float | None]) -> str:
    """How much of the margin was shooting above or below each team's norm."""
    T = sheet["teams"]
    if None in sw:
        return ""
    W, L = T[w]["name"], T[1 - w]["name"]
    margin = T[w]["pts"] - T[1 - w]["pts"]
    fair = margin - sw[w] + sw[1 - w]
    least = SHOOT if max(abs(sw[0]), abs(sw[1])) >= SHOOT else SHOOT / 2
    if abs(fair - margin) < SHOOT and least < SHOOT:
        return f"Both teams shot about as well as expected against each other, so the {margin}-point margin is a fair picture of the game."
    parts = [f"{T[i]['name']} shot about {abs(sw[i]):.0f} points {'better' if sw[i] > 0 else 'worse'} than expected" for i in (w, 1 - w) if abs(sw[i]) >= least]
    text = f"{' and '.join(parts)}. "
    if abs(fair - margin) < 3:
        text += f"That leaves the {margin}-point margin looking fair."
    else:
        text += "With both teams shooting as expected, the same game is " + (
            f"{W} by about {fair:.0f}." if fair >= 1 else "close to even." if fair > -1 else f"{L} by about {-fair:.0f}.")
    return text


def write(sheet: dict, ours: list[int | None], rates: list[dict], exp_efg: list[float | None], eff: list[float],
          exp_eff: list[float | None], poss: float, fl: dict, line: float | None, ctx, form: dict, absent: list[list[dict]]) -> list[dict]:
    T = sheet["teams"]
    w = 1 if T[1]["pts"] > T[0]["pts"] else 0
    sw = [swing(rates[i]["efg"], exp_efg[i], T[i]["box"]["fga"]) for i in range(2)]
    out = [("How it unfolded", unfolded(sheet, fl, line)), (f"Why {T[w]['name']} won", why(sheet, w, eff, exp_eff)),
           ("Strengths tested", tested(sheet, ours, rates, poss, ctx))]
    out += [(T[i]["name"], players(sheet, i, form, absent[i])) for i in (w, 1 - w)]
    out.append(("What carries over", carries(sheet, w, sw)))
    return [{"title": a, "text": b} for a, b in out if b]
