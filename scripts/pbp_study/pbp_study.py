"""Split-half reliability of play-by-play team metrics (ESPN, no CBBD calls).
For each team: games in date order, odd vs even halves; pooled metric per half; correlation across
teams, stepped up to the full sample (Spearman-Brown). Benchmarks: opponent 3P% (known noise) and
share of opponent shots that are threes (known stable)."""
import json, glob, math, re, sys, collections
import numpy as np
SRC = sys.argv[1]
TRANS_SEC, PUTBACK_SEC, PRESS_SEC = 10, 3, 10
MIN_GAMES = int(sys.argv[2]) if len(sys.argv) > 2 else 8

def secs(c):
    v = (c or {}).get("displayValue", "0")
    if ":" in v: m, s = v.split(":"); return int(m) * 60 + float(s)
    return float(v)

def dist(p):
    c = p.get("coordinate") or {}
    x, y = c.get("x"), c.get("y")
    if x is None or y is None or not (0 <= x <= 50 and 0 <= y <= 94): return None
    return math.hypot(x - 25, y - 0.25), y

def game_stats(g):
    tids = [t["id"] for t in g["teams"]]
    if len(tids) != 2: return {}
    other = {tids[0]: tids[1], tids[1]: tids[0]}
    S = {t: collections.Counter() for t in tids}
    plays = sorted(g["plays"], key=lambda p: int(p.get("sequenceNumber") or 0))
    poss_team, poss_start, poss_kind, poss_period, poss_open = None, None, None, None, False
    last_oreb = {}                      # team -> (period, clock) of its last offensive rebound
    last_make = {}                      # team -> (period, clock) of its last made FG (for pressure)
    for p in plays:
        t = (p.get("team") or {}).get("id"); typ = p["type"]["text"]; per = (p.get("period") or {}).get("number"); clk = secs(p.get("clock"))
        if t not in S: continue
        fga = p.get("shootingPlay") and p.get("pointsAttempted") in (2, 3)
        def start(team, kind):
            nonlocal poss_team, poss_start, poss_kind, poss_period, poss_open
            poss_team, poss_start, poss_kind, poss_period, poss_open = team, clk, kind, per, True
            S[team][f"poss_{kind}"] += 1
        def end_first_action():
            nonlocal poss_open
            if poss_open and poss_team == t and poss_period == per:
                el = poss_start - clk
                if 0 <= el <= 35:
                    S[t]["first_action_n"] += 1; S[t]["first_action_sec"] += el
                    if poss_kind in ("dreb", "steal") and el <= TRANS_SEC: S[t]["trans_fga" if fga else "trans_tov"] += 1
            poss_open = False
        if fga:
            S[t]["fga"] += 1; made = p.get("scoringPlay")
            dd = dist(p); pa = p["pointsAttempted"]
            if dd:
                d, y = dd; S[t]["fga_xy"] += 1
                zone = "rim" if d <= 4 and pa == 2 else "short" if d < 10 and pa == 2 else "mid" if pa == 2 else ("corner3" if y <= 8.5 else "above3")
                S[t][zone + "_a"] += 1; S[t][zone + "_m"] += bool(made)
            if pa == 3: S[t]["fg3a"] += 1; S[t]["fg3m"] += bool(made)
            if poss_open and poss_team == t and poss_period == per and poss_kind in ("dreb", "steal") and poss_start - clk <= TRANS_SEC:
                S[t]["trans_a"] += 1; S[t]["trans_m"] += bool(made); S[t]["trans_pts"] += pa * bool(made)
            if t in last_oreb and last_oreb[t][0] == per and 0 <= last_oreb[t][1] - clk <= PUTBACK_SEC:
                S[t]["putback_a"] += 1; S[t]["putback_m"] += bool(made)
            last_oreb.pop(t, None)
            end_first_action()
            if made:
                S[t]["fgm"] += 1; last_make[t] = (per, clk); start(other[t], "inbound")
        elif typ == "Defensive Rebound":
            start(t, "dreb")
        elif typ == "Offensive Rebound":
            last_oreb[t] = (per, clk); S[t]["oreb"] += 1
        elif "Turnover" in typ:
            end_first_action()
            S[t]["tov"] += 1
            o = other[t]
            if o in last_make and last_make[o][0] == per and 0 <= last_make[o][1] - clk <= PRESS_SEC:
                S[o]["press_tov"] += 1          # defense o forced it right after its own made basket
            start(o, "dead")                    # a following Steal event re-labels it a live-ball steal
        elif typ == "Steal":
            start(t, "steal")
        elif typ == "MadeFreeThrow" or (p.get("shootingPlay") and p.get("pointsAttempted") == 1):
            m = re.search(r"(\d) of (\d)", p.get("text", ""))
            if m and m.group(1) == m.group(2) and p.get("scoringPlay"): start(other[t], "inbound")
    for t in tids: S[t]["made_for_press"] = S[t]["fgm"]
    return S

METRICS = {   # name: (side, numerator keys, denominator keys); side 'off' = team's own plays, 'def' = opponent's plays vs team
    "rim share of FGA": ("off", ["rim_a"], ["fga_xy"]), "mid-range share": ("off", ["mid_a"], ["fga_xy"]),
    "3PA share": ("off", ["corner3_a", "above3_a"], ["fga_xy"]), "corner share of 3PA": ("off", ["corner3_a"], ["corner3_a", "above3_a"]),
    "rim FG%": ("off", ["rim_m"], ["rim_a"]), "mid FG%": ("off", ["mid_m"], ["mid_a"]),
    "transition share of FGA": ("off", ["trans_a"], ["fga"]), "transition FG%": ("off", ["trans_m"], ["trans_a"]),
    "seconds to first shot/TO": ("off", ["first_action_sec"], ["first_action_n"]),
    "putback rate (per OREB)": ("off", ["putback_a"], ["oreb"]),
    "def: rim share allowed": ("def", ["rim_a"], ["fga_xy"]), "def: mid share allowed": ("def", ["mid_a"], ["fga_xy"]),
    "def: corner share of 3PA allowed": ("def", ["corner3_a"], ["corner3_a", "above3_a"]),
    "def: transition share allowed": ("def", ["trans_a"], ["fga"]),
    "def: opp seconds to first shot/TO": ("def", ["first_action_sec"], ["first_action_n"]),
    "def: pressure TOs per own make": ("press", ["press_tov"], ["made_for_press"]),
    "def: rim FG% allowed": ("def", ["rim_m"], ["rim_a"]),
    "BENCH own 3P%": ("off", ["fg3m"], ["fg3a"]), "BENCH def: opp 3P%": ("def", ["fg3m"], ["fg3a"]),
    "BENCH def: 3PA share allowed": ("def", ["corner3_a", "above3_a"], ["fga_xy"]),
}

games = [json.load(open(f)) for f in glob.glob(f"{SRC}/*.json")]
games.sort(key=lambda g: (g["date"], g["id"]))
per_team = collections.defaultdict(list)       # team -> list of (own Counter, opp Counter)
names = {}
tot = collections.Counter()
for g in games:
    S = game_stats(g)
    if not S: continue
    a, b = list(S)
    for t, o in ((a, b), (b, a)):
        per_team[t].append((S[t], S[o])); tot.update(S[t])
    for t in g["teams"]: names[t["id"]] = t["name"]
print(f"games {len(games)}, teams {len(per_team)}, teams with {MIN_GAMES}+ games {sum(len(v) >= MIN_GAMES for v in per_team.values())}")
print(f"league: transition share {tot['trans_a']/tot['fga']:.3f}, transition FG% {tot['trans_m']/tot['trans_a']:.3f} vs all FG% {tot['fgm']/tot['fga']:.3f}, "
      f"sec to first action {tot['first_action_sec']/tot['first_action_n']:.1f}, rim share {tot['rim_a']/tot['fga_xy']:.3f}, "
      f"3PA share {(tot['corner3_a']+tot['above3_a'])/tot['fga_xy']:.3f}, corner share {tot['corner3_a']/(tot['corner3_a']+tot['above3_a']):.3f}, "
      f"putback/OREB {tot['putback_a']/tot['oreb']:.3f}, press TO per make {tot['press_tov']/tot['fgm']:.3f}, FGA with x/y {tot['fga_xy']/tot['fga']:.3f}")

def value(rows, side, num, den):
    c = collections.Counter()
    for own, opp in rows: c.update(own if side in ("off", "press") else opp)
    d = sum(c[k] for k in den)
    return sum(c[k] for k in num) / d if d else np.nan

res = {}
for name, (side, num, den) in METRICS.items():
    h1, h2, full = [], [], {}
    for t, rows in per_team.items():
        if len(rows) < MIN_GAMES: continue
        x, y = value(rows[0::2], side, num, den), value(rows[1::2], side, num, den)
        if np.isfinite(x) and np.isfinite(y): h1.append(x); h2.append(y)
        full[t] = value(rows, side, num, den)
    r = np.corrcoef(h1, h2)[0, 1]; sb = 2 * r / (1 + r) if r > -1 else np.nan
    res[name] = full
    sd = np.nanstd(list(full.values()))
    print(f"{name:38} split-half r {r:5.2f}  full-sample reliability {sb:5.2f}  n={len(h1)}  team SD {sd:.3f}")
json.dump({"names": names, "metrics": {k: {t: (None if not np.isfinite(v) else v) for t, v in m.items()} for k, m in res.items()}},
          open(f"{SRC}/../pbp_team_metrics.json", "w"))
