"""Map ESPN teams to our team ids by name, then cross-check PBP metrics against box scores and ratings."""
import json, sys, numpy as np, duckdb
from ncaab import odds
M = json.load(open(sys.argv[1]))
con = duckdb.connect("data/ncaab.duckdb", read_only=True)
ours = {odds.norm(s): t for t, s in con.execute("SELECT team_id, school FROM teams WHERE season = 2027").fetchall()}
ours.update({odds.norm(a): ours[odds.norm(b)] for a, b in odds.ALIASES.items() if odds.norm(b) in ours} if isinstance(odds.ALIASES, dict) else {})
emap = {}
for eid, name in M["names"].items():
    n = odds.norm(name); n = odds.ALIASES.get(n, n)
    if n in ours: emap[eid] = ours[n]
r = con.execute("SELECT team_id, adj_o, adj_d, adj_t FROM ratings WHERE season = 2027 AND as_of = (SELECT max(as_of) FROM ratings WHERE season = 2027)").df().set_index("team_id")
box = con.execute("""SELECT team_id, sum(fg3a)/sum(fga) fg3a_rate, sum(opp_fg3a)/sum(opp_fga) opp_fg3a_rate FROM d1_team_games
   WHERE season = 2027 AND start_date::DATE BETWEEN '2026-11-03' AND '2026-12-14' GROUP BY 1""").df().set_index("team_id")
d1 = set(r.index)
mapped = [e for e in emap if emap[e] in d1]
print(f"ESPN teams {len(M['names'])}, mapped to D1 ids {len(mapped)}, D1 teams {len(d1)}; unmapped D1: {len(d1 - {emap[e] for e in mapped})}")
def col(metric): return {emap[e]: v for e, v in M["metrics"][metric].items() if e in emap and emap[e] in d1 and v is not None}
def corr(metric, series):
    m = col(metric); ids = [t for t in m if t in series.index]
    return np.corrcoef([m[t] for t in ids], series.loc[ids])[0, 1], len(ids)
print("CHECKS (parsing):")
print("  PBP 3PA share vs box 3PA rate:            r=%.2f n=%d" % corr("3PA share", box.fg3a_rate))
print("  PBP def 3PA share vs box opp 3PA rate:    r=%.2f n=%d" % corr("BENCH def: 3PA share allowed", box.opp_fg3a_rate))
print("  seconds to first shot/TO vs adj tempo:    r=%.2f n=%d" % corr("seconds to first shot/TO", r.adj_t))
print("LINKS to ratings (full sample; offense vs adj_o, defense vs adj_d where lower is better):")
for k in M["metrics"]:
    if k.startswith("BENCH"): continue
    s = r.adj_d if k.startswith("def") else r.adj_o
    print(f"  {k:38} r={corr(k, s)[0]:5.2f}  vs {'adj_d' if k.startswith('def') else 'adj_o'}")
