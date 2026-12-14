"""Monte Carlo NCAA tournament simulator.

Bracket file (CSV, header `region,seed,team`):

    region,seed,team
    East,1,Duke
    East,16,American
    East,16,Mount St. Mary's      <- two teams on one seed line = First Four game
    East,8,Mississippi St
    ...

- Exactly 4 regions. The order in which regions first appear sets the Final
  Four: region 1 plays region 2, region 3 plays region 4.
- Each region needs seeds 1-16, with one team per seed or two (a First Four game).
- Row order inside a region does not matter: teams are placed in the standard
  bracket order 1-16, 8-9, 5-12, 4-13, 6-11, 3-14, 7-10, 2-15.

Simulation: every game is a coin flip weighted by the matchup win probability
at a neutral site (matchup.predict's formula, vectorized into a team-by-team
matrix). Each simulated tournament plays every round; counting how often each
team reaches each round gives its advancement probabilities.
"""

from __future__ import annotations

import csv
import math
import re
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from . import matchup
from .matchup import MARGIN_SD

SEED_ORDER = [1, 16, 8, 9, 5, 12, 4, 13, 6, 11, 3, 14, 7, 10, 2, 15]
# Round k column = probability of reaching that round (winning k-1 main-draw games).
ROUNDS = ["R64", "R32", "S16", "E8", "F4", "Final", "Champ"]


@dataclass
class Bracket:
    regions: list[str]                 # Final Four pairs: regions[0] v [1], [2] v [3]
    teams: pd.DataFrame                # one row per team: team_id, team, region, seed
    slots: list[list[int]] = field(default_factory=list)  # 64 slots of row indices in `teams`

    def __post_init__(self):
        if not self.slots:
            self.slots = _slots(self.teams, self.regions)


def _slots(teams: pd.DataFrame, regions: list[str]) -> list[list[int]]:
    if len(regions) != 4:
        raise ValueError(f"need exactly 4 regions, got {len(regions)}: {regions}")
    slots = []
    for reg in regions:
        for seed in SEED_ORDER:
            idx = teams.index[(teams["region"] == reg) & (teams["seed"] == seed)].tolist()
            if len(idx) not in (1, 2):
                raise ValueError(f"{reg} seed {seed}: need 1 team (or 2 for a First Four "
                                 f"game), got {len(idx)}")
            slots.append(idx)
    return slots


def read_csv(path: str | Path, con: duckdb.DuckDBPyConnection, season: int, as_of: date) -> Bracket:
    """Read a bracket file and resolve team names against the stored ratings."""
    rows, regions = [], []
    with open(path, newline="") as fh:
        for i, r in enumerate(csv.DictReader(fh), start=2):
            try:
                reg, seed, name = r["region"].strip(), int(r["seed"]), r["team"].strip()
            except (KeyError, TypeError, ValueError) as e:
                raise ValueError(f"{path}:{i}: need columns region,seed,team ({e})") from None
            if reg not in regions:
                regions.append(reg)
            try:
                tid = matchup.find_team(con, season, as_of, name)
            except LookupError as e:
                raise ValueError(f"{path}:{i}: {e}") from None
            rows.append({"team_id": tid, "region": reg, "seed": seed})
    teams = pd.DataFrame(rows)
    dup = teams[teams["team_id"].duplicated()]
    if len(dup):
        raise ValueError(f"team listed twice: team_id {dup['team_id'].tolist()}")
    return Bracket(regions, teams)


def write_csv(b: Bracket, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["region", "seed", "team"])
        for s in b.slots:
            for i in s:
                t = b.teams.loc[i]
                w.writerow([t["region"], int(t["seed"]), t["team"]])


# --- Ratings and win probabilities -------------------------------------------

@dataclass
class Strengths:
    ratings: pd.DataFrame   # indexed by team_id: team, adj_o, adj_d, adj_t, adj_em, rank
    avg_eff: float
    avg_tempo: float
    as_of: date
    line: pd.Series | None = None   # team_id -> line rating (ncaab.lineratings); blended when set


def stored_strengths(con: duckdb.DuckDBPyConnection, season: int, as_of: date | None = None) -> Strengths:
    """Ratings saved by `ncaab ratings` (latest as_of by default)."""
    as_of = as_of or matchup.latest_as_of(con, season)
    fit = con.execute("SELECT avg_eff, avg_tempo FROM rating_fits WHERE season = ? AND as_of = ?",
                      [season, as_of]).fetchall()
    if not fit:
        raise LookupError(f"no ratings stored for season {season} as of {as_of}")
    r = con.execute("SELECT team_id, team, rank, adj_o, adj_d, adj_em, adj_t FROM ratings "
                    "WHERE season = ? AND as_of = ?", [season, as_of]).df().set_index("team_id")
    return Strengths(r, float(fit[0][0]), float(fit[0][1]), as_of)


def fitted_strengths(f) -> Strengths:
    """Strengths from an in-memory ratings.Fit (used by the backtest; not saved)."""
    return Strengths(f.ratings.set_index("team_id"), f.avg_eff, f.avg_tempo, f.as_of)


def win_matrix(s: Strengths, team_ids, margin_sd: float = MARGIN_SD) -> np.ndarray:
    """P[i, j] = probability team i beats team j at a neutral site.

    With line ratings (s.line), each margin is averaged with the line-rating gap
    and BLEND_SD replaces margin_sd; a pair with a team lacking a line rating
    keeps the stats margin.
    """
    from . import lineratings
    r = s.ratings.loc[list(team_ids)]
    o, d, t = (r[c].to_numpy() for c in ("adj_o", "adj_d", "adj_t"))
    poss = t[:, None] + t[None, :] - s.avg_tempo
    margin = (o[:, None] + d[None, :] - o[None, :] - d[:, None]) * poss / 100
    if s.line is None:
        return 0.5 * np.vectorize(math.erfc)(-margin / margin_sd / math.sqrt(2))
    lr = s.line.reindex(list(team_ids)).to_numpy(dtype=float)
    gap = lr[:, None] - lr[None, :]
    w = lineratings.WEIGHT
    margin = np.where(np.isnan(gap), margin, (1 - w) * margin + w * np.nan_to_num(gap))
    return 0.5 * np.vectorize(math.erfc)(-margin / lineratings.BLEND_SD / math.sqrt(2))


# --- Simulation --------------------------------------------------------------

def simulate(b: Bracket, P: np.ndarray, n: int = 20_000, seed: int | None = 0) -> np.ndarray:
    """Return reach[i, k] = share of simulations in which team i reached ROUNDS[k].

    P is indexed by row position in b.teams.
    """
    rng = np.random.default_rng(seed)
    n_teams = len(b.teams)
    reach = np.zeros((n_teams, len(ROUNDS)))

    # First Four: slots with two teams play a game; the winner takes the slot.
    cur = np.empty((n, 64), dtype=np.int64)
    for k, s in enumerate(b.slots):
        if len(s) == 1:
            cur[:, k] = s[0]
        else:
            a, c = s
            cur[:, k] = np.where(rng.random(n) < P[a, c], a, c)

    for k in range(len(ROUNDS)):
        reach[:, k] = np.bincount(cur.ravel(), minlength=n_teams) / n
        if cur.shape[1] == 1:
            break
        a, c = cur[:, 0::2], cur[:, 1::2]
        cur = np.where(rng.random(a.shape) < P[a, c], a, c)
    return reach


def advancement(b: Bracket, s: Strengths, n: int = 20_000, margin_sd: float = MARGIN_SD,
                seed: int | None = 0) -> pd.DataFrame:
    P = win_matrix(s, b.teams["team_id"], margin_sd)
    reach = simulate(b, P, n, seed)
    r = s.ratings.loc[b.teams["team_id"]]
    out = b.teams[["team_id", "region", "seed"]].copy()
    out.insert(1, "team", r["team"].to_numpy())
    out["rank"] = r["rank"].to_numpy()
    out["adj_em"] = r["adj_em"].to_numpy()
    for k, name in enumerate(ROUNDS):
        out[name] = reach[:, k]
    return out.sort_values(["Champ", "Final", "F4", "E8"], ascending=False).reset_index(drop=True)


def picks(b: Bracket, adv: pd.DataFrame) -> list[list[str]]:
    """Fill the bracket: each game goes to the team more likely to reach the next round.

    Returns the winners of each round, from the round of 64 to the champion.
    Using advancement probability (not the single-game probability) keeps the
    picks consistent: a team picked to win the title is picked in every game.
    """
    p = adv.set_index("team_id")
    tid = b.teams["team_id"]
    cur = []
    for s in b.slots:   # First Four
        ids = [tid[i] for i in s]
        cur.append(max(ids, key=lambda t: p.at[t, "R64"]))
    rounds = []
    for k in range(1, len(ROUNDS)):
        col = ROUNDS[k]
        cur = [max(cur[i], cur[i + 1], key=lambda t: p.at[t, col]) for i in range(0, len(cur), 2)]
        rounds.append([p.at[t, "team"] for t in cur])
    return rounds


# --- Past tournaments from stored data ---------------------------------------

_REGION = re.compile(r"- (\w+) Region -")


def from_history(con: duckdb.DuckDBPyConnection, season: int) -> tuple[Bracket, pd.Series]:
    """Rebuild a past bracket from stored NCAA games (seeds and regions are in the raw JSON).

    Returns (bracket, reached): reached[team_id] = index into ROUNDS of the
    furthest round the team actually reached (-1 = lost in the First Four).
    """
    g = con.execute("""
        SELECT t.game_id, t.team_id, t.team, t.opponent_id, t.start_date, t.pts, t.opp_pts,
               (r.payload->>'teamSeed')::INT AS seed, r.payload->>'notes' AS notes
        FROM team_games t JOIN raw_game_teams r USING (game_id, team_id)
        WHERE t.season = ? AND t.tournament = 'NCAA'
    """, [season]).df()
    if g.empty:
        raise ValueError(f"no NCAA tournament games stored for season {season}")
    g["region"] = g["notes"].str.extract(_REGION, expand=False)
    g["first_four"] = g["notes"].str.contains("First Four")

    teams = (g.dropna(subset=["region"]).sort_values("start_date")
              .groupby("team_id").agg(team=("team", "last"), region=("region", "first"),
                                      seed=("seed", "first")).reset_index())

    # Final Four pairing: regions whose champions met in the national semifinals.
    ff = g[g["notes"].str.contains("Final Four") & (g["team_id"] < g["opponent_id"])]
    reg = teams.set_index("team_id")["region"]
    regions = []
    for r in ff.itertuples():
        regions += [reg[r.team_id], reg[r.opponent_id]]
    if len(set(regions)) != 4:
        raise ValueError(f"season {season}: could not determine the Final Four pairing")

    b = Bracket(regions, teams)
    main = g[~g["first_four"]]
    wins = (main["pts"] > main["opp_pts"]).groupby(main["team_id"]).sum()
    reached = pd.Series(-1, index=teams["team_id"])
    in_main = main["team_id"].unique()
    reached[in_main] = wins.reindex(in_main).fillna(0).astype(int).to_numpy()
    _check_tree(b, main)
    return b, reached


_ROUND_NOTES = {"1st Round": 1, "2nd Round": 2, "Sweet 16": 3, "Elite 8": 4,
                "Final Four": 5, "National Championship": 6}


def _check_tree(b: Bracket, main: pd.DataFrame) -> None:
    """Every actual main-draw game must sit at the bracket level its round implies.

    Slots x and y (0-63) first meet in round L = bit_length(x XOR y):
    1 = round of 64 neighbors, ..., 6 = the final.
    """
    pos = {}
    for k, s in enumerate(b.slots):
        for i in s:
            pos[b.teams.at[i, "team_id"]] = k
    for r in main[main["team_id"] < main["opponent_id"]].itertuples():
        rnd = next((v for k, v in _ROUND_NOTES.items() if k in r.notes), None)
        level = (pos[r.team_id] ^ pos[r.opponent_id]).bit_length()
        if rnd is None or level != rnd:
            raise ValueError(f"bracket rebuild mismatch at game {r.game_id}: "
                             f"{r.notes!r} but bracket level {level}")


# --- Backtest ----------------------------------------------------------------

def backtest(con: duckdb.DuckDBPyConnection, seasons: list[int], n: int = 20_000,
             margin_sd: float = MARGIN_SD) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Simulate past tournaments from ratings frozen the day before the First Four.

    Returns (per-round scores, per-season champion summary).
    """
    from . import backtest as bt, ratings
    rows, champs = [], []
    for season in seasons:
        b, reached = from_history(con, season)
        f = ratings.fit(con, season, as_of=bt.pre_tournament_date(con, season))
        adv = advancement(b, fitted_strengths(f), n, margin_sd)
        act = reached.reindex(adv["team_id"]).to_numpy()
        for k in range(1, len(ROUNDS)):
            p = adv[ROUNDS[k]].to_numpy()
            y = (act >= k).astype(float)
            slots = 64 >> k
            base = np.full_like(p, slots / 64)  # know-nothing: every R64 team equal
            m = act >= 0                        # teams in the main draw
            rows.append({"season": season, "round": ROUNDS[k], "teams": int(y.sum()),
                         "expected": p.sum(), "brier": np.mean((p[m] - y[m]) ** 2),
                         "brier_equal": np.mean((base[m] - y[m]) ** 2)})
        champ = adv.loc[act == 6].iloc[0]
        champs.append({"season": season, "champion": champ["team"], "seed": int(champ["seed"]),
                       "title_prob": champ["Champ"],
                       "model_rank": int((adv["Champ"] > champ["Champ"]).sum() + 1),
                       "favorite": adv.iloc[0]["team"], "favorite_prob": adv.iloc[0]["Champ"]})
    return pd.DataFrame(rows), pd.DataFrame(champs)
