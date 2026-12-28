"""Build the static dashboard: data files plus a small vanilla-JS front end.

    ncaab site --out site/

writes:

    site/index.html, app.js, style.css    copied from site_static/
    site/data.json                        ratings, upcoming games, availability
    site/futures.json                     Kalshi prices next to our chances, and the evals
    site/recaps.json                      finished games: score and one-line story
    site/recaps/<espn_id>.json            one game's recap: shots, flow, takeaways
    site/teams/<team_id>.json             one team's profile, history, games, rotation

Everything is computed from the local database: building costs no API calls.
The daily GitHub Actions job (.github/workflows/daily.yml) runs `ncaab daily`,
then this, then publishes the folder to GitHub Pages.
"""

from __future__ import annotations

import json
import math
import shutil
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import duckdb
import pandas as pd

from . import blowout, espn, futures, ingest, lineratings, notes, odds, pbp, players, poy, profile, ratings, recap, schedule, women_futures
from .matchup import MARGIN_SD, Side, latest_as_of, predict

POWER_CONFS = ["ACC", "Big Ten", "Big 12", "SEC", "Big East"]
STATIC = Path(__file__).parent / "site_static"
HISTORY_STEP_DAYS = 7
HISTORY_FIRST_DAYS = 14      # first history point: this many days into the season
GAME_DAYS = 7
# Points of margin lost per 1.0 of missing minute share (see ncaab.absence; `ncaab absence`).
# Measured 2026-12-14 on 839 games this season: k = -0.25 +/- 0.95, no reliable effect,
# so projections ignore missing players. Rerun the measurement as the season grows.
ABSENCE_K = 0.0                # upcoming games shown on the Games tab
ROTATION_MIN_MPG = 5.0


def _clean(x):
    """JSON-safe: NaN -> None, numpy scalars -> Python, dates -> ISO strings."""
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, float):
        return None if math.isnan(x) else x
    if isinstance(x, (datetime, date)):
        return x.isoformat()
    if hasattr(x, "item"):                       # numpy scalar
        return _clean(x.item())
    if x is pd.NaT:
        return None
    return x


def _write(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_clean(obj), separators=(",", ":"), allow_nan=False))


def history(con: duckdb.DuckDBPyConnection, season: int, as_of: date) -> pd.DataFrame:
    """Weekly re-fits back to early season: columns as_of, team_id, rank, adj_em.

    Fits are not saved; each takes well under a second.
    """
    first = ingest.season_window(season)[0] + timedelta(days=HISTORY_FIRST_DAYS)
    dates, d = [], as_of
    while d >= first:
        dates.append(d)
        d -= timedelta(days=HISTORY_STEP_DAYS)
    frames = []
    for d in sorted(dates):
        if d == as_of:
            r = con.execute("SELECT team_id, rank, adj_em FROM ratings WHERE season = ? AND as_of = ?",
                            [season, as_of]).df()
        else:
            r = ratings.fit(con, season, as_of=d).ratings[["team_id", "rank", "adj_em"]].copy()
        r["as_of"] = d
        frames.append(r)
    return pd.concat(frames, ignore_index=True)


def _records(con, season: int, as_of: date) -> pd.DataFrame:
    return con.execute("""
        SELECT t.team_id, sum((t.pts > t.opp_pts)::INT) AS w, sum((t.pts < t.opp_pts)::INT) AS l,
               avg(r.adj_em) AS sos
        FROM team_games t LEFT JOIN ratings r
          ON r.season = t.season AND r.as_of = ? AND r.team_id = t.opponent_id
        WHERE t.season = ? AND t.start_date::DATE <= ?
        GROUP BY t.team_id
    """, [as_of, season, as_of]).df().set_index("team_id")


def _side(r) -> Side:
    return Side(int(r.team_id), r.team, r.conference, int(r["rank"]), r.adj_o, r.adj_d, r.adj_em, r.adj_t)


def project(home: pd.Series, away: pd.Series, fit: dict, neutral: bool,
            lf: lineratings.LineFit | None = None, margin_sd: float = MARGIN_SD,
            league: str = "men") -> dict:
    """Stats-model projection, averaged with line ratings when they exist.

    Margin: the stats margin averaged with the line-rating margin, then widened
    when lopsided (ncaab.blowout). Win probability uses the margin before widening.
    Total: the stats total averaged with the line-fitted total.
    The scores are split around the margin.
    """
    h, a = _side(home), _side(away)
    poss, stats_margin = predict(h, a, fit["avg_eff"], fit["avg_tempo"], fit["hca"], 0 if neutral else 1,
                         margin_sd)
    line = lineratings.line_margin(lf, h.team_id, a.team_id, neutral)
    stats_total = h.pts + a.pts
    line_total = lineratings.line_total(lf, h.team_id, a.team_id)
    total = lineratings.blend_total(stats_total, line_total)
    if line is None:
        margin, win = stats_margin, h.win_prob
    else:
        margin = lineratings.blend(stats_margin, line)
        win = lineratings.win_prob(margin)
    margin = blowout.widen(margin, league)
    return {"home_pts": round((total + margin) / 2, 1), "away_pts": round((total - margin) / 2, 1),
            "home_win": round(win, 3), "margin": round(margin, 1), "total": round(total, 1),
            "possessions": round(poss, 1), "stats_margin": round(stats_margin, 1),
            "line_margin": None if line is None else round(line, 1),
            "stats_total": round(stats_total, 1),
            "line_total": None if line_total is None else round(line_total, 1)}


ASSETS = ("style.css", "model.js", "app.js")


def _version_assets(out: Path) -> None:
    """Point index.html at style.css?v=<hash> etc., so a browser never mixes an old cached
    file with a new one after a deploy (GitHub Pages lets browsers cache for 10 minutes)."""
    import hashlib
    page = (out / "index.html").read_text()
    for name in ASSETS:
        v = hashlib.sha256((out / name).read_bytes()).hexdigest()[:10]
        for attr in ("src", "href"):
            page = page.replace(f'{attr}="{name}"', f'{attr}="{name}?v={v}"')
    (out / "index.html").write_text(page)


def _games(con, season: int, rt: pd.DataFrame, fit: dict, now: datetime, days: int,
           team_id: int | None = None, limit: int | None = None,
           odds_by: dict[int, dict] | None = None, lf: lineratings.LineFit | None = None,
           margin_sd: float = MARGIN_SD, league: str = "men") -> list[dict]:
    q = """SELECT * FROM schedule WHERE season = ? AND start_date >= ? AND start_date < ?"""
    params: list = [season, now - timedelta(hours=3), now + timedelta(days=days)]
    if team_id is not None:
        q += " AND ? IN (home_team_id, away_team_id)"
        params.append(team_id)
    q += " ORDER BY start_date, game_id"
    if limit:
        q += f" LIMIT {int(limit)}"
    out = []
    for g in con.execute(q, params).df().to_dict("records"):
        info = schedule._game(g)
        info["start_utc"] = pd.Timestamp(g["start_date"]).tz_localize("UTC").isoformat()
        info["home_id"], info["away_id"] = g["home_team_id"], g["away_team_id"]
        rated = g["home_team_id"] in rt.index and g["away_team_id"] in rt.index
        if rated:
            hr, ar = rt.loc[g["home_team_id"]], rt.loc[g["away_team_id"]]
            info["home_rank"], info["away_rank"] = int(hr["rank"]), int(ar["rank"])
            info["power"] = bool(hr.conference in POWER_CONFS or ar.conference in POWER_CONFS)
            info["projection"] = project(hr, ar, fit, bool(g["neutral_site"]), lf, margin_sd, league)
        else:
            info["power"], info["projection"] = False, None
        info["odds"] = (odds_by or {}).get(info["game_id"])
        out.append(info)
    return out


def _rotation(con, season: int, as_of: date) -> pd.DataFrame:
    return con.execute("""
        WITH tg AS (SELECT team_id, count(*) AS n, sum(gm) AS mins
                    FROM (SELECT DISTINCT team_id, game_id, coalesce(game_minutes, 40) AS gm
                          FROM player_games WHERE season = ? AND start_date::DATE <= ?)
                    GROUP BY team_id)
        SELECT p.team_id, p.athlete_id, arg_max(p.name, p.start_date) AS name,
               arg_max(p.position, p.start_date) AS position,
               count(*) AS gp, sum(p.starter::INT) AS gs, avg(p.minutes) AS mpg, avg(p.points) AS ppg,
               sum(p.minutes) / tg.mins AS minute_share, max(p.start_date)::DATE AS last_played,
               any_value(tg.n) AS team_games
        FROM player_games p JOIN tg USING (team_id)
        WHERE p.season = ? AND p.start_date::DATE <= ?
        GROUP BY p.team_id, p.athlete_id, tg.mins
    """, [season, as_of, season, as_of]).df()


BRACKET_SIMS = 20_000
BRACKETS = Path(__file__).parents[2] / "brackets"     # brackets/<season>.csv (see ncaab.bracket)


def bracket_page(con: duckdb.DuckDBPyConnection, season: int, as_of: date,
                 brackets: Path = BRACKETS, margin_sd: float = MARGIN_SD) -> dict | None:
    """Advancement odds for this season's bracket when brackets/<season>.csv exists.

    Before the field is set, last season's bracket instead: the odds the model gave
    the day before the tournament (ratings refit through that day), with what
    actually happened. None when neither is available.
    """
    from . import backtest, bracket as br
    path = Path(brackets) / f"{season}.csv"
    actual = None
    if path.exists():                   # a bad file raises: fix it rather than publish no bracket
        b = br.read_csv(path, con, season, as_of)
        s = br.stored_strengths(con, season, as_of)
        lf = lineratings.fit(con, season, as_of)
        mode, shown = "current", season
    else:
        shown = season - 1
        try:
            b, actual = br.from_history(con, shown)
            cut = backtest.pre_tournament_date(con, shown)
            s = br.fitted_strengths(ratings.fit(con, shown, as_of=cut))
            lf = lineratings.fit(con, shown, cut)
        except (LookupError, ValueError):     # last season's tournament isn't stored
            return None
        mode = "past"
    s.line = None if lf is None else lf.ratings
    adv = br.advancement(b, s, BRACKET_SIMS, margin_sd=margin_sd, seed=0)
    rows = []
    for r in adv.itertuples():
        row = {"team_id": int(r.team_id), "team": r.team, "region": r.region, "seed": int(r.seed),
               "rank": int(r.rank), "adj_em": round(float(r.adj_em), 2),
               "odds": [round(float(getattr(r, k)), 4) for k in br.ROUNDS]}
        if actual is not None:
            row["reached"] = int(actual.get(r.team_id, -1))
        rows.append(row)
    return {"mode": mode, "season": shown, "ratings_as_of": s.as_of, "regions": b.regions,
            "line_ratings": lf is not None,
            "rounds": br.ROUNDS, "sims": BRACKET_SIMS, "teams": rows,
            "champion": next((t["team"] for t in rows if t.get("reached") == len(br.ROUNDS) - 1), None)}


def polls_page(con: duckdb.DuckDBPyConnection, season: int, as_of: date) -> dict | None:
    """The latest stored AP poll projection (`ncaab polls`), with past projections scored."""
    from . import pollproj, report
    w = con.execute("SELECT max(for_week_after) FROM poll_projections WHERE season = ?", [season]).fetchall()[0][0]
    if w is None:
        return None
    p = con.execute("""
        SELECT p.*, r.team, r.rank AS our_rank
        FROM poll_projections p LEFT JOIN ratings r
          ON r.team_id = p.team_id AND r.season = p.season AND r.as_of = ?
        WHERE p.season = ? AND p.for_week_after = ? AND p.p_top25 >= 0.005
        ORDER BY p.p_top25 + p.p_top10 + p.p_1 DESC, p.rank_med""", [as_of, season, w]).df()
    poll = con.execute("""SELECT poll_date FROM polls WHERE season = ? AND week = ? AND season_type IN (1, 2)
                          ORDER BY poll_date DESC LIMIT 1""", [season, w]).fetchone()
    teams = [{"id": int(r.team_id), "team": r.team, "ap": int(r.ap_rank) or None,
              "ours": None if pd.isna(r.our_rank) else int(r.our_rank),
              "med": float(r.rank_med), "lo": int(round(r.rank_lo)), "hi": int(round(r.rank_hi)),
              "p25": round(float(r.p_top25), 3), "p10": round(float(r.p_top10), 3), "p1": round(float(r.p_1), 3)}
             for r in p.itertuples() if isinstance(r.team, str)]
    teams.sort(key=lambda t: (t["med"], -t["p25"]))
    due = pollproj.next_poll(con, season, poll[0]) if poll else None
    last = con.execute("SELECT max(poll_date) FROM polls WHERE season = ?", [season]).fetchall()[0][0]
    return {"season": season, "week": int(w), "poll_date": None if not poll else poll[0].date(),
            "due": due and due.date(), "over": bool(last and last.date() >= pollproj.last_poll(season).date()),
            "made_at": p["made_at"].max().isoformat(timespec="minutes") if len(p) else None,
            "teams": teams, "scored": report.poll_scores(con, season)}


def model_page(con: duckdb.DuckDBPyConnection, season: int) -> dict | None:
    """The latest `ncaab report`, plus key numbers from earlier reports for the trend."""
    import json as _json
    from . import report
    row = con.execute("SELECT report FROM model_reports WHERE season = ? ORDER BY run_at DESC LIMIT 1",
                      [season]).fetchone()
    if row is None:
        return None
    return {"report": _json.loads(row[0]), "history": report.history(con, season)}


def build(con: duckdb.DuckDBPyConnection, season: int, out: Path, now: datetime | None = None,
          injuries: list[dict] | None = None, fetch_espn: bool = True,
          notes_path: Path | None = None, brackets: Path = BRACKETS, fetch_odds: bool = True,
          league: str = "men", margin_sd: float = MARGIN_SD) -> dict:
    """Write the site to `out`. Returns a small summary for logging.

    notes_path: the manual injury notes CSV (ncaab.notes). A bad row raises
    notes.NoteError before anything is written.
    league: "men" or "women"; the page shows it and links to the other.
    margin_sd: the spread that turns a margin into a win probability (women's differs).
    """
    now = (now or datetime.now(timezone.utc)).replace(tzinfo=None)    # naive UTC, like the tables
    as_of = latest_as_of(con, season)
    fit = con.execute("SELECT avg_eff, avg_tempo, hca, n_games FROM rating_fits WHERE season = ? AND as_of = ?",
                      [season, as_of]).df().iloc[0].to_dict()
    rt = con.execute("SELECT * FROM ratings WHERE season = ? AND as_of = ?", [season, as_of]).df()
    rt = rt.set_index("team_id", drop=False)
    rec = _records(con, season, as_of)
    hist = history(con, season, as_of)
    prev_date = as_of - timedelta(days=HISTORY_STEP_DAYS)
    prev_rank = hist[hist["as_of"] == prev_date].set_index("team_id")["rank"]
    avail = players.availability(con, season, as_of)
    flags = avail.groupby("team_id").size()
    rot = _rotation(con, season, as_of)
    if injuries is None and fetch_espn:
        injuries = espn.fetch()
    table, mus = profile.adjusted(con, season, as_of)
    lf = lineratings.fit(con, season, as_of)       # None until betting lines are stored
    card_by = players.cards(con, season, as_of)
    allow_by = players.allowed(con, season, as_of)
    luck_by = players.team_luck(con, season, as_of)
    style_by = pbp.team_style(con, season, as_of)
    note_rows = notes.load(notes_path, con, season, as_of, now.date()) if notes_path else []
    note_by = {(n["team_id"], n["key"]): n for n in note_rows}
    rot_names = {(t, notes._norm(n)): n for t, n in zip(rot["team_id"], rot["name"])}
    for n in note_rows:
        n["found"] = (n["team_id"], n["key"]) in rot_names
        n["player"] = rot_names.get((n["team_id"], n["key"]), n["player"])     # box-score spelling

    for col, asc in (("adj_o", False), ("adj_d", True), ("adj_t", False)):
        rt[f"{col}_rank"] = rt[col].rank(ascending=asc, method="min").astype(int)
    rt["sos"] = rec["sos"].reindex(rt.index)
    rt["sos_rank"] = rt["sos"].rank(ascending=False, method="min")

    teams = []
    for r in rt.sort_values("rank").itertuples():
        tid = r.team_id
        w = int(rec["w"].get(tid, 0)); l = int(rec["l"].get(tid, 0))
        teams.append({
            "id": tid, "team": r.team, "conf": r.conference, "power": r.conference in POWER_CONFS,
            "rank": r.rank, "record": f"{w}-{l}", "adj_em": round(r.adj_em, 2),
            "adj_o": round(r.adj_o, 1), "adj_o_rank": r.adj_o_rank,
            "adj_d": round(r.adj_d, 1), "adj_d_rank": r.adj_d_rank,
            "adj_t": round(r.adj_t, 1), "adj_t_rank": r.adj_t_rank,
            "sos": None if pd.isna(r.sos) else round(r.sos, 2),
            "sos_rank": None if pd.isna(r.sos_rank) else int(r.sos_rank),
            "rank_change": None if tid not in prev_rank.index else int(prev_rank[tid] - r.rank),
            "flags": int(flags.get(tid, 0)),
            "lr": None if lf is None or tid not in lf.ratings.index else round(float(lf.ratings[tid]), 2),
            "lt": None if lf is None or lf.tot is None or tid not in lf.tot.index else round(float(lf.tot[tid]), 2),
        })

    # Pinnacle odds: fetch, then match to scheduled games. Fails soft.
    odds_status = odds.refresh(con, now) if fetch_odds else "off"
    sched = con.execute("SELECT game_id, start_date, home_team, away_team FROM schedule "
                        "WHERE season = ? AND start_date >= ? AND start_date < ?",
                        [season, now - timedelta(hours=3), now + timedelta(days=14)]).df()
    odds_by, odds_missed = odds.match(odds.latest(con, now), sched)
    odds_at = odds.last_fetch(con)

    games = _games(con, season, rt, fit, now, GAME_DAYS, odds_by=odds_by, lf=lf, margin_sd=margin_sd,
                   league=league)
    # Who is missing, per team: box-score flags, overridden by your notes for the same player.
    missing = avail[avail["status"].isin(["out", "missed last"])]
    out_names: dict[int, list[dict]] = {}
    for m in missing.itertuples():
        if (m.team_id, notes._norm(m.name)) not in note_by:
            out_names.setdefault(m.team_id, []).append({"name": m.name, "status": m.status})
    for n in note_rows:
        if n["status"] != "available":
            out_names.setdefault(n["team_id"], []).append(
                {"name": n["player"], "status": n["status"], "note": n["note"], "listed": True})
    for g in games:
        g["home_out"] = out_names.get(g["home_id"], [])
        g["away_out"] = out_names.get(g["away_id"], [])

    av = avail.merge(rt[["team_id", "rank", "conference"]].reset_index(drop=True), on="team_id", how="left")
    av["power"] = av["conference"].isin(POWER_CONFS)

    data = {
        "generated_at": now.replace(tzinfo=timezone.utc).isoformat(timespec="minutes"),
        "league": league, "season": season, "as_of": as_of, "n_games": int(fit["n_games"]),
        "hca_points": round(fit["hca"] * fit["avg_tempo"] / 100 * 2, 1),
        "power_confs": POWER_CONFS,
        "model": {"avg_eff": fit["avg_eff"], "avg_tempo": fit["avg_tempo"], "hca": fit["hca"],
                  "margin_sd": margin_sd, "mus": {k: round(float(v), 5) for k, v in mus.items()},
                  "absence_k": ABSENCE_K,
                  "line_hca": None if lf is None else round(lf.hca, 3), "line_weight": lineratings.WEIGHT,
                  "blend_sd": lineratings.BLEND_SD, "line_games": 0 if lf is None else lf.n_games,
                  "tot_mu": None if lf is None or lf.tot_mu is None else round(lf.tot_mu, 3),
                  "tot_weight": lineratings.TOT_WEIGHT,
                  "stretch_c": blowout.STRETCH[league][0], "stretch_k": blowout.STRETCH[league][1],
                  "pass_through": players.PASS_THROUGH, "n_teams": len(allow_by)},
        "teams": teams, "games": games,
        "availability": av.drop(columns=["conference"]).to_dict("records"),
        "espn_injuries": injuries,          # None = feed unreachable, [] = feed lists nobody
        "notes": [{k: v for k, v in n.items() if k != "key"} for n in note_rows],
        "schedule_age_days": schedule.age_days(con, season),
        "odds": {"book": "Pinnacle", "games": len(odds_by),
                 "fetched_at": None if odds_at is None else
                 odds_at.replace(tzinfo=timezone.utc).isoformat(timespec="minutes")},
    }
    out = Path(out)
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(STATIC, out)
    _version_assets(out)
    _write(out / "data.json", data)
    bk = bracket_page(con, season, as_of, brackets, margin_sd)
    _write(out / "bracket.json", bk)
    pp = polls_page(con, season, as_of)
    if pp is not None:
        _write(out / "polls.json", pp)
    mp = model_page(con, season)
    if mp is not None:
        _write(out / "model.json", mp)
    fp = (futures if league == "men" else women_futures).page(con, season)
    if fp is not None:
        if league == "men":
            fp["awards"] = poy.page(con, season)
        _write(out / "futures.json", fp)

    # Recaps of finished games (ESPN play-by-play). A game's file is only written when stored.
    rc_index, rc_pages, rc_failed = recap.pages(con, season, as_of, table, mus, rt, fit)
    recap_of: dict[int, list[tuple[date, int | None, str]]] = {}      # team -> (day, opponent or None, game)
    if rc_index:
        for g in rc_index:
            g["power"] = any(t["id"] in rt.index and rt.at[t["id"], "conference"] in POWER_CONFS for t in g["teams"])
            for t, o in (g["teams"], g["teams"][::-1]):
                recap_of.setdefault(t["id"], []).append((g["date"], o["id"], g["id"]))
        _write(out / "recaps.json", rc_index)
        for gid, r in rc_pages.items():
            _write(out / "recaps" / f"{gid}.json", r)

    def recap_id(a: int, b: int, day: date) -> str | None:
        # Our dates are UTC and ESPN's are US Eastern, so ours can be a day later.
        # A non-D1 opponent has no id in a recap.
        opp = b if b in rt.index else None
        return next((gid for d, o, gid in recap_of.get(a, []) if o == opp and 0 <= (day - d).days <= 1), None)

    hist_by = {k: g.sort_values("as_of") for k, g in hist.groupby("team_id")}
    avg_poss = dict(con.execute("SELECT team_id, avg(poss) FROM d1_team_games WHERE season = ? "
                                "AND start_date::DATE <= ? GROUP BY 1", [season, as_of]).fetchall())
    rot_by = {k: g.sort_values("mpg", ascending=False) for k, g in rot.groupby("team_id")}
    avail_by = {k: g for k, g in avail.groupby("team_id")}
    for r in teams:
        tid = r["id"]
        prof = profile.team_profile(con, season, as_of, tid, table)
        status = avail_by[tid].set_index("athlete_id")["status"] if tid in avail_by else pd.Series(dtype=str)
        roster = []
        if tid in rot_by:
            for p in rot_by[tid].itertuples():
                if p.mpg < ROTATION_MIN_MPG and p.athlete_id not in status.index:
                    continue
                roster.append({"name": p.name, "pos": p.position or "", "gp": int(p.gp), "gs": int(p.gs),
                               "mpg": round(p.mpg, 1), "ppg": round(p.ppg, 1),
                               "minute_share": round(p.minute_share, 3),
                               "last_played": pd.Timestamp(p.last_played).date(),
                               "team_games": p.team_games, "status": status.get(p.athlete_id),
                               **({"note_status": nt["status"], "note": nt["note"]}
                                  if (nt := note_by.get((tid, notes._norm(p.name)))) else {})})
        results = con.execute("""
            SELECT start_date::DATE AS date, opponent_id, opponent, is_home, neutral_site, pts, opp_pts
            FROM team_games WHERE season = ? AND team_id = ? AND start_date::DATE <= ?
            ORDER BY start_date DESC LIMIT 12
        """, [season, tid, as_of]).df()
        res = []
        for g in results.itertuples():
            res.append({"date": pd.Timestamp(g.date).date(), "opp": g.opponent, "opp_id": g.opponent_id,
                        "opp_rank": int(rt.loc[g.opponent_id, "rank"]) if g.opponent_id in rt.index else None,
                        "site": "N" if g.neutral_site else ("H" if g.is_home else "A"),
                        "pts": g.pts, "opp_pts": g.opp_pts,
                        "recap": recap_id(tid, g.opponent_id, pd.Timestamp(g.date).date())})
        h = hist_by.get(tid)
        cards = [{**k, "status": status.get(k["athlete_id"]),
                  **({"note_status": nt["status"], "note": nt["note"]}
                     if (nt := note_by.get((tid, notes._norm(k["name"])))) else {})}
                 for k in card_by.get(tid, [])]
        _write(out / "teams" / f"{tid}.json", {
            **r, "profile": prof,
            "history": [] if h is None else h[["as_of", "rank", "adj_em"]].round(2).to_dict("records"),
            "upcoming": _games(con, season, rt, fit, now, 200, team_id=tid, limit=6, odds_by=odds_by, lf=lf,
                               margin_sd=margin_sd, league=league),
            "results": res, "rotation": roster, "players": cards, "allowed": allow_by.get(tid), "luck": luck_by.get(tid), "style": style_by.get(tid),
            "avg_poss": None if tid not in avg_poss else round(float(avg_poss[tid]), 2),
        })
    return {"teams": len(teams), "games": len(games), "flags": len(avail),
            "espn": None if injuries is None else len(injuries), "notes": len(note_rows),
            "bracket": None if bk is None else f"{bk['mode']} {bk['season']}",
            "poll_projection": None if pp is None else f"after week {pp['week']}",
            "model_report": mp is not None,
            "recaps": len(rc_index), "recaps_failed": rc_failed,
            "futures": 0 if fp is None else len(fp["markets"]),
            "notes_unmatched": [f"{n['team']}: {n['player']}" for n in note_rows if not n["found"]],
            "odds": odds_status, "odds_matched": len(odds_by), "odds_unmatched": odds_missed,
            "line_games": 0 if lf is None else lf.n_games,
            "as_of": str(as_of)}
