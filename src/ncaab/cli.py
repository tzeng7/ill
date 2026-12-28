"""Command line: `uv run ncaab <command>`."""

from __future__ import annotations

import argparse
import os
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from dotenv import load_dotenv

from ncaab import db, ingest
from ncaab.site import POWER_CONFS


POLL_HISTORY_FROM = 2022     # past AP polls train the poll projection


def current_season(today: date | None = None) -> int:
    """Season label for a date. Games from Aug-Dec belong to the next year's season."""
    today = today or date.today()
    return today.year + 1 if today.month >= 8 else today.year


def monthly_limit() -> int:
    return int(os.environ.get("NCAAB_MONTHLY_LIMIT", "1000"))


def _source():
    from ncaab.client import CbbdSource, MissingApiKey
    try:
        return CbbdSource()
    except MissingApiKey as e:
        sys.exit(f"error: {e}")


def _check_budget(con, needed: int, force: bool, out=sys.stdout) -> None:
    used = ingest.calls_this_month(con)
    limit = monthly_limit()
    print(f"API calls: {used} used this month, about {needed} needed, limit {limit}.", file=out)
    if used + needed > limit and not force:
        sys.exit("error: this would exceed the monthly limit. Use fewer seasons or pass --force.")


def cmd_init(args) -> None:
    con = db.connect()
    print(f"Database ready at {db.db_path()}")
    con.close()


def cmd_backfill(args) -> None:
    seasons = list(range(args.first, args.last + 1))
    needed = ingest.planned_calls(seasons)
    if args.dry_run:
        for s in seasons:
            start, end = ingest.season_window(s)
            n = len(list(ingest.windows(start, end))) + 1
            print(f"season {s}: {start} -> {end}, {n} calls")
        print(f"total: {needed} calls (before any window splitting)")
        return
    con = db.connect()
    _check_budget(con, needed, args.force)
    api = _source()
    for s in seasons:
        print(f"season {s}")
        n_teams = ingest.ingest_teams(api, con, s)
        print(f"  {n_teams} teams")
        start, end = ingest.season_window(s)
        end = min(end, date.today() + timedelta(days=1))
        if start >= end:
            print("  season has not started")
            continue
        r = ingest.ingest_range(api, con, start, end, progress=True)
        print(f"  done: {r.rows_stored} team-game rows from {r.calls} calls")
    con.close()


def cmd_update(args) -> None:
    con = db.connect()
    end = date.today() + timedelta(days=1)
    start = end - timedelta(days=args.days + 1)
    _check_budget(con, len(list(ingest.windows(start, end))), args.force)
    api = _source()
    r = ingest.ingest_range(api, con, start, end, progress=True)
    print(f"update {start} -> {end}: {r.rows_stored} rows stored, "
          f"{r.rows_skipped_incomplete} unfinished games skipped, {r.calls} calls")
    con.close()




BOX_GAP_DAYS = 7       # a past season's box scores are complete when they reach its last week


def _last_date(con, sql: str, season: int):
    v = con.execute(sql, [season]).fetchall()[0][0]
    return None if v is None else v.date()


def cmd_players(args) -> None:
    from ncaab import players
    con = db.connect()
    start = args.first or ingest.season_window(args.season)[0]
    end = args.last or date.today()
    _check_budget(con, players.planned_calls(start, end), args.force)
    n = players.fetch(_source(), con, start, end)
    print(f"players {start} -> {end}: {n} player rows stored")
    con.close()


def cmd_availability(args) -> None:
    from ncaab import matchup, players
    con = db.connect()
    a = players.availability(con, args.season)
    if args.team:
        try:
            tid = matchup.find_team(con, args.season, matchup.latest_as_of(con, args.season), args.team)
        except LookupError as e:
            sys.exit(f"error: {e}")
        a = a[a["team_id"] == tid]
    elif not args.all:
        confs = con.execute("SELECT team_id FROM teams WHERE season = ? AND conference IN "
                            f"({','.join('?' * len(POWER_CONFS))})", [args.season, *POWER_CONFS]).df()
        a = a[a["team_id"].isin(confs["team_id"])]
    con.close()
    if a.empty:
        print("no flagged rotation players")
        return
    cols = ["team", "name", "status", "missed", "avg_min", "recent_min", "minute_share", "last_played"]
    print(a[cols].to_string(index=False))


def cmd_absence(args) -> None:
    from ncaab import absence
    con = db.connect()
    r = absence.measure(con, args.season, args.start, args.end)
    con.close()
    print(f"season {args.season}, games {args.start} to {args.end}, ratings refit before each game day")
    print(f"games scored: {r.n_games}; with a missing rotation player on either side: {r.n_with_absence}")
    print(f"k = {r.k:+.2f} +/- {r.se:.2f} points of margin lost per 1.0 of missing minute share")
    print(f"error on games with an absence: {r.rmse_base:.2f} model alone, {r.rmse_adjusted:.2f} adjusted (out of sample)")
    if r.k > 2 * r.se and r.rmse_adjusted < r.rmse_base:
        print(f"-> the effect is real here: set ABSENCE_K = {r.k:.1f} in src/ncaab/site.py")
    else:
        print("-> no reliable effect: keep ABSENCE_K = 0 (projections ignore missing players)")


def cmd_site(args) -> None:
    from ncaab import settings, site, women
    if args.women:
        settings.activate("women")
    con = db.connect(women.DB_PATH if args.women else None)
    season = args.season
    if con.execute("SELECT count(*) FROM rating_fits WHERE season = ?", [season]).fetchall()[0][0] == 0:
        latest = con.execute("SELECT max(season) FROM rating_fits").fetchall()[0][0]
        if latest is None:
            sys.exit("error: no ratings stored; run `ncaab daily` or `ncaab ratings` first")
        print(f"no ratings for season {season} yet; building season {latest}", file=sys.stderr)
        season = latest
    from ncaab import notes
    try:
        if args.women:      # no injury feed, odds or notes for women; its own bracket folder
            s = site.build(con, season, Path(args.out), fetch_espn=False, fetch_odds=False,
                           brackets=site.BRACKETS / "w", league="women", margin_sd=women.MARGIN_SD)
        else:
            s = site.build(con, season, Path(args.out), fetch_espn=not args.no_espn, notes_path=Path(args.notes),
                           fetch_odds=not args.no_odds)
    except notes.NoteError as e:
        sys.exit(f"error in injury notes: {e}")
    except ValueError as e:
        sys.exit(f"error in bracket file: {e}")
    finally:
        con.close()
    espn = "unreachable" if s["espn"] is None else f"{s['espn']} listed"
    print(f"site -> {args.out}: {s['teams']} teams, {s['games']} games in the next {site.GAME_DAYS} days, "
          f"{s['flags']} availability flags, {s['notes']} injury notes, ESPN injuries {espn}, "
          f"bracket {s['bracket'] or 'none'}, "
          f"ratings as of {s['as_of']}")
    print(f"game recaps: {s['recaps']}")
    if s["recaps_failed"]:
        print(f"warning: {len(s['recaps_failed'])} games could not be recapped: {', '.join(s['recaps_failed'][:10])}", file=sys.stderr)
    for u in s["notes_unmatched"]:
        print(f"warning: injury note for a player not in the box scores: {u}", file=sys.stderr)
    print(f"Pinnacle odds: {s['odds']}; {s['odds_matched']} games matched")
    if s["odds_unmatched"]:
        print(f"note: {len(s['odds_unmatched'])} odds games not matched to the schedule: "
              + "; ".join(s["odds_unmatched"][:15]), file=sys.stderr)


def cmd_women_daily(args) -> None:
    """Women's games, schedule and ratings from the sportsdataverse files. No API calls."""
    import tempfile
    from ncaab import settings, women
    settings.activate("women")
    con = db.connect(women.DB_PATH)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            if args.history:
                for season, rows in women.load_history(con, args.history, args.season - 2, Path(tmp)).items():
                    print(f"women: history season {season}: {rows} rows")
            r = women.daily(con, args.season, Path(tmp))
        _polls_soft(con, "women", args.season)
    finally:
        con.close()
    if "prev_rows" in r:
        print(f"women: bootstrap season {args.season - 1}: {r['prev_rows']} rows")
    if "players_failed" in r:
        print(f"warning: women's player box scores not refreshed ({r['players_failed']}); "
              "ratings start from the ones stored", file=sys.stderr)
    print(f"women: {r['rows']} game rows, {r['schedule']} scheduled games"
          + (f", ratings through {r['as_of']} ({r['games']} games)" if "as_of" in r else ", nothing to rate yet"))


def cmd_daily(args) -> None:
    """Everything the always-on dashboard needs, in one run (see .github/workflows)."""
    if args.women:
        return cmd_women_daily(args)
    from ncaab import players, ratings
    con = db.connect()
    season, today = args.season, date.today()
    s_start, s_end = ingest.season_window(season)
    api = None

    def source():
        nonlocal api
        api = api or _source()
        return api

    # 1. Last season, once: it feeds the preseason prior and the home-court prior.
    prev = season - 1
    if con.execute("SELECT count(*) FROM team_games WHERE season = ?", [prev]).fetchall()[0][0] == 0:
        p0, p1 = ingest.season_window(prev)
        _check_budget(con, len(list(ingest.windows(p0, p1))) + 1, args.force)
        ingest.ingest_teams(source(), con, prev)
        r = ingest.ingest_range(source(), con, p0, p1)
        print(f"bootstrap season {prev}: {r.rows_stored} rows, {r.calls} calls")
    if con.execute("SELECT count(*) FROM rating_fits WHERE season = ?", [prev]).fetchall()[0][0] == 0:
        ratings.save(con, ratings.fit(con, prev))
    if con.execute("SELECT count(*) FROM teams WHERE season = ?", [season]).fetchall()[0][0] == 0:
        _check_budget(con, 1, args.force)
        ingest.ingest_teams(source(), con, season)

    # 1a. Older seasons, once (--history): the weekly tuning job and the AP poll model
    #     learn from them, and their final fits feed the home-court prior. About 25 calls each.
    #     Optional: over the call budget or failing, it waits for a later run.
    for s in range(args.history or season, prev):
        try:
            if con.execute("SELECT count(*) FROM team_games WHERE season = ?", [s]).fetchall()[0][0] == 0:
                p0, p1 = ingest.season_window(s)
                _check_budget(con, len(list(ingest.windows(p0, p1))) + 1, args.force)
                ingest.ingest_teams(source(), con, s)
                r = ingest.ingest_range(source(), con, p0, p1)
                print(f"history season {s}: {r.rows_stored} rows, {r.calls} calls")
            if con.execute("SELECT count(*) FROM rating_fits WHERE season = ?", [s]).fetchall()[0][0] == 0:
                ratings.save(con, ratings.fit(con, s))
        except (SystemExit, Exception) as e:
            print(f"warning: history season {s} not loaded ({e}); later runs retry", file=sys.stderr)
            break

    # 2. Games since the last stored one (2-day overlap catches late corrections).
    end = min(today + timedelta(days=1), s_end)
    last = _last_date(con, "SELECT max(start_date) FROM team_games WHERE season = ?", season)
    start = max(s_start, last - timedelta(days=2)) if last else s_start
    if start <= end:
        _check_budget(con, len(list(ingest.windows(start, end))), args.force)
        r = ingest.ingest_range(source(), con, start, end)
        print(f"games {start} -> {end}: {r.rows_stored} rows, {r.calls} calls")

    # 3. Player box scores, same catch-up rule.
    last = _last_date(con, "SELECT max(start_date) FROM player_games WHERE season = ?", season)
    start = max(s_start, last - timedelta(days=2)) if last else s_start
    if start <= end:
        _check_budget(con, players.planned_calls(start, end), args.force)
        n = players.fetch(source(), con, start, end)
        print(f"players {start} -> {end}: {n} rows")

    # 3a. Past seasons' box scores, once (about 24 calls a season): last season's for the
    #     player pages and for where this year's players came from (ratings.roster_start);
    #     older ones (--history) so the poll model and tuning see ratings built the same
    #     way. Optional: without them teams start from their own last season. A season cut
    #     short resumes where it stopped.
    loaded = set()
    for s in range(prev, (args.history or prev) - 1, -1):       # the most needed season first
        try:
            have = _last_date(con, "SELECT max(start_date) FROM player_games WHERE season = ?", s)
            played = _last_date(con, "SELECT max(start_date) FROM team_games WHERE season = ?", s)
            if played is None or (have and have >= played - timedelta(days=BOX_GAP_DAYS)):
                continue
            p0, p1 = ingest.season_window(s)
            p0 = max(p0, have - timedelta(days=2)) if have else p0
            _check_budget(con, players.planned_calls(p0, p1), args.force)
            n = players.fetch(source(), con, p0, p1)
            loaded.add(s)
            print(f"players season {s}: {n} rows")
        except (SystemExit, Exception) as e:
            if s == prev and isinstance(e, SystemExit):
                raise
            print(f"warning: season {s} box scores not loaded ({type(e).__name__}: {e}); later runs retry",
                  file=sys.stderr)
            break
    # A past season's stored final ratings depend on its own and the previous season's box scores.
    for s in sorted({s for p in loaded for s in (p, p + 1)}):
        if s < season and con.execute("SELECT count(*) FROM rating_fits WHERE season = ?", [s]).fetchall()[0][0]:
            ratings.save(con, ratings.fit(con, s))

    # 3b. Betting lines for the line-fitted ratings: last season once (the starting
    #     point), then this season since the last stored game with a line. Optional:
    #     a failure leaves the site on the stats model alone.
    from ncaab import lines as ln
    try:
        if con.execute("SELECT count(*) FROM lines WHERE season = ?", [prev]).fetchall()[0][0] == 0:
            _check_budget(con, ln.planned_calls([prev]), args.force)
            c, r = ln.ingest_season(source(), con, prev)
            print(f"lines season {prev}: {r} rows, {c} calls")
        last = _last_date(con, "SELECT max(start_date) FROM lines WHERE season = ? "
                          "AND start_date <= current_timestamp", season)
        start = max(s_start, last - timedelta(days=2)) if last else s_start
        if start <= end:
            spans = list(ingest.windows(start, end, days=ln.WINDOW_DAYS))
            _check_budget(con, len(spans), args.force)
            calls = rows = 0
            for ws, we in spans:
                c, r = ln.fetch_window(source(), con, ws, we)
                calls, rows = calls + c, rows + r
            print(f"lines {start} -> {end}: {rows} rows, {calls} calls")
    except SystemExit:
        raise
    except Exception as e:
        print(f"warning: betting lines not updated ({type(e).__name__}); projections use the stats model alone "
              "where line ratings are missing", file=sys.stderr)

    # 3c. ESPN play-by-play (shot locations, pace, transition). No CBBD calls. Optional:
    #     a failure leaves the style numbers as they were.
    from ncaab import pbp
    try:
        start = pbp.catch_up_from(con, season, s_start)
        if start <= end:
            eve = pbp.opening_night(con, season, s_start)
            if eve:
                print(f"play-by-play {eve}: {pbp.refresh(con, season, eve, eve, budget_s=300)[0]} opening-night games from ESPN")
            n, days = pbp.refresh(con, season, start, min(end, today))
            print(f"play-by-play {start} -> {min(end, today)}: {n} games from ESPN ({days} days scanned)")
    except Exception as e:
        print(f"warning: play-by-play not updated ({type(e).__name__}); style numbers unchanged", file=sys.stderr)

    # 4. Ratings with today's data, and the schedule if it is stale.
    if con.execute("SELECT count(*) FROM team_games WHERE season = ?", [season]).fetchall()[0][0] == 0:
        print(f"no season {season} games yet; nothing to rate")
        con.close()
        return
    f = ratings.fit(con, season)
    ratings.save(con, f)
    print(f"ratings through {f.as_of}: {f.n_games} games")
    _ensure_schedule(con, season, args.force)
    _polls_soft(con, "men", season)
    con.close()


def _polls_soft(con, league: str, season: int) -> None:
    """AP polls for the poll projection. Optional: a failure leaves the stored polls."""
    try:
        refresh_polls(con, league, season)
    except Exception as e:
        print(f"warning: {league} AP polls not updated ({type(e).__name__}: {e})", file=sys.stderr)


def cmd_ratings(args) -> None:
    from ncaab import ratings
    con = db.connect()
    f = ratings.fit(con, args.season, as_of=args.as_of,
                    lam=args.ridge,
                    half_life_days=args.half_life, prior_regress=args.prior)
    ratings.save(con, f)
    print(f"season {f.season}, games through {f.as_of}: {f.n_games} D1 games, "
          f"{len(f.ratings)} teams")
    print(f"D1 average: {f.avg_eff:.1f} pts/100, tempo {f.avg_tempo:.1f}; "
          f"home edge {2 * f.hca:.1f} pts/100 in margin")
    r = f.ratings
    if not args.all:
        r = r[r["conference"].isin(args.confs)]
    cols = ["rank", "team", "conference", "games", "adj_em", "adj_o", "adj_d", "adj_t"]
    print(r[cols].head(args.top).to_string(index=False, float_format=lambda x: f"{x:.1f}"))
    con.close()


def cmd_compare(args) -> None:
    """Fetch the API's adjusted ratings (1 call) and compare them with ours."""
    con = db.connect()
    _check_budget(con, 1, args.force)
    n = ingest.ingest_api_ratings(_source(), con, args.season)
    print(f"stored {n} API ratings for {args.season}")
    df = con.execute("""
        SELECT r.team, r.conference, r.rank, r.adj_em, a.net_rating,
               r.adj_o, a.off_rating, r.adj_d, a.def_rating
        FROM ratings r JOIN api_ratings a USING (season, team_id)
        WHERE r.season = ? AND r.as_of = (SELECT max(as_of) FROM ratings WHERE season = ?)
    """, [args.season, args.season]).df()
    if df.empty:
        sys.exit("error: run `ncaab ratings` for this season first")
    print(f"matched {len(df)} teams")
    for ours, theirs in [("adj_em", "net_rating"), ("adj_o", "off_rating"), ("adj_d", "def_rating")]:
        print(f"  {ours} vs API {theirs}: correlation {df[ours].corr(df[theirs]):.3f}, "
              f"mean gap {(df[ours] - df[theirs]).mean():+.1f}")
    df["gap"] = df["adj_em"] - df["net_rating"]
    print("largest net-rating disagreements:")
    big = df.reindex(df["gap"].abs().sort_values(ascending=False).index).head(8)
    print(big[["team", "conference", "rank", "adj_em", "net_rating", "gap"]]
          .to_string(index=False, float_format=lambda x: f"{x:.1f}"))
    con.close()


def _ensure_schedule(con, season: int, force: bool = False, refresh: bool = False) -> None:
    """Refresh the stored schedule when asked, or when it is missing or stale."""
    from ncaab import schedule
    age = schedule.age_days(con, season)
    if not refresh and age is not None and age <= schedule.STALE_DAYS:
        return
    today = date.today()
    try:
        _check_budget(con, schedule.planned_calls(season, today), force, out=sys.stderr)
        n = schedule.refresh(_source(), con, season, today)
        print(f"schedule refreshed: {n} games from {today} on", file=sys.stderr)
    except SystemExit:
        raise
    except Exception as e:   # no key, network trouble: fall back to what is stored
        print(f"warning: schedule not refreshed ({e}); using stored schedule", file=sys.stderr)


def cmd_matchup(args) -> None:
    from ncaab import matchup, schedule
    con = db.connect()
    try:
        home, game = args.home, None
        if args.next and home is None:
            _ensure_schedule(con, args.season, args.force)
            as_of = args.as_of or matchup.latest_as_of(con, args.season)
            a = matchup.find_team(con, args.season, as_of, args.team_a)
            b = matchup.find_team(con, args.season, as_of, args.team_b)
            game = schedule.next_meeting(con, args.season, a, b)
            if game is None:
                print("note: no upcoming game between these teams in the stored schedule; "
                      "using a neutral site", file=sys.stderr)
            else:
                home = game["home"]
        m = matchup.matchup(con, args.team_a, args.team_b, args.season,
                            home=home, as_of=args.as_of, margin_sd=args.sd)
        m.game = game
    except (LookupError, ValueError) as e:
        sys.exit(f"error: {e}")
    if args.json:
        import json
        print(json.dumps(matchup.matchup_data(con, m), indent=1))
    else:
        print(matchup.format_report(m))
    con.close()


def cmd_schedule(args) -> None:
    from ncaab import matchup, schedule
    con = db.connect()
    try:
        _ensure_schedule(con, args.season, args.force, refresh=args.refresh)
        tid = matchup.find_team(con, args.season, matchup.latest_as_of(con, args.season), args.team)
        games = schedule.upcoming(con, args.season, tid, args.n)
    except (LookupError, ValueError) as e:
        sys.exit(f"error: {e}")
    finally:
        con.close()
    print("\n".join(schedule.describe(g) for g in games) or "no upcoming games stored")


def cmd_profile(args) -> None:
    import json
    from ncaab import matchup, profile
    con = db.connect()
    try:
        as_of = args.as_of or matchup.latest_as_of(con, args.season)
        tid = matchup.find_team(con, args.season, as_of, args.team)
        p = profile.team_profile(con, args.season, as_of, tid)
    except (LookupError, ValueError) as e:
        sys.exit(f"error: {e}")
    finally:
        con.close()
    if args.json:
        print(json.dumps(p, indent=1))
        return
    r = p["rating"]
    print(f"{p['team']} ({p['conference']}), ratings through {p['as_of']}")
    print(f"  rank {r['rank']}, adj_em {r['adj_em']:+.1f} | offense {r['adj_o']:.1f} ({r['adj_o_pctile']} pct) | "
          f"defense {r['adj_d']:.1f} ({r['adj_d_pctile']} pct) | tempo {r['adj_t']:.1f} ({r['adj_t_pctile']} pct)")
    print(f"  {p['record_vs_d1']} vs D1, {p['vs_top50']} vs top 50, schedule strength "
          f"{p['schedule_strength']:+.1f} (mean opponent adj_em)\n")
    fmt = lambda x: f"{x['label']} ({x['side']}): {x['pctile']} pct, {x['raw']:.3f} raw"
    print("  Strengths:"); print("\n".join(f"    + {fmt(x)}" for x in p["strengths"]) or "    (none)")
    print("  Weaknesses:"); print("\n".join(f"    - {fmt(x)}" for x in p["weaknesses"]) or "    (none)")
    print("  Style:")
    for x in p["stats"]:
        if x["kind"] == "style":
            print(f"    . {x['label']} ({x['side']}): {x['pctile']} pct (100 = most)")
    print("\n  Percentiles: opponent-adjusted, 100 = best in D1 for that side.")


def cmd_backtest(args) -> None:
    from ncaab import backtest as bt, ratings, settings, women
    import pandas as pd
    if args.women:
        settings.activate("women")
    con = db.connect(women.DB_PATH if args.women else None)
    league = "women" if args.women else "men"
    sd = args.sd if args.sd is not None else (women.MARGIN_SD if args.women else bt.MARGIN_SD)
    lam = args.ridge
    prior = ratings.PRIOR_REGRESS if args.prior is None else args.prior
    f2 = lambda x: f"{x:.3f}"
    if args.to_date:
        season = args.season or current_season()
        try:
            p = bt.season_to_date(con, season, start=args.start, end=args.end, lam=lam,
                                  half_life_days=args.half_life, margin_sd=sd, prior_regress=prior)
        except ValueError as e:
            con.close()
            raise SystemExit(str(e))
        print(f"{league}, season {season} to date: each game day predicted from ratings fit on the "
              f"days before it ({p['date'].min()} to {p['date'].max()}, sd {sd:g})")
        p["month"] = pd.to_datetime(p["date"]).dt.strftime("%Y-%m")
        rows = [{"month": m, **bt.score(g).__dict__} for m, g in p.groupby("month")]
        rows.append({"month": "all", **bt.score(p).__dict__})
        print(pd.DataFrame(rows).to_string(index=False, float_format=f2))
        _print_backtest_details(bt, p, args.upsets)
        con.close()
        return
    stored = {r[0] for r in con.execute("SELECT DISTINCT season FROM team_games").fetchall()}
    wanted = list(range(args.first, args.last + 1))
    seasons = [s for s in wanted if s in stored]
    if len(seasons) < len(wanted):
        print(f"{league}: seasons {', '.join(str(s) for s in wanted if s not in stored)} not stored; skipped")
    if not seasons:
        con.close()
        raise SystemExit(f"no {league} seasons stored between {args.first} and {args.last}")
    if args.tune:
        print(f"regular-season holdout, {len(seasons)} seasons: fit at "
              f"{', '.join(f'{m}/{d}' for m, d in bt.EARLY_CUTOFFS + bt.HOLDOUT_CUTOFFS)}, "
              f"predict the next {bt.HOLDOUT_DAYS} days (sorted by margin RMSE)")
        t = bt.tune(con, seasons, args.ridges, args.half_lives,
                    args.priors, margin_sd=sd)
        print(t.to_string(index=False, float_format=f2))
        con.close()
        return
    try:
        p = bt.tournament(con, seasons, lam=lam, half_life_days=args.half_life,
                          margin_sd=sd, prior_regress=prior)
    except ValueError as e:
        con.close()
        raise SystemExit(str(e))
    print(f"{league}, NCAA tournament, ratings frozen the day before the First Four "
          f"(ridge {lam or ratings.EFF_LAMBDA:g}, prior {prior:g}, "
          f"half-life {(ratings.HALF_LIFE_DAYS if args.half_life is None else args.half_life) or 'off'}, sd {sd:g})")
    rows = [{"season": s, **bt.score(g).__dict__} for s, g in p.groupby("season")]
    rows.append({"season": "all", **bt.score(p).__dict__})
    print(pd.DataFrame(rows).to_string(index=False, float_format=f2))
    _print_backtest_details(bt, p, args.upsets)
    con.close()


def _print_backtest_details(bt, p, upsets: int) -> None:
    """Calibration table and the biggest upsets, after the score table."""
    f2 = lambda x: f"{x:.3f}"
    print("\nfavorite's predicted win chance vs how often favorites won:")
    print(bt.calibration_table(p).to_string(index=False, float_format=f2))
    p = p.assign(fav_p=p["p_win"].where(p["p_win"] >= 0.5, 1 - p["p_win"]))
    up = p[(p["pred_margin"] > 0) != (p["margin"] > 0)].nlargest(upsets, "fav_p")
    if len(up):
        print(f"\nbiggest upsets (favorite's predicted win chance):")
        for r in up.itertuples():
            fav, dog = (r.team, r.opponent) if r.pred_margin > 0 else (r.opponent, r.team)
            print(f"  {r.date}  {dog} beat {fav}  ({r.fav_p:.0%}, predicted by "
                  f"{abs(r.pred_margin):.1f}, lost by {abs(r.margin):.0f})")


def _print_advancement(adv, top: int, actual=None) -> None:
    from ncaab.bracket import ROUNDS
    t = adv.head(top).copy()
    for c in ROUNDS[1:]:
        t[c] = (100 * t[c]).map(lambda x: "<0.1" if 0 < x < 0.05 else f"{x:.1f}")
    cols = ["team", "region", "seed", "rank", "adj_em", *ROUNDS[1:]]
    if actual is not None:
        t["actual"] = t["team_id"].map(actual).map(
            lambda k: "First Four" if k < 0 else ("Champion" if k == 6 else f"lost {ROUNDS[k]}"))
        cols.append("actual")
    print("chance (%) of reaching each round:")
    print(t[cols].to_string(index=False, float_format=lambda x: f"{x:.1f}"))


def cmd_bracket(args) -> None:
    from ncaab import backtest as bt, bracket as br, matchup, ratings
    con = db.connect()
    try:
        if args.backtest:
            sc, ch = br.backtest(con, list(range(args.first, args.last + 1)), args.sims, args.sd)
            g = sc.groupby("round", sort=False)[["brier", "brier_equal"]].mean()
            g["skill"] = 1 - g["brier"] / g["brier_equal"]
            print(f"bracket backtest {args.first}-{args.last}, ratings frozen before the First Four")
            print("Brier score of the chance of reaching each round (brier_equal = every team "
                  "equal; skill = share of that error removed):")
            print(g.to_string(float_format=lambda x: f"{x:.3f}"))
            print("\nchampions:")
            print(ch.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
            return
        actual = None
        if args.history:
            season = args.history
            b, actual = br.from_history(con, season)
            s = br.fitted_strengths(ratings.fit(con, season, as_of=bt.pre_tournament_date(con, season)))
            if args.write:
                br.write_csv(b, args.write)
                print(f"wrote {args.write}")
        else:
            if not args.file:
                sys.exit("error: give a bracket CSV file, or --history SEASON, or --backtest")
            season = args.season
            as_of = args.as_of or matchup.latest_as_of(con, season)
            b = br.read_csv(args.file, con, season, as_of)
            s = br.stored_strengths(con, season, as_of)
        adv = br.advancement(b, s, args.sims, args.sd, seed=args.seed)
        print(f"season {season}, ratings through {s.as_of}, {args.sims:,} simulations, "
              f"Final Four: {b.regions[0]} v {b.regions[1]}, {b.regions[2]} v {b.regions[3]}\n")
        _print_advancement(adv, args.top, actual)
        r = br.picks(b, adv)
        print("\npicks (most likely to advance):")
        print(f"  Elite Eight: {', '.join(r[2])}")
        print(f"  Final Four:  {', '.join(r[3])}")
        print(f"  Final:       {' v '.join(r[4])}")
        print(f"  Champion:    {r[5][0]}")
    except (LookupError, ValueError, OSError) as e:
        sys.exit(f"error: {e}")
    finally:
        con.close()


def cmd_lines(args) -> None:
    from ncaab import lines
    seasons = list(range(args.first, args.last + 1))
    con = db.connect()
    _check_budget(con, lines.planned_calls(seasons), args.force)
    api = _source()
    for s in seasons:
        print(f"season {s}")
        calls, rows = lines.ingest_season(api, con, s, progress=True)
        print(f"  done: {rows} lines from {calls} calls")
    con.close()


def cmd_market(args) -> None:
    import pandas as pd
    from ncaab import market
    seasons = list(range(args.first, args.last + 1))
    con = db.connect()
    d = market.run(con, seasons)
    con.close()
    if d.empty:
        sys.exit("error: no lines stored for these seasons. Run `ncaab lines` first.")
    pd.set_option("display.width", 160)
    print(f"Model refit each game day vs consensus closing line, seasons {seasons[0]}-{seasons[-1]}.")
    print("info slope: share of the model's gap from the line that shows up in results (0 = none).")
    print("move slope: share of the model's gap from the opener that the line moved by close.\n")
    for kind in ("spread", "total"):
        print(f"== {kind} ==")
        acc = d.groupby("phase").apply(market.accuracy, kind=kind, include_groups=False)
        acc.loc["all"] = market.accuracy(d, kind)
        print(acc.round(3).to_string())
        print(f"\nleave-one-season-out blend: {market.blend(d, kind).round(3).to_dict()}")
        print(f"\nbetting the model's side at the close (break-even {market.BREAKEVEN:.1%} at -110):")
        print(market.picks(d, kind).round(3).to_string(index=False))
        vo = market.vs_open(d, kind)
        if not vo.empty:
            print(f"\nagainst the opening line ({vo['games']} games with one, seasons {vo['seasons']}):")
            print(vo.drop(["games", "seasons"]).astype(float).round(3).to_string())
            print("\nbetting the model's side at the open:")
            print(market.picks(d, kind, line="open").round(3).to_string(index=False))
        print()


def cmd_status(args) -> None:
    con = db.connect()
    print(f"database: {db.db_path()}")
    print(f"API calls this month: {ingest.calls_this_month(con)} / {monthly_limit()}")
    rows = con.execute("""
        SELECT season, count(DISTINCT game_id) AS games, count(DISTINCT team_id) AS teams,
               min(start_date)::DATE AS first, max(start_date)::DATE AS last
        FROM team_games GROUP BY season ORDER BY season
    """).fetchall()
    if not rows:
        print("no games stored yet")
    for season, games, teams, first, last in rows:
        print(f"  {season}: {games} games, {teams} teams, {first} -> {last}")
    con.close()


def _league_db(args):
    """Open the league's database with its settings active. Returns (con, league, settings)."""
    from ncaab import settings, women
    league = "women" if getattr(args, "women", False) else "men"
    st = settings.activate(league)
    return db.connect(women.DB_PATH if league == "women" else None), league, st


def refresh_polls(con, league: str, season: int, first: int = POLL_HISTORY_FROM) -> None:
    """This season's AP polls, plus any past season (from `first`) not stored yet. ESPN, no CBBD calls."""
    from ncaab import polls
    names = None
    for s in range(first, season + 1):
        have = con.execute("SELECT count(*) FROM polls WHERE season = ?", [s]).fetchall()[0][0]
        if have and s < season:
            continue
        if names is None and league == "men":
            names = polls.espn_names(league)
        n, miss = polls.refresh(con, league, s, names)
        if n:
            print(f"{league} AP polls {s}: {n} weeks" + (f"; no team match for ESPN ids {miss}" if miss else ""))


def cmd_polls(args) -> None:
    """AP poll: refresh, then project next week's poll (or backtest the projection)."""
    from ncaab import pollproj, report
    con, league, st = _league_db(args)
    season = args.season
    try:
        if not args.no_fetch:
            refresh_polls(con, league, season, args.history)
        if args.backtest:
            seasons = [s for s, in con.execute("SELECT DISTINCT season FROM polls WHERE season < ? ORDER BY 1",
                                               [season]).fetchall()]
            p = pollproj.backtest(con, seasons, st.margin_sd, n=args.sims)
            import pandas as pd
            pd.set_option("display.width", 200)
            print(f"{league} AP poll projection, each season held out ({len(p)} team-weeks)")
            print(pollproj.summarize(p).astype(float).round(3).to_string())
            print("\nP(top 25) calibration:")
            print(pollproj.calibration(p).round(3).to_string(index=False))
            return
        proj = pollproj.project(con, season, st.margin_sd, n=args.sims)
        if proj is None:
            have = con.execute("SELECT count(*) FROM polls WHERE season = ?", [season]).fetchall()[0][0]
            print(f"{league}: the weekly AP polls of {season} are over; the final poll is not projected" if have else
                  f"no {league} AP poll stored for season {season}")
            return
        report.save_projection(con, season, proj)
        sim = proj["sim"]
        print(f"{league}: next AP poll after week {proj['poll_week']} (due ~{proj['next_poll']:%b %d}), "
              f"{args.sims} simulations; model fit on {proj['train_rows']} team-weeks from {proj['train_seasons']}")
        top = sim[sim["p_top25"] >= 0.01].head(args.top)
        print(f"{'team':24} {'AP':>3} {'ours':>4} {'proj':>5} {'80% range':>9} {'top25':>6} {'top10':>6} {'#1':>5}")
        for tid, r in top.iterrows():
            print(f"{r.team[:24]:24} {r.ap_rank or '-':>3} {r.our_rank:>4} {r.rank_med:>5.0f} "
                  f"{f'{r.rank_lo:.0f}-{r.rank_hi:.0f}':>9} {r.p_top25:>6.0%} {r.p_top10:>6.0%} {r.p_1:>5.0%}")
    finally:
        con.close()


def cmd_futures(args) -> None:
    """Kalshi futures: fetch prices, price them with our model, store both, and score past ones."""
    from ncaab import futures, matchup, pollahead, poy
    con, league, st = _league_db(args)
    season, now = args.season, datetime.now(timezone.utc).replace(tzinfo=None)
    try:
        if league == "women":
            return _women_futures(con, args, st.margin_sd, now)
        if args.backtest:
            past = [s for s, in con.execute("SELECT DISTINCT season FROM polls WHERE season < ? ORDER BY 1",
                                            [season]).fetchall()]
            print(f"Conference races, seasons {past}, five dates each: log loss of the champion's chance (lower is "
                  "better) next to guessing evenly")
            print(futures.summarize_confs(futures.backtest_confs(con, past)).round(3).to_string())
            print("\nAP poll log loss per poll, each season held out, before ('pre') and after ('post') the games:")
            print(futures.summarize_polls(futures.poll_backtest(con, past, st.margin_sd)).round(3).to_string())
            print("\nAP polls 2 to 4 weeks out, each season held out: log loss per poll, from the day a poll comes out "
                  "('start') and once that week's games are over ('end'):")
            print(pollahead.summarize(pollahead.backtest(con, past, st.margin_sd)).round(2).to_string())
            print("\nPlayer of the year, 2013-26, each season held out: log loss of the winner's chance, his median rank, "
                  "and how often our favorite won:")
            print(poy.summarize(poy.backtest()).round(2).to_string())
            return
        if args.replay:
            for s in (season - 1, season):
                try:
                    n = futures.replay(con, s, st.margin_sd, now, log=print)
                    print(f"season {s}: {n} past contracts priced")
                except Exception as e:                       # current prices matter more; later runs retry
                    print(f"warning: replay of {s} stopped ({type(e).__name__}: {e})", file=sys.stderr)
        if not args.no_fetch:
            # The outside rating behind the range, at most once a day (1 call). Optional.
            try:
                if not con.execute("SELECT count(*) FROM api_ratings WHERE season = ? AND fetched_at > ?",
                                   [season, now - timedelta(hours=20)]).fetchall()[0][0]:
                    _check_budget(con, 1, args.force)
                    ingest.ingest_api_ratings(_source(), con, season)
            except (SystemExit, Exception) as e:
                print(f"warning: outside ratings not updated ({e}); the range leaves them out", file=sys.stderr)
            r = futures.update(con, season, st.margin_sd, matchup.latest_as_of(con, season), now)
            print(f"{r['stored']} open contracts priced, {r['later']} more on AP polls 2 to 4 weeks out (unproven), "
                  f"{r['settled']} settled since last time")
            for e in r["errors"]:
                print(f"warning: {e}", file=sys.stderr)
            if r["unmatched"]:
                print(f"warning: no team match for {r['unmatched']}", file=sys.stderr)
            try:
                a = poy.update(con, season, matchup.latest_as_of(con, season), now)
                print(f"{a['stored']} player of the year contracts priced (unproven)")
                if a["unmatched"]:
                    print(f"not in any box score this season, so not priced: {', '.join(a['unmatched'])}")
            except Exception as e:                           # the team markets still show
                print(f"warning: player of the year not priced ({type(e).__name__}: {e})", file=sys.stderr)
        print(futures.text(futures.page(con, season), args.top))
        print("\n" + poy.text(poy.page(con, season)))
        if not args.no_fetch and r["errors"] and not r["stored"]:
            raise SystemExit("no futures priced")
    finally:
        con.close()


def _women_futures(con, args, sd: float, now: datetime) -> None:
    import pandas as pd
    from ncaab import matchup, women_futures as wf
    if args.replay:
        raise SystemExit("--replay is men only")
    if args.backtest:
        past = [s for s, in con.execute("""SELECT DISTINCT season FROM team_games WHERE season < ? AND tournament = 'NCAA'
                                           AND season - 1 IN (SELECT season FROM team_games) ORDER BY 1""", [args.season]).fetchall()]
        print(f"Seasons {past}, four dates each: log loss of the champion's chance (lower is better) next to guessing evenly")
        print(wf.summarize(pd.concat([wf.backtest(con, s, sd) for s in past])).round(3).to_string())
        return
    r = {"stored": 0, "errors": []}
    if not args.no_fetch:
        r = wf.update(con, args.season, sd, matchup.latest_as_of(con, args.season), now)
        print(f"{r['stored']} open contracts priced, {r['settled']} settled since last time")
        for e in r["errors"]:
            print(f"warning: {e}", file=sys.stderr)
        if r["unmatched"]:
            print(f"warning: no team match for {r['unmatched']}", file=sys.stderr)
    print(wf.text(wf.page(con, args.season), args.top))
    if r["errors"] and not r["stored"]:
        raise SystemExit("no futures priced")


def cmd_report(args) -> None:
    from ncaab import report
    con, league, st = _league_db(args)
    try:
        rep = report.run(con, args.season, league, st.margin_sd, fetch=not args.no_fetch)
        if not args.dry_run:
            report.save(con, rep)
        print(report.text(rep))
        if args.json:
            import json
            Path(args.json).write_text(json.dumps(rep, indent=2, default=str))
    finally:
        con.close()
    if args.strict and not all(c["ok"] for c in rep["checks"]):
        raise SystemExit("data checks failed")


def cmd_tune(args) -> None:
    from ncaab import tune
    con, league, st = _league_db(args)
    try:
        e = tune.run(con, league, args.last, apply=args.apply)
    finally:
        con.close()
    text = tune.ledger_text(e)
    print(text)
    if args.ledger:
        path = Path(args.ledger)
        head = "# Tuning ledger\n\nOne entry per run of `ncaab tune` (weekly in `.github/workflows/tune.yml`).\n\n"
        old = path.read_text() if path.exists() else head
        path.write_text(old.rstrip("\n") + "\n\n" + text)



def main(argv: list[str] | None = None) -> None:
    load_dotenv()
    p = argparse.ArgumentParser(prog="ncaab", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("init", help="create the database and tables").set_defaults(fn=cmd_init)

    b = sub.add_parser("backfill", help="load whole seasons (2027 = 2026-27)")
    b.add_argument("--first", type=int, default=current_season() - 5)
    b.add_argument("--last", type=int, default=current_season())
    b.add_argument("--dry-run", action="store_true", help="print the plan, call nothing")
    b.add_argument("--force", action="store_true", help="ignore the monthly call limit")
    b.set_defaults(fn=cmd_backfill)

    u = sub.add_parser("update", help="re-pull the last few days (run daily)")
    u.add_argument("--days", type=int, default=3)
    u.add_argument("--force", action="store_true")
    u.set_defaults(fn=cmd_update)

    sub.add_parser("status", help="show what is stored").set_defaults(fn=cmd_status)

    r = sub.add_parser("ratings", help="fit and store adjusted ratings")
    r.add_argument("--season", type=int, default=current_season())
    r.add_argument("--as-of", type=date.fromisoformat, default=None,
                   help="use games on or before this date (YYYY-MM-DD); default: all")
    r.add_argument("--ridge", type=float, default=None,
                   help="ridge strength: pull toward the preseason prior (default 300)")
    r.add_argument("--prior", type=float, default=None,
                   help="share of last season's rating to start from (default 0.8; 0 = off)")
    r.add_argument("--half-life", type=float, default=None,
                   help="recency half-life in days; default: all games weigh the same")
    r.add_argument("--top", type=int, default=25)
    r.add_argument("--confs", nargs="+", default=POWER_CONFS,
                   help="conferences to show (all D1 teams are always rated)")
    r.add_argument("--all", action="store_true", help="show every conference")
    r.set_defaults(fn=cmd_ratings)

    m = sub.add_parser("matchup", help="project a game between two teams")
    m.add_argument("team_a")
    m.add_argument("team_b")
    m.add_argument("--home", choices=["a", "b"], default=None,
                   help="home team (a = first team); default: neutral site, as in March")
    m.add_argument("--season", type=int, default=current_season())
    m.add_argument("--as-of", type=date.fromisoformat, default=None,
                   help="use the ratings saved for this date; default: latest")
    m.add_argument("--sd", type=float, default=11.4, help="margin SD for win probability")
    m.add_argument("--json", action="store_true", help="print all matchup data as JSON")
    m.add_argument("--next", action="store_true",
                   help="use the venue of the teams' next scheduled game (--home overrides)")
    m.add_argument("--force", action="store_true", help="ignore the monthly call limit")

    pl = sub.add_parser("players", help="load player box scores (default: this season to date)")
    pl.add_argument("--season", type=int, default=current_season())
    pl.add_argument("--first", type=date.fromisoformat, default=None)
    pl.add_argument("--last", type=date.fromisoformat, default=None)
    pl.add_argument("--force", action="store_true")
    pl.set_defaults(fn=cmd_players)

    av = sub.add_parser("availability", help="rotation players missing games or minutes")
    av.add_argument("team", nargs="?")
    av.add_argument("--season", type=int, default=current_season())
    av.add_argument("--all", action="store_true", help="every conference, not just the power five")
    av.set_defaults(fn=cmd_availability)

    ab = sub.add_parser("absence", help="measure how much missing players move the margin (no API calls)")
    ab.add_argument("--season", type=int, default=current_season())
    ab.add_argument("--start", type=date.fromisoformat, required=True, help="first game day, YYYY-MM-DD")
    ab.add_argument("--end", type=date.fromisoformat, required=True)
    ab.set_defaults(fn=cmd_absence)

    dl = sub.add_parser("daily", help="update games, players, ratings, schedule (for the dashboard job)")
    dl.add_argument("--season", type=int, default=current_season())
    dl.add_argument("--force", action="store_true")
    dl.add_argument("--women", action="store_true", help="women's games instead (no API calls; data/ncaaw.duckdb)")
    dl.add_argument("--history", type=int, default=None, metavar="FIRST_SEASON",
                    help="also load past seasons from FIRST_SEASON on (once), for tuning and the AP poll model")
    dl.set_defaults(fn=cmd_daily)

    st = sub.add_parser("site", help="build the static dashboard (no API calls)")
    st.add_argument("--season", type=int, default=current_season())
    st.add_argument("--out", default="site")
    st.add_argument("--no-espn", action="store_true", help="skip the ESPN injury feed")
    st.add_argument("--no-odds", action="store_true", help="skip the Pinnacle odds fetch")
    st.add_argument("--notes", default="injuries.csv", help="manual injury notes (see ncaab.notes)")
    st.add_argument("--women", action="store_true", help="the women's site (data/ncaaw.duckdb); use --out site/w")
    st.set_defaults(fn=cmd_site)

    sc = sub.add_parser("schedule", help="a team's upcoming games")
    sc.add_argument("team")
    sc.add_argument("--season", type=int, default=current_season())
    sc.add_argument("-n", type=int, default=10, help="how many games")
    sc.add_argument("--refresh", action="store_true", help="re-fetch the schedule now")
    sc.add_argument("--force", action="store_true")
    sc.set_defaults(fn=cmd_schedule)
    m.set_defaults(fn=cmd_matchup)

    t = sub.add_parser("backtest", help="score frozen ratings on past NCAA tournaments, or this season to date")
    t.add_argument("--first", type=int, default=2022)
    t.add_argument("--last", type=int, default=current_season() - 1)
    t.add_argument("--ridge", type=float, default=None, help="default 300")
    t.add_argument("--prior", type=float, default=None, help="default 0.8; 0 = off")
    t.add_argument("--half-life", type=float, default=None, help="days; 0 = off; default from settings.json")
    t.add_argument("--sd", type=float, default=None, help="win-probability spread; default 11.4 (men), 11.8 (women)")
    t.add_argument("--women", action="store_true", help="women's games instead (data/ncaaw.duckdb)")
    t.add_argument("--to-date", action="store_true",
                   help="this season so far: refit before each game day, predict that day's games")
    t.add_argument("--season", type=int, default=None, help="with --to-date; default the current season")
    t.add_argument("--start", type=date.fromisoformat, default=None,
                   help="with --to-date: first day to predict (default 14 days after the first game)")
    t.add_argument("--end", type=date.fromisoformat, default=None,
                   help="with --to-date: last day to predict (default the last stored game)")
    t.add_argument("--upsets", type=int, default=8, help="how many upsets to list")
    t.add_argument("--tune", action="store_true",
                   help="grid-search ridge and half-life on regular-season games instead")
    t.add_argument("--ridges", type=float, nargs="+", default=[100, 200, 300, 400, 550])
    t.add_argument("--priors", type=float, nargs="+", default=[0, 0.6, 0.8, 1.0],
                   help="prior regress values to try; 0 = no prior")
    t.add_argument("--half-lives", type=float, nargs="+", default=[0],
                   help="days; 0 = no recency weighting")
    t.set_defaults(fn=cmd_backtest)

    pl = sub.add_parser("polls", help="AP poll: fetch, and project next week's poll from the schedule")
    pl.add_argument("--season", type=int, default=current_season())
    pl.add_argument("--women", action="store_true")
    pl.add_argument("--history", type=int, default=POLL_HISTORY_FROM, help="first past season to fetch")
    pl.add_argument("--no-fetch", action="store_true", help="use the stored polls only")
    pl.add_argument("--backtest", action="store_true", help="score the projection on past seasons instead")
    pl.add_argument("--sims", type=int, default=4000)
    pl.add_argument("--top", type=int, default=35)
    pl.set_defaults(fn=cmd_polls)

    fu = sub.add_parser("futures", help="Kalshi futures: our chance, the price, the value, and how past ones did")
    fu.add_argument("--season", type=int, default=current_season())
    fu.add_argument("--no-fetch", action="store_true", help="show the stored prices only")
    fu.add_argument("--replay", action="store_true",
                    help="also price contracts that already paid out, at their old prices (once per contract)")
    fu.add_argument("--backtest", action="store_true", help="score the model on past seasons instead (no prices)")
    fu.add_argument("--women", action="store_true", help="the women's title and conference tournaments (data/ncaaw.duckdb)")
    fu.add_argument("--top", type=int, default=15)
    fu.add_argument("--force", action="store_true", help="ignore the monthly API call limit")
    fu.set_defaults(fn=cmd_futures)

    rp = sub.add_parser("report", help="model report card: data checks, accuracy so far, NET and AP comparison")
    rp.add_argument("--season", type=int, default=current_season())
    rp.add_argument("--women", action="store_true")
    rp.add_argument("--no-fetch", action="store_true", help="skip NET (ncaa.com)")
    rp.add_argument("--dry-run", action="store_true", help="do not store the report")
    rp.add_argument("--json", default=None, help="also write the report here")
    rp.add_argument("--strict", action="store_true", help="exit with an error when a data check fails")
    rp.set_defaults(fn=cmd_report)

    tu = sub.add_parser("tune", help="search rating settings on past seasons; keep a change only if it clearly wins")
    tu.add_argument("--women", action="store_true")
    tu.add_argument("--last", type=int, default=current_season() - 1, help="last complete season to use")
    tu.add_argument("--apply", action="store_true", help="write an accepted change to settings.json")
    tu.add_argument("--ledger", default=None, help="append the result to this markdown file")
    tu.set_defaults(fn=cmd_tune)

    ln = sub.add_parser("lines", help="fetch past betting lines (for `market`)")
    ln.add_argument("--first", type=int, default=2022)
    ln.add_argument("--last", type=int, default=current_season() - 1)
    ln.add_argument("--force", action="store_true")
    ln.set_defaults(fn=cmd_lines)

    mk = sub.add_parser("market", help="test the model against closing betting lines")
    mk.add_argument("--first", type=int, default=2022)
    mk.add_argument("--last", type=int, default=current_season() - 1)
    mk.set_defaults(fn=cmd_market)

    pr = sub.add_parser("profile", help="one team's strengths, weaknesses, and style")
    pr.add_argument("team")
    pr.add_argument("--season", type=int, default=current_season())
    pr.add_argument("--as-of", type=date.fromisoformat, default=None)
    pr.add_argument("--json", action="store_true")
    pr.set_defaults(fn=cmd_profile)

    k = sub.add_parser("bracket", help="simulate an NCAA tournament bracket")
    k.add_argument("file", nargs="?", help="bracket CSV: region,seed,team")
    k.add_argument("--season", type=int, default=current_season())
    k.add_argument("--as-of", type=date.fromisoformat, default=None,
                   help="use stored ratings from this date (default: latest)")
    k.add_argument("--history", type=int, metavar="SEASON",
                   help="rebuild a past bracket from stored games and simulate it")
    k.add_argument("--write", metavar="CSV", help="with --history: save the bracket as a CSV")
    k.add_argument("--backtest", action="store_true", help="score the simulator on past tournaments")
    k.add_argument("--first", type=int, default=2022)
    k.add_argument("--last", type=int, default=current_season() - 1)
    k.add_argument("--sims", type=int, default=20_000)
    k.add_argument("--sd", type=float, default=11.4)
    k.add_argument("--seed", type=int, default=0, help="random seed (same seed = same output)")
    k.add_argument("--top", type=int, default=25)
    k.set_defaults(fn=cmd_bracket)

    c = sub.add_parser("compare", help="compare our ratings with the API's (1 call)")
    c.add_argument("--season", type=int, default=current_season())
    c.add_argument("--force", action="store_true")
    c.set_defaults(fn=cmd_compare)

    args = p.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
