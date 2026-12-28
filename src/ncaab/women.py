"""Women's college basketball (NCAAW) games from the sportsdataverse season files.

CBBD has no women's data. The sportsdataverse project republishes ESPN's
women's box scores and schedules as one Parquet file per season (CC-BY-4.0,
no key): https://github.com/sportsdataverse/sportsdataverse-data

`load_season` fills the same `teams` and `team_games` tables the men's data
uses, so ratings, backtests and profiles run unchanged on a women's database
(set NCAAB_DB=data/ncaaw.duckdb).

Player box scores (`load_players`) go to player_lines, for the ratings' starting point only
(ratings.player_start). ESPN's player ids stay the same when a player changes teams.

Mapping notes:
- D1 games: both teams have an ESPN conference id in the schedule file.
- Neutral site: the schedule's flag. In the NCAA tournament the top-16 seeds
  host the first two rounds, and those games are marked as home games.
- Game minutes: four 10-minute quarters plus 5 per overtime.
- Turnovers: ESPN's total, which includes team turnovers.
- Conference names: ESPN's short names (ACC, Big Ten, SEC), like the men's data.
- Times: stored as naive UTC, like the men's tables.
"""

from __future__ import annotations

from pathlib import Path
import urllib.request

import duckdb

RELEASES = "https://github.com/sportsdataverse/sportsdataverse-data/releases/download"
FILES = {
    "team_box": "espn_womens_college_basketball_team_boxscores/team_box_{season}.parquet",
    "schedule": "espn_womens_college_basketball_schedules/wbb_schedule_{season}.parquet",
}
PLAYER_BOX = "espn_womens_college_basketball_player_boxscores/player_box_{season}.parquet"
USER_AGENT = "ncaab-dashboard"
DB_PATH = Path("data/ncaaw.duckdb")

# Rating settings (ridge, recency, preseason prior, win-probability spread) are
# in settings.json under "women"; settings.activate("women") applies them.
# Win probability = Phi(margin / MARGIN_SD).
from . import settings as _settings

MARGIN_SD = _settings.load("women").margin_sd


def _fetch(rel: str, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / Path(rel).name
    req = urllib.request.Request(f"{RELEASES}/{rel}", headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=120) as r:
        path.write_bytes(r.read())
    return path


def download(season: int, out_dir: Path) -> dict[str, Path]:
    """Download one season's files into out_dir. Returns {kind: path}."""
    return {kind: _fetch(tmpl.format(season=season), out_dir) for kind, tmpl in FILES.items()}


def download_players(season: int, out_dir: Path) -> Path:
    return _fetch(PLAYER_BOX.format(season=season), out_dir)


def load_players(con: duckdb.DuckDBPyConnection, season: int, box: Path) -> int:
    """Replace `season` in player_lines with the file's players who got minutes. Returns rows."""
    con.execute("BEGIN")
    try:
        con.execute("DELETE FROM player_lines WHERE season = ?", [season])
        con.execute(f"""
            INSERT INTO player_lines BY NAME
            SELECT game_id, team_id, athlete_id, {season} AS season, timezone('UTC', game_date_time) AS start_date,
                   athlete_display_name AS name, minutes,
                   coalesce(points, 0) + 0.4 * coalesce(field_goals_made, 0) - 0.7 * coalesce(field_goals_attempted, 0)
                     - 0.4 * (coalesce(free_throws_attempted, 0) - coalesce(free_throws_made, 0))
                     + 0.7 * coalesce(offensive_rebounds, 0) + 0.3 * coalesce(defensive_rebounds, 0)
                     + coalesce(steals, 0) + 0.7 * coalesce(assists, 0) + 0.7 * coalesce(blocks, 0)
                     - 0.4 * coalesce(fouls, 0) - coalesce(turnovers, 0) AS game_score
            FROM read_parquet('{box}')
            WHERE minutes > 0 AND athlete_id IS NOT NULL AND game_date_time IS NOT NULL
            QUALIFY row_number() OVER (PARTITION BY game_id, athlete_id ORDER BY minutes DESC) = 1
        """)
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise
    return con.execute("SELECT count(*) FROM player_lines WHERE season = ?", [season]).fetchall()[0][0]


def _has(con: duckdb.DuckDBPyConnection, table: str, season: int) -> bool:
    return con.execute(f"SELECT count(*) FROM {table} WHERE season = ?", [season]).fetchall()[0][0] > 0


def load_season(con: duckdb.DuckDBPyConnection, season: int, team_box: Path, schedule: Path) -> int:
    """Replace `season` in teams and team_games with the files' completed games. Returns rows."""
    tb, sc = str(team_box), str(schedule)
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE w_conf AS
        SELECT groups_id AS conf_id, any_value(coalesce(groups_short_name, groups_name)) AS conference
        FROM read_parquet('{sc}') WHERE groups_is_conference AND groups_id IS NOT NULL
        GROUP BY 1
    """)
    # A conference with no conference games yet (early season) has no name in
    # this file: take the team's conference from an earlier stored season, else
    # a placeholder. D1 status comes from the id, so the team is kept either way.
    con.execute("""
        CREATE OR REPLACE TEMP TABLE w_prev AS
        SELECT team_id, arg_max(conference, season) AS conference
        FROM teams WHERE season < ? AND conference IS NOT NULL GROUP BY 1
    """, [season])
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE w_sched AS
        SELECT game_id, home_id, away_id, home_conference_id, away_conference_id,
               coalesce(neutral_site, false) AS neutral_site,
               coalesce(conference_competition, false) AS conference_game,
               CASE season_type WHEN 3 THEN 'postseason' WHEN 1 THEN 'preseason' ELSE 'regular' END AS season_type,
               CASE WHEN notes_headline ILIKE 'NCAA Women%Championship%' THEN 'NCAA' END AS tournament,
               40 + 5 * greatest(coalesce(status_period, 4) - 4, 0) AS game_minutes
        FROM read_parquet('{sc}')
        WHERE status_type_completed
    """)
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE w_rows AS
        WITH b AS (
            SELECT t.*, s.*,
                   (CASE WHEN t.team_id = s.home_id THEN s.home_conference_id ELSE s.away_conference_id END) AS conf_id,
                   (CASE WHEN t.team_id = s.home_id THEN s.away_conference_id ELSE s.home_conference_id END) AS opp_conf_id,
                   t.field_goals_attempted - t.offensive_rebounds + t.total_turnovers
                       + 0.475 * t.free_throws_attempted AS own_poss
            FROM read_parquet('{tb}') t JOIN w_sched s USING (game_id)
        )
        SELECT a.game_id, a.team_id, {season} AS season, a.season_type, a.tournament,
               timezone('UTC', a.game_date_time) AS start_date,
               a.team_location AS team,
               CASE WHEN a.conf_id IS NOT NULL
                    THEN coalesce(c1.conference, p1.conference, 'Conference ' || a.conf_id::BIGINT) END AS conference,
               a.opponent_team_id AS opponent_id, a.opponent_team_location AS opponent,
               CASE WHEN a.opp_conf_id IS NOT NULL
                    THEN coalesce(c2.conference, p2.conference, 'Conference ' || a.opp_conf_id::BIGINT) END AS opponent_conference,
               (a.team_id = a.home_id AND NOT a.neutral_site) AS is_home,
               a.neutral_site, a.conference_game, a.game_minutes::DOUBLE AS game_minutes,
               a.team_score AS pts, a.field_goals_made AS fgm, a.field_goals_attempted AS fga,
               a.three_point_field_goals_made AS fg3m, a.three_point_field_goals_attempted AS fg3a,
               a.free_throws_made AS ftm, a.free_throws_attempted AS fta,
               a.offensive_rebounds AS oreb, a.defensive_rebounds AS dreb,
               a.total_turnovers AS tov, a.team_turnovers AS tov_team, a.assists AS ast,
               a.steals AS stl, a.blocks AS blk, a.fouls AS pf,
               try_cast(a.points_in_paint AS DOUBLE) AS pts_paint,
               try_cast(a.fast_break_points AS DOUBLE) AS pts_fast_break,
               o.team_score AS opp_pts, o.field_goals_made AS opp_fgm, o.field_goals_attempted AS opp_fga,
               o.three_point_field_goals_made AS opp_fg3m, o.three_point_field_goals_attempted AS opp_fg3a,
               o.free_throws_made AS opp_ftm, o.free_throws_attempted AS opp_fta,
               o.offensive_rebounds AS opp_oreb, o.defensive_rebounds AS opp_dreb,
               o.total_turnovers AS opp_tov, o.assists AS opp_ast, o.steals AS opp_stl,
               o.blocks AS opp_blk, o.fouls AS opp_pf,
               (a.own_poss + o.own_poss) / 2 AS poss, NULL::DOUBLE AS api_poss,
               a.team_abbreviation AS abbreviation
        FROM b a JOIN b o ON o.game_id = a.game_id AND o.team_id = a.opponent_team_id
        LEFT JOIN w_conf c1 ON c1.conf_id = a.conf_id
        LEFT JOIN w_conf c2 ON c2.conf_id = a.opp_conf_id
        LEFT JOIN w_prev p1 ON p1.team_id = a.team_id
        LEFT JOIN w_prev p2 ON p2.team_id = a.opponent_team_id
        WHERE a.team_score IS NOT NULL AND o.team_score IS NOT NULL
    """)
    con.execute("BEGIN")
    try:
        con.execute("DELETE FROM team_games WHERE season = ?", [season])
        con.execute("INSERT INTO team_games BY NAME SELECT * EXCLUDE (abbreviation) FROM w_rows")
        con.execute("DELETE FROM teams WHERE season = ?", [season])
        con.execute("""INSERT INTO teams BY NAME
                       SELECT season, team_id, any_value(team) AS school,
                              any_value(abbreviation) AS abbreviation, any_value(conference) AS conference
                       FROM w_rows GROUP BY season, team_id""")
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise
    return con.execute("SELECT count(*) FROM w_rows").fetchone()[0]


def load_schedule(con: duckdb.DuckDBPyConnection, season: int, schedule: Path) -> int:
    """Replace `season` in the schedule table with the file's games (played and upcoming)."""
    sc = str(schedule)
    con.execute("BEGIN")
    try:
        con.execute("DELETE FROM schedule WHERE season = ?", [season])
        con.execute(f"""
            INSERT INTO schedule BY NAME
            SELECT game_id, {season} AS season, timezone('UTC', game_date_time) AS start_date,
                   status_type_name AS status,
                   CASE season_type WHEN 3 THEN 'postseason' WHEN 1 THEN 'preseason' ELSE 'regular' END AS season_type,
                   CASE WHEN notes_headline ILIKE 'NCAA Women%Championship%' THEN 'NCAA' END AS tournament,
                   coalesce(neutral_site, false) AS neutral_site,
                   home_id AS home_team_id, home_location AS home_team,
                   away_id AS away_team_id, away_location AS away_team,
                   venue_full_name AS venue, venue_address_city AS city, venue_address_state AS state
            FROM read_parquet('{sc}')
            WHERE game_date_time IS NOT NULL
            QUALIFY row_number() OVER (PARTITION BY game_id ORDER BY game_date_time DESC) = 1
        """)
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise
    return con.execute("SELECT count(*) FROM schedule WHERE season = ?", [season]).fetchone()[0]


def load_history(con: duckdb.DuckDBPyConnection, first: int, last: int, files_dir: Path) -> dict[int, int]:
    """Load seasons first..last that are not stored yet, for backtests and tuning.

    The dashboard needs only this season and last season; the weekly tuning job
    needs more. Returns {season: rows loaded}. Costs no API calls.
    """
    loaded = {}
    for season in range(first, last + 1):
        if not _has(con, "player_lines", season):
            load_players(con, season, download_players(season, files_dir))
        if _has(con, "team_games", season):
            continue
        p = download(season, files_dir)
        loaded[season] = load_season(con, season, p["team_box"], p["schedule"])
    return loaded


def daily(con: duckdb.DuckDBPyConnection, season: int, files_dir: Path) -> dict:
    """Download and load this season (and the past ones the ratings start from, once), then refit.

    The files are rebuilt upstream about once a day, so this replaces the whole
    season each run. Costs no API calls.
    """
    from . import ratings
    out = {}
    prev = season - 1
    for s in range(season - ratings.ROSTER_YEARS, season):      # oldest first: load_season looks back for conferences
        if not _has(con, "team_games", s):
            p = download(s, files_dir)
            rows = load_season(con, s, p["team_box"], p["schedule"])
            if s == prev:
                out["prev_rows"] = rows
    if ratings.ROSTER_CREDIT:
        try:
            for s in range(season - ratings.ROSTER_YEARS, season):
                if not _has(con, "player_lines", s):
                    load_players(con, s, download_players(s, files_dir))
            out["player_rows"] = load_players(con, season, download_players(season, files_dir))
        except OSError as e:        # ratings still run, from the player rows already stored
            out["players_failed"] = str(e)
    if con.execute("SELECT count(*) FROM rating_fits WHERE season = ?", [prev]).fetchone()[0] == 0:
        ratings.save(con, ratings.fit(con, prev))
    p = download(season, files_dir)
    out["rows"] = load_season(con, season, p["team_box"], p["schedule"])
    out["schedule"] = load_schedule(con, season, p["schedule"])
    if out["rows"]:
        f = ratings.fit(con, season)
        ratings.save(con, f)
        out["as_of"], out["games"] = f.as_of, f.n_games
    return out
