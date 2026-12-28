-- DuckDB schema. Every statement is idempotent so `ncaab init` can run any time.

-- One row per team per season. Conference membership changes between seasons,
-- so the key includes the season.
CREATE TABLE IF NOT EXISTS teams (
    season      INTEGER NOT NULL,   -- 2027 = the 2026-27 season
    team_id     INTEGER NOT NULL,
    school      VARCHAR NOT NULL,
    abbreviation VARCHAR,
    conference  VARCHAR,
    PRIMARY KEY (season, team_id)
);

-- Untouched API payloads. Keep these so new metrics can be derived later
-- without spending API calls again.
CREATE TABLE IF NOT EXISTS raw_game_teams (
    game_id     INTEGER NOT NULL,
    team_id     INTEGER NOT NULL,
    payload     JSON NOT NULL,
    fetched_at  TIMESTAMP NOT NULL DEFAULT current_timestamp,
    PRIMARY KEY (game_id, team_id)
);

-- One row per team per game, flattened from raw_game_teams.
-- Each game appears twice: once from each team's point of view.
CREATE TABLE IF NOT EXISTS team_games (
    game_id         INTEGER NOT NULL,
    team_id         INTEGER NOT NULL,
    season          INTEGER NOT NULL,
    season_type     VARCHAR,          -- regular / postseason / preseason
    tournament      VARCHAR,          -- e.g. NCAA, NIT; NULL in the regular season
    start_date      TIMESTAMP NOT NULL,
    team            VARCHAR NOT NULL,
    conference      VARCHAR,
    opponent_id     INTEGER NOT NULL,
    opponent        VARCHAR NOT NULL,
    opponent_conference VARCHAR,
    is_home         BOOLEAN NOT NULL,
    neutral_site    BOOLEAN NOT NULL,
    conference_game BOOLEAN NOT NULL,
    game_minutes    DOUBLE,           -- 40 for regulation, 45 for one OT, ...

    -- Team box score
    pts   DOUBLE, fgm DOUBLE, fga DOUBLE, fg3m DOUBLE, fg3a DOUBLE,
    ftm   DOUBLE, fta DOUBLE, oreb DOUBLE, dreb DOUBLE,
    tov   DOUBLE, tov_team DOUBLE, ast DOUBLE, stl DOUBLE, blk DOUBLE, pf DOUBLE,
    pts_paint DOUBLE, pts_fast_break DOUBLE,

    -- Opponent box score (same game, other side)
    opp_pts DOUBLE, opp_fgm DOUBLE, opp_fga DOUBLE, opp_fg3m DOUBLE, opp_fg3a DOUBLE,
    opp_ftm DOUBLE, opp_fta DOUBLE, opp_oreb DOUBLE, opp_dreb DOUBLE,
    opp_tov DOUBLE, opp_ast DOUBLE, opp_stl DOUBLE, opp_blk DOUBLE, opp_pf DOUBLE,

    -- Possessions computed here (FGA - OREB + TOV + 0.475*FTA), averaged over
    -- both teams so the two rows of one game agree.
    poss            DOUBLE,
    api_poss        DOUBLE,           -- the API's own estimate, kept for comparison

    PRIMARY KEY (game_id, team_id)
);

-- One row per API call. Used to stay under the monthly free-tier limit.
CREATE TABLE IF NOT EXISTS api_calls (
    called_at   TIMESTAMP NOT NULL DEFAULT current_timestamp,
    endpoint    VARCHAR NOT NULL,
    params      VARCHAR,
    n_rows      INTEGER
);

-- Games used for ratings: both teams are Division I.
-- Non-D1 schools (NAIA, D2, ...) have no conference in the API, so a NULL
-- conference on either side marks an exhibition-level game to drop.
CREATE OR REPLACE VIEW d1_team_games AS
SELECT * FROM team_games
WHERE conference IS NOT NULL
  AND opponent_conference IS NOT NULL
  AND poss > 0
  AND game_minutes > 0;

-- Raw (not opponent-adjusted) season profile per team.
-- Offense columns describe the team's own possessions; def_* columns describe
-- what opponents did against it. Rates are pooled sums, not averages of games.
CREATE OR REPLACE VIEW team_season_profile AS
SELECT
    season, team_id, any_value(team) AS team, any_value(conference) AS conference,
    count(*) AS games,
    sum((pts > opp_pts)::INT) AS wins,

    -- Efficiency (points per 100 possessions) and tempo (possessions per 40 min)
    100 * sum(pts) / sum(poss)            AS off_eff,
    100 * sum(opp_pts) / sum(poss)        AS def_eff,
    40 * sum(poss) / sum(game_minutes)    AS tempo,

    -- Four Factors, offense
    (sum(fgm) + 0.5 * sum(fg3m)) / sum(fga)     AS efg,
    sum(tov) / sum(poss)                        AS tov_pct,
    sum(oreb) / (sum(oreb) + sum(opp_dreb))     AS orb_pct,
    sum(fta) / sum(fga)                         AS ft_rate,

    -- Four Factors, defense (opponent's numbers)
    (sum(opp_fgm) + 0.5 * sum(opp_fg3m)) / sum(opp_fga) AS def_efg,
    sum(opp_tov) / sum(poss)                            AS def_tov_pct,
    sum(opp_oreb) / (sum(opp_oreb) + sum(dreb))         AS def_orb_pct,
    sum(opp_fta) / sum(opp_fga)                         AS def_ft_rate,

    -- Style / shot profile, offense
    sum(fg3a) / sum(fga)                        AS fg3a_rate,
    sum(fg3m) / nullif(sum(fg3a), 0)            AS fg3_pct,
    (sum(fgm) - sum(fg3m)) / nullif(sum(fga) - sum(fg3a), 0) AS fg2_pct,
    sum(ftm) / nullif(sum(fta), 0)              AS ft_pct,
    sum(ast) / nullif(sum(fgm), 0)              AS ast_rate,
    sum(pts_paint) / nullif(sum(pts), 0)        AS paint_pts_share,

    -- Style, defense
    sum(opp_fg3a) / sum(opp_fga)                AS def_fg3a_rate,
    sum(opp_fg3m) / nullif(sum(opp_fg3a), 0)    AS def_fg3_pct,
    sum(stl) / sum(poss)                        AS stl_pct,
    sum(blk) / nullif(sum(opp_fga) - sum(opp_fg3a), 0) AS blk_pct,
    sum(pf) / sum(poss)                         AS foul_rate
FROM d1_team_games
GROUP BY season, team_id;

-- Opponent-adjusted ratings written by `ncaab ratings`.
CREATE TABLE IF NOT EXISTS ratings (
    season      INTEGER NOT NULL,
    as_of       DATE NOT NULL,        -- ratings use games before this date
    team_id     INTEGER NOT NULL,
    team        VARCHAR NOT NULL,
    conference  VARCHAR,
    games       INTEGER NOT NULL,
    adj_o       DOUBLE NOT NULL,      -- pts/100 poss vs an average D1 defense
    adj_d       DOUBLE NOT NULL,      -- pts/100 poss allowed vs an average D1 offense
    adj_em      DOUBLE NOT NULL,      -- adj_o - adj_d
    adj_t       DOUBLE NOT NULL,      -- poss/40 min vs an average D1 opponent
    rank        INTEGER NOT NULL,
    PRIMARY KEY (season, as_of, team_id)
);

-- League-wide constants of each ratings fit, needed for matchup predictions.
CREATE TABLE IF NOT EXISTS rating_fits (
    season      INTEGER NOT NULL,
    as_of       DATE NOT NULL,
    avg_eff     DOUBLE NOT NULL,      -- D1 average pts/100 poss
    avg_tempo   DOUBLE NOT NULL,      -- D1 average poss/40 min
    hca         DOUBLE NOT NULL,      -- home edge in pts/100 poss, per team
    ridge_lambda DOUBLE NOT NULL,
    half_life_days DOUBLE,
    n_games     INTEGER NOT NULL,
    PRIMARY KEY (season, as_of)
);
-- Added after the first release; ADD COLUMN IF NOT EXISTS upgrades old databases.
ALTER TABLE rating_fits ADD COLUMN IF NOT EXISTS prior_regress DOUBLE;

-- Player box scores (players.py): one row per player who appeared in a game.
CREATE TABLE IF NOT EXISTS player_games (
    game_id           INTEGER NOT NULL,
    team_id           INTEGER NOT NULL,
    athlete_id        INTEGER NOT NULL,
    season            INTEGER NOT NULL,
    start_date        TIMESTAMP NOT NULL,
    team              VARCHAR,
    opponent_id       INTEGER,
    name              VARCHAR,
    athlete_source_id VARCHAR,
    position          VARCHAR,
    starter           BOOLEAN,
    minutes           DOUBLE,
    points            DOUBLE,
    usage             DOUBLE,
    offensive_rating  DOUBLE,
    payload           JSON,
    PRIMARY KEY (game_id, athlete_id)
);
ALTER TABLE player_games ADD COLUMN IF NOT EXISTS game_minutes DOUBLE;   -- 40, or more with overtime

-- Women's player box scores, only what ratings.player_start needs. Kept apart from player_games,
-- which switches on the player pages and availability notes of the men's site.
CREATE TABLE IF NOT EXISTS player_lines (
    game_id     INTEGER NOT NULL,
    team_id     INTEGER NOT NULL,
    athlete_id  INTEGER NOT NULL,
    season      INTEGER NOT NULL,
    start_date  TIMESTAMP NOT NULL,   -- UTC
    name        VARCHAR,
    minutes     DOUBLE NOT NULL,
    game_score  DOUBLE NOT NULL,      -- Hollinger's game score
    PRIMARY KEY (game_id, athlete_id)
);

-- Upcoming games (schedule.py). Replaced from the refresh date onward on each refresh.
CREATE TABLE IF NOT EXISTS schedule (
    game_id      INTEGER PRIMARY KEY,
    season       INTEGER NOT NULL,
    start_date   TIMESTAMP NOT NULL,   -- UTC
    status       VARCHAR,
    season_type  VARCHAR,
    tournament   VARCHAR,
    neutral_site BOOLEAN NOT NULL,
    home_team_id INTEGER,
    home_team    VARCHAR,
    away_team_id INTEGER,
    away_team    VARCHAR,
    venue        VARCHAR,
    city         VARCHAR,
    state        VARCHAR,
    fetched_at   TIMESTAMP NOT NULL DEFAULT current_timestamp
);

-- The API's own adjusted ratings, stored for comparison only.
CREATE TABLE IF NOT EXISTS api_ratings (
    season      INTEGER NOT NULL,
    team_id     INTEGER NOT NULL,
    team        VARCHAR NOT NULL,
    conference  VARCHAR,
    off_rating  DOUBLE,
    def_rating  DOUBLE,
    net_rating  DOUBLE,
    fetched_at  TIMESTAMP NOT NULL DEFAULT current_timestamp,
    PRIMARY KEY (season, team_id)
);

-- Betting lines, one row per game per sportsbook. `spread` is the home team's
-- line: -5.5 means home favored by 5.5. Closing values; *_open are the openers.
CREATE TABLE IF NOT EXISTS lines (
    game_id          INTEGER NOT NULL,
    provider         VARCHAR NOT NULL,
    season           INTEGER NOT NULL,
    start_date       TIMESTAMP NOT NULL,   -- UTC
    home_team_id     INTEGER,
    away_team_id     INTEGER,
    spread           DOUBLE,
    over_under       DOUBLE,
    spread_open      DOUBLE,
    over_under_open  DOUBLE,
    home_moneyline   DOUBLE,
    away_moneyline   DOUBLE,
    fetched_at       TIMESTAMP NOT NULL DEFAULT current_timestamp,
    PRIMARY KEY (game_id, provider)
);

-- Pinnacle odds for upcoming games (Pinnacle's guest API), one row per game per fetch.
-- spread is the home team's line: -5.5 means home favored by 5.5. Prices are American.
CREATE TABLE IF NOT EXISTS odds (
    fetched_at        TIMESTAMP NOT NULL,   -- UTC
    matchup_id        BIGINT NOT NULL,
    start_time        TIMESTAMP NOT NULL,   -- UTC
    home_name         VARCHAR NOT NULL,
    away_name         VARCHAR NOT NULL,
    ml_home           DOUBLE,
    ml_away           DOUBLE,
    spread            DOUBLE,
    spread_home_price DOUBLE,
    spread_away_price DOUBLE,
    total             DOUBLE,
    over_price        DOUBLE,
    under_price       DOUBLE,
    PRIMARY KEY (fetched_at, matchup_id)
);

-- Every odds fetch, including failed ones.
CREATE TABLE IF NOT EXISTS odds_fetches (
    fetched_at  TIMESTAMP NOT NULL,         -- UTC
    ok          BOOLEAN NOT NULL,
    n_games     INTEGER
);

-- ESPN play-by-play, reduced to per-team counts per game (no CBBD calls).
-- One row per game seen, so a game with no plays is not fetched again.
CREATE TABLE IF NOT EXISTS pbp_games (
    espn_game_id VARCHAR PRIMARY KEY,
    season       INTEGER NOT NULL,
    game_date    DATE NOT NULL,             -- ESPN's date (US Eastern)
    n_plays      INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS pbp_team_games (
    espn_game_id VARCHAR NOT NULL,
    espn_team_id VARCHAR NOT NULL,
    season       INTEGER NOT NULL,
    game_date    DATE NOT NULL,
    team_name    VARCHAR NOT NULL,          -- ESPN "location", e.g. "Houston"
    opp_espn_id  VARCHAR NOT NULL,
    fga DOUBLE, fga_xy DOUBLE, fgm DOUBLE,
    rim_a DOUBLE, short_a DOUBLE, mid_a DOUBLE, corner3_a DOUBLE, above3_a DOUBLE,
    trans_a DOUBLE, trans_m DOUBLE, oreb DOUBLE, putback_a DOUBLE, tov DOUBLE, press_tov DOUBLE,
    first_action_n DOUBLE, first_action_sec DOUBLE,
    PRIMARY KEY (espn_game_id, espn_team_id)
);

-- One compact copy of each game for its recap (ncaab.recap): shots, score changes, box
-- scores. sheet is NULL when ESPN's summary has too little to recap.
CREATE TABLE IF NOT EXISTS pbp_recaps (
    espn_game_id VARCHAR PRIMARY KEY,
    version      INTEGER NOT NULL,          -- recap.VERSION that wrote it
    sheet        VARCHAR
);

-- AP Top 25, every weekly poll, from ESPN's public API (no CBBD calls). Ranked
-- teams have rank 1-25; teams receiving votes have rank 0.
CREATE TABLE IF NOT EXISTS polls (
    season       INTEGER NOT NULL,
    season_type  INTEGER NOT NULL,          -- ESPN: 1 preseason, 2 regular, 3 postseason (final poll)
    week         INTEGER NOT NULL,
    poll_date    TIMESTAMP NOT NULL,        -- UTC, the release date
    espn_id      VARCHAR NOT NULL,
    team_id      INTEGER,                   -- ours; NULL when the name did not match
    rank         INTEGER NOT NULL,
    points       DOUBLE NOT NULL,
    first_place  INTEGER NOT NULL,
    PRIMARY KEY (season, season_type, week, espn_id)
);
-- ESPN filed the final poll of April 2026 a second time, as a November week. polls.refresh no
-- longer stores such copies; this removes the ones stored before.
DELETE FROM polls WHERE season_type < 3 AND month(poll_date) BETWEEN 4 AND 6;

-- One row per `ncaab report` run: model accuracy and data checks, kept so the
-- trend shows when something degrades.
CREATE TABLE IF NOT EXISTS model_reports (
    run_at   TIMESTAMP NOT NULL,            -- UTC
    league   VARCHAR NOT NULL,
    season   INTEGER NOT NULL,
    report   JSON NOT NULL
);

-- Each AP poll projection the site showed (the last one made before the poll),
-- so it can be scored when the poll comes out.
CREATE TABLE IF NOT EXISTS poll_projections (
    season          INTEGER NOT NULL,
    for_week_after  INTEGER NOT NULL,       -- projection of the poll after this week's poll
    made_at         TIMESTAMP NOT NULL,     -- UTC
    team_id         INTEGER NOT NULL,
    ap_rank         INTEGER NOT NULL,       -- rank in the poll it started from (0 = unranked)
    p_top25 DOUBLE, p_top10 DOUBLE, p_1 DOUBLE,
    rank_med DOUBLE, rank_lo DOUBLE, rank_hi DOUBLE
);

-- Kalshi futures we price (ncaab.kalshi): one row per contract. Public market data, no key.
CREATE TABLE IF NOT EXISTS kalshi_markets (
    ticker       VARCHAR PRIMARY KEY,
    event_ticker VARCHAR NOT NULL,
    season       INTEGER NOT NULL,
    kind         VARCHAR NOT NULL,          -- 'top' (AP top N), 'rank' (AP exactly N), 'reg', 'tourney', 'title', 'poy'
    n            INTEGER,                   -- N for 'top' and 'rank'
    conference   VARCHAR,                   -- for 'reg' and 'tourney'
    target_date  DATE,                      -- the poll's release date, for 'top' and 'rank'
    team_name    VARCHAR NOT NULL,          -- Kalshi's; the player's name for 'poy'
    team_id      INTEGER,                   -- ours (the player's team for 'poy'); NULL when the name did not match
    settle_value DOUBLE                     -- what a Yes contract paid, 0-1 (ties split); NULL = open
);

-- Each contract's price next to our chance at that moment. Live rows are never changed later,
-- so the evals score what the model said before the result was known. Replay rows are rebuilt
-- when the model changes (kalshi_replay).
CREATE TABLE IF NOT EXISTS kalshi_quotes (
    quoted_at  TIMESTAMP NOT NULL,          -- UTC
    ticker     VARCHAR NOT NULL,
    source     VARCHAR NOT NULL,            -- 'live', 'ahead' (AP polls 2-4 weeks out, unproven),
                                            -- 'awards' (player of the year, unproven), or
                                            -- 'replay' (past prices, model rebuilt as of then)
    yes_bid    DOUBLE,
    yes_ask    DOUBLE,
    volume     DOUBLE,
    model_p    DOUBLE NOT NULL,             -- expected payout of a Yes contract
    model_lo   DOUBLE,                      -- lowest and highest of the model's versions
    model_hi   DOUBLE,
    PRIMARY KEY (quoted_at, ticker, source)
);
ALTER TABLE kalshi_quotes ADD COLUMN IF NOT EXISTS last_trade_at TIMESTAMP;   -- UTC, the newest trade before quoted_at;
ALTER TABLE kalshi_quotes ADD COLUMN IF NOT EXISTS last_price DOUBLE;         -- its Yes price. NULL: never traded, or not looked up
ALTER TABLE kalshi_quotes ADD COLUMN IF NOT EXISTS yes_bid_size DOUBLE;   -- contracts wanted at yes_bid; NULL before 2026-12-28
ALTER TABLE kalshi_quotes ADD COLUMN IF NOT EXISTS yes_ask_size DOUBLE;   -- contracts for sale at yes_ask
ALTER TABLE kalshi_quotes ADD COLUMN IF NOT EXISTS skip VARCHAR;          -- women and 'awards': why a value was held back, 'player' or 'size'

-- The model version (futures.REPLAY_VERSION) behind the stored replay rows. At most one row.
CREATE TABLE IF NOT EXISTS kalshi_replay (
    version INTEGER NOT NULL
);
