# ncaab

KenPom-style ratings and matchup analysis for NCAA men's basketball, with a women's copy (see [Women's site](#womens-site-ncaaw)).
Men's data comes from the [CollegeBasketballData API](https://collegebasketballdata.com) and is stored in a local DuckDB file.

## First run

1. Get a free API key at https://collegebasketballdata.com.
2. `cp .env.example .env`, then paste the key after `CBBD_API_KEY=`.
3. `uv run ncaab backfill --dry-run` shows the plan (about 150 API calls for 6 seasons).
4. `uv run ncaab backfill` loads 2021-22 through the current season.
5. `uv run ncaab status` shows games per season.

## Dashboard (always on)

A public dashboard on GitHub Pages, rebuilt twice a day and on every push to `main` by GitHub Actions (`.github/workflows/daily.yml`):

| Page | What it shows |
|---|---|
| Ratings | Every D1 team: AdjEM, AdjO, AdjD, tempo, schedule strength, 7-day rank change, availability flags; an offense-vs-defense chart |
| Games | The next 7 days, projected at the real venue: score, spread, win probability, who is missing, and Pinnacle's line when posted |
| Past games | Every finished game (also linked from Games, team pages and Matchup): a written recap, where the margin came from, game flow, a shot chart per team, takeaways for each team, team stats and box scores (men only) |
| Matchup | Any two teams: projection at their next meeting's venue (or one you pick), Pinnacle's spread, total and moneyline next to the model's, each team's strengths and weaknesses, the key battles, the style matchup, players to watch on each side, and who is missing. Every game row links here |
| Availability | Your injury notes, then rotation players who missed recent games or lost minutes |
| Bracket | After Selection Sunday: each team's chance to reach each round. Before it: last season's bracket as the model saw it the day before, next to what happened |
| AP poll | Next week's AP Top 25, projected: each team's likely rank, 80% range, and chance to be top 25, top 10, and No. 1, plus how earlier projections did |
| Futures | Kalshi's AP poll, conference and player of the year futures: our chance, the price, the value after fees, and how past values turned out. The women's page covers the national title and conference tournaments |
| Model | The report card: accuracy of the shown projections so far this season, next to the closing line, win-probability calibration, agreement with NET and the AP poll, data checks, and the trend |
| Team (click any team) | Rating by week, opponent-adjusted percentiles, shot profile and pace, players to watch, regression watch, rotation with status, upcoming games, recent results |

The Men / Women switch in the header opens the women's copy at `/w/`.

Each run does this:

1. Runs the tests, then restores the database from the Actions cache.
2. `uv run ncaab daily`: fetches games, player box scores and betting lines since the last stored game (2-day overlap), fetches ESPN play-by-play since the last stored day, refits the ratings, and refreshes the schedule when it is over 3 days old. About 3 API calls a run, plus 5 for a schedule refresh (and, once, 6 for last season's lines and 24 for its box scores). On the first run (empty cache) it also loads last season: about 45 calls. `--history 2022` also loads each older season's games (about 25 calls) and box scores (about 24), once. Play-by-play uses ESPN, not the API quota. Games stored before recaps existed are fetched from ESPN once more, newest first, within the same 15-minute limit, so the first runs take longer.
3. Saves the database back to the cache.
4. `uv run ncaab daily --women`: rebuilds the women's database from the sportsdataverse files (no API calls, not cached). This step may fail without stopping the run.
5. `uv run ncaab site --out site`: builds the static site. It makes no CBBD API calls. It does fetch Pinnacle's lines and ESPN's injury feed, and both fail soft. A bad row in `injuries.csv` or `brackets/<season>.csv` stops the run here.
6. `uv run ncaab site --women --out site/w`: builds the women's site, only when step 4 succeeded. A failure here drops `site/w` and leaves the men's site to deploy.
7. `scripts/smoke_site.py`: loads every page in headless Chromium at desktop and phone widths. A JavaScript error, an empty page, or a page wider than a phone screen stops the run.
8. Publishes `site/` to GitHub Pages. A failed step leaves the live site on its last good version.

**Setup (once):** add the API key as a repository secret, and set Pages to deploy from GitHub Actions. Run the workflow by hand from the Actions tab (or `gh workflow run daily.yml`) to publish right away.

**Preview locally:** `uv run ncaab site`, then `python3 -m http.server 8765 --directory site` and open http://127.0.0.1:8765.

**Availability, not injuries.** The data API has no injury reports. ESPN's public injury feed is checked on every build, but in Dec 2026 it listed no college players at all (59 power-conference rosters, 907 players, zero entries). So availability comes from box scores: a player who does not appear in a box score did not play. A rotation player (15+ minutes a game, 3+ games) is flagged when he missed the team's latest game, missed 2+ in a row, or played under half his usual minutes in each of the last 3. Box scores cannot say why. `uv run ncaab availability [TEAM]` prints the same list.

**Injury notes.** Box scores only show an absence after the game. For news you hear first, edit `injuries.csv` in the repo (on github.com: open the file, click the pencil, commit). The push rebuilds the site in about 3 minutes.

```csv
team,player,status,note,until
Illinois,Andrej Stojakovic,questionable,hamstring,2026-12-21
```

- `status`: `out`, `doubtful`, `questionable`, or `available` (clears a box-score flag for a player who is back).
- `until`: optional last day the note applies. Past it, the note is ignored, so you never have to clean up.
- Team names are forgiving. Player names match the box score, ignoring case and punctuation; a name that matches nobody is still shown, with a warning in the build log.
- The repo is public, so notes are public.

**Missing players and projections.** Projections do not change for missing players. `uv run ncaab absence --start 2026-11-25 --end 2026-12-13` measures the effect on past games (ratings refit before each game day). On 839 games in Dec 2026 it found none: k = -0.25 ± 0.95 points per 1.0 of missing minute share, and the adjustment made out-of-sample error slightly worse (12.01 → 12.06). Weighting by scoring share instead of minutes gave the same answer. Rerun it later in the season; if it reports a reliable effect, set `ABSENCE_K` in `src/ncaab/site.py` and the matchup page applies it.

**Betting lines.** Each build fetches Pinnacle's current college lines (spread, total, moneyline, American odds) from the unauthenticated API behind pinnacle.com: two requests, no key. The API is unofficial and can change or block without notice; when it fails, the site builds without lines and the stored copy stays. Pinnacle posts most college lines on game day, so the 3 PM ET run catches most of that night's games. A Pinnacle game is matched to the schedule by start time (within 12 hours) and team names; spelling differences go in `ALIASES` in `src/ncaab/odds.py`, and the build log lists any game it could not match. Every fetch is kept in the `odds` table. "Win chance" is the moneyline's implied probability with Pinnacle's margin removed. In the 2022–26 backtest the closing line was more accurate than the model (see "Against betting lines").

**Bracket.** On Selection Sunday, add `brackets/2027.csv` (format in the Bracket simulator section) and push.

**Caveats:**
- The local database and the Actions database count API calls separately. Both draw on the same monthly quota.
- GitHub turns off scheduled workflows after 60 days with no repository activity. The workflow re-enables itself on every run to prevent this.
- If the Actions cache is evicted, the next run rebuilds from the API (about 45 calls).

## Daily update (local)

`uv run ncaab update` re-pulls the last 3 days. Each run costs one API call.
Games that are still unfinished are skipped. The next run picks them up.

To run the update every morning at 7:00, add this line with `crontab -e` (use your own path to the project; `which uv` gives the uv path):

```
0 7 * * * cd /path/to/ncaab && $HOME/.local/bin/uv run ncaab update >> data/update.log 2>&1
```

## Ratings

`uv run ncaab ratings` fits opponent-adjusted ratings for the current season and prints the power-conference top 25. Every D1 team is rated; `--confs` and `--all` only change what is printed.

| Option | Effect |
|---|---|
| `--season 2026` | Rate another season |
| `--as-of 2027-02-01` | Use only games on or before that date |
| `--prior 0.9` | Start each team at this share of its preseason starting point (see "Preseason priors"); `0` turns the prior off |
| `--ridge 300` | How hard each team is pulled toward its starting point (100 when there is no prior) |
| `--half-life 30` | Weight recent games more (days until a game counts half) |
| `--all` | Print all conferences |

`uv run ncaab compare` fetches the API's own adjusted ratings (1 call) and prints the correlation with ours.

Daily routine: `uv run ncaab update`, then `uv run ncaab ratings`.

## Matchups

```
uv run ncaab matchup Illinois Houston            # neutral site (March)
uv run ncaab matchup Duke "North Carolina" --home b
uv run ncaab matchup Duke "North Carolina" --next     # venue of their next scheduled game
uv run ncaab schedule Illinois                         # a team's upcoming games
```

`--next` looks up the teams' next scheduled game and projects it at that venue: home court or neutral site. The schedule (date, tip time, venue, neutral flag) comes from the API's games endpoint. The full rest of the season is about 5 calls. It is stored in the `schedule` table, and it refreshes automatically when it is more than 3 days old (`ncaab schedule TEAM --refresh` forces it). If the teams have no upcoming game, the projection uses a neutral site and says so.

The report shows the projected score, margin, win probability, both teams' ratings, a Four Factors comparison (each team's offense against the other's defense, as D1 percentiles), and style flags: edges, strength-vs-strength battles, three-point reliance against three-point defense, and pace clashes.

- **Formula:** possessions = `adj_t_A + adj_t_B − avg_tempo`; A pts/100 = `adj_o_A + adj_d_B − avg_eff (± hca)`.
- **Win probability:** `Φ(margin / 11.4)`. The 11.4 minimizes log loss on 12,959 regular-season games predicted from earlier ratings (see Backtest). Override it with `--sd`.
- **Team names:** matching ignores case and punctuation (`st johns` finds St. John's), and typos get suggestions.
- **Four Factors:** adjusted for opponents (see Team profiles). `--json` prints everything, including all 10 stats head to head.

Columns: `adj_o` / `adj_d` = points scored / allowed per 100 possessions against an average D1 team (lower `adj_d` is better); `adj_em` = `adj_o − adj_d`; `adj_t` = possessions per 40 minutes against an average D1 team.

Raw (unadjusted) Four Factors and style stats per team-season are in the `team_season_profile` view.

## Team profiles and the scout skill

```
uv run ncaab profile Illinois           # strengths, weaknesses, style
uv run ncaab profile Illinois --json    # the same, as data
```

`profile` lists every stat where a team ranks in the top 20% of D1 (strength) or bottom 20% (weakness), on offense and defense, plus style stats and schedule strength.

**Opponent adjustment.** Ten stats are each fit with the same additive ridge model as the ratings: eFG%, turnover rate, offensive rebound rate, free throw rate, 3P%, 2P%, steal rate, block rate, 3-point attempt rate, and assisted share. A team that has played weak defenses no longer looks like a great shooting team. Each stat's value means "against an average D1 opponent".

Checked out of sample (fit Dec 15 and Feb 1, 2023–2026, predict each game's rates over the next 30 days, 20,754 team-games): the adjusted stats cut prediction error by 5.9–9.1% against the raw season numbers, on all 10 stats. The ridge strength (8 games) was picked on the same check; 4–16 all do about as well.

**Scout skill.** `.claude/skills/scout/SKILL.md` is a Claude Code skill for this project. Ask Claude to "scout Illinois vs Houston" or "break down Duke's strengths and weaknesses", or type `/scout Illinois Houston`. It runs `matchup --next --json` (so the report uses the real venue of the teams' next game) or `profile --json`, and writes a report: bottom line, each team's identity, the key battles where strengths meet weaknesses, how each team wins, and caveats. It uses only the numbers the command returns.

## Bracket simulator

```
uv run ncaab bracket brackets/2027.csv                     # this season's bracket
uv run ncaab bracket --history 2026                        # replay a past tournament
uv run ncaab bracket --history 2026 --write brackets/2026.csv   # save it as a template
uv run ncaab bracket --backtest                            # score the simulator, 2022-2026
```

The simulator plays the whole tournament 20,000 times (`--sims`). Each game is a weighted coin flip with the neutral-site matchup win probability. The output is each team's chance of reaching each round, plus a filled bracket: each game goes to the team more likely to advance.

**On Selection Sunday:**

1. Run `uv run ncaab update`, then `uv run ncaab ratings`.
2. Copy `brackets/2026.csv` to `brackets/2027.csv`.
3. Replace the teams with the new bracket: one `region,seed,team` row per team.
4. Run `uv run ncaab bracket brackets/2027.csv`.

Bracket file rules:

- Exactly 4 regions. The order in which regions first appear sets the Final Four: region 1 plays region 2, and region 3 plays region 4.
- Each region needs seeds 1–16. Two teams on one seed line make a First Four game.
- Row order inside a region does not matter. Team names use the same forgiving lookup as `matchup`.

**Simulator backtest, 2022–2026** (ratings frozen before the First Four):

| Round reached | Brier skill vs. "every team equal" |
|---|---|
| Round of 32 | 34% |
| Sweet 16 | 40% |
| Elite 8 | 22% |
| Final Four | 18% |
| Title game | 11% |
| Champion | 8% |

Every champion was in the model's top 8 title chances, and 4 of 5 were in its top 4. The model's favorite (20–25% each year) never won. Title odds are low for everyone, so 5 seasons cannot say much about the later rounds.

## Backtest

```
uv run ncaab backtest           # every NCAA tournament game, 2022-2026
uv run ncaab backtest --tune    # grid-search --ridge, --prior, and --half-life
uv run ncaab backtest --to-date # this season so far: each game day predicted from the days before it
uv run ncaab backtest --women   # add to any of the above for women's games (data/ncaaw.duckdb)
```

`backtest` fits ratings on games through the day before the First Four, then predicts every NCAA tournament game. It prints accuracy, Brier score, log loss, margin error, a calibration table, and the biggest upsets.

`--tune` scores each setting on regular-season games instead: fit at Nov 25, Dec 10, Dec 25, Jan 10, Jan 15, Feb 1, Feb 15, and Mar 1, then predict the next 14 days. Settings are chosen there, not on the tournament, because 67 tournament games a season are too few to tune on without fitting noise.

Results, 2022–2026, 335 tournament games, current defaults:

| Metric | Value | Coin flip |
|---|---|---|
| Favorite won | 70.7% | 50% |
| Brier score | 0.186 | 0.250 |
| Log loss | 0.548 | 0.693 |
| Margin RMSE | 11.9 pts | |

- Predicted win chances match outcomes within 3 percentage points in every calibration bin.
- Without a prior, ridge 100 beat the first guess of 250 on the regular-season holdout (2.6 standard errors) and on the tournament (3.1 standard errors).
- Recency weighting (`--half-life`) helped slightly on the holdout but hurt on the tournament, so it stays off.

### Against betting lines

```
uv run ncaab lines --first 2022 --last 2026    # about 30 API calls, once
uv run ncaab market --first 2022 --last 2026   # no API calls, about 40 seconds
```

`market` refits the ratings every game day from games before that day, then compares each prediction with the closing line (the mean across sportsbooks the API lists). Run Dec 14, 2026, on 26,583 games:

| | Model error | Closing-line error | Model adds to the line? |
|---|---|---|---|
| Spread, Nov–Dec | 12.15 pts | 11.64 pts | a little: slope 0.19 ± 0.03 |
| Spread, Jan–Mar | 11.07 pts | 10.87 pts | no: −0.04 ± 0.04 |
| Spread, NCAA tournament | 11.84 pts | 11.63 pts | no: −0.17 ± 0.34 |
| Total, all | 16.94 pts | 16.52 pts | no: −0.07 ± 0.03 |

- The closing line beats the model everywhere. Blending the two (leave one season out) improves on the line by 0.005 points: nothing.
- Betting the model's side at the close wins 49–51% in every gap bucket except 6+ points (53.9% ± 2.7%, 1,373 bets). That's not reliably above the 52.4% break-even at −110.
- Against the opening spread (7,315 games with an opener, 2025–26) the model does add information: slope 0.34 ± 0.05, and the line moves 11% of the way toward the model by close. Still, the opener's error is lower than the model's (11.32 vs 11.43), and no gap bucket at the open clears break-even reliably.
- The slope is the share of the model's gap from the line (model − line) that shows up in the result (actual − line). 0 means the line already knows everything the model knows.

### Line-fitted ratings (used for projections)

`src/ncaab/lineratings.py` fits one rating per team to the closing spreads of games already played: home margin = r_home − r_away + home edge. It uses ridge regression (λ 0.25) toward last season's final line ratings × 0.9, with a 90-day half-life on older games. The site's projections, the matchup page, and the bracket simulation average this margin 50/50 with the stats model's. Win probability = Φ(margin / 10.7). Rankings and key battles stay on the stats model. Totals are blended too (see "Line-fitted totals" below).

Settings were tuned on 2023–24 only, then scored once on 2025–26 (10,739 games, each predicted from data before its day):

| Predictor | Next-day error | 7 days ahead | Tournament, frozen before the First Four (134) |
|---|---|---|---|
| Stats model | 11.51 | 11.56 | 10.90 |
| Line-fitted ratings | 11.45 | 11.48 | 10.86 |
| **50/50 average** | **11.37** | **11.41** | **10.80** |
| Closing line (for reference) | 11.23 | 11.22 | 10.93 |

- The average beats the stats model by 3.4 ± 0.8 in mean squared error (next day), in every phase of the season. It closes about half the gap to the closing line.
- Line ratings alone help mainly in Nov–Dec; from January on the stats model is slightly better. Their misses only partly overlap (correlation 0.37), which is why the average beats both.
- Φ(margin / 10.7) had the best log loss on 2023–24. On 2025–26 its calibration bins were within 0.9 points of the actual win rates (stats model at 11.4: within 2.1).
- **Swapped lines.** Some stored spreads have the two teams the wrong way round, mostly at neutral-site events in November (45–115 games in 2021–22, 2022–23 and 2025–26; a handful in the other seasons). `lineratings.repair` turns a spread around when it is 7+ points from what all the other lines imply for those teams and the flipped number is less than half as far. The bar is 2 points when sportsbooks contradict each other, and 15 at a true home site. It never looks at final scores or the stats model. Check: against final scores, the 2021–22 spreads it flipped missed by about 21 points as stored and 11 after. The tables above were measured before this repair; 2025–26 next-day error for the shown margin moved from 11.408 to about 11.40.
- `ncaab daily` fetches last season's lines once (about 6 API calls), then this season's since the last stored game (about 1 call a run). Without stored lines the site falls back to the stats model alone.

### Line-fitted totals (used for projections)

The same idea, applied to the closing over/under: total = μ + t_home + t_away. One number per team, ridge λ 1 toward last season's final total ratings × 0.5, with a 45-day half-life. The site's projected total (Games page, matchup page) is the 50/50 average of this total and the stats model's. Men only, because there are no women's lines.

Tuned on 2022–23 and 2023–24, then scored once on later seasons. Each game was predicted from lines before its day:

| Season | Games | Stats model | **50/50 average** | Closing total (reference) | Gain in squared error |
|---|---|---|---|---|---|
| 2024–25 | 4,868 | 16.67 | **16.60** | 16.27 | 2.2 ± 1.1 |
| 2025–26 | 5,249 | 17.34 | **17.23** | 16.94 | 3.8 ± 1.1 |
| 2026–27 (to Dec 14) | 1,504 | 17.30 | **17.09** | 16.71 | 7.5 ± 2.5 |

- The average closes 20–35% of the gap to the closing total. It does not beat the line, so it is a better projection, not a betting edge.
- The two totals' misses are highly correlated (0.95–0.97), which is why the gain is small.
- Nearby settings score within 0.01 points (λ 0.25–1, carry-over 0.5–0.9, half-life 45–90 days).
- Closing totals were not set too high in this data. Games went 0.1–1.3 points over the consensus close each season, and unders won 48–51%. So there is no built-in "under" lean.

### Lopsided games

The ratings are ridge fits, so they compress the extremes. Walk-forward, 2022–23 to 2026–27, the projected favorite beat the projected margin by +0.8 points at 15–20, +1.6 at 20–25 and +2.5 at 25–40 (men). For women the gap was +2.3 at 30–40 and +5.8 at 40+. Favorites of the closing line show no such gap. `src/ncaab/blowout.py` widens the projected margin past a threshold:

    margin' = margin + c × sign(margin) × max(|margin| − k, 0)      men c 0.08, k 8; women c 0.10, k 15

- Tuned on 2022–23 and 2023–24, scored once on 2024–25 to 2026–27. Squared margin error fell in all six season × league cells.
- In games projected 15+ apart, the error fell from 12.25 to 12.17 (men, 2025–26) and from 13.08 to 12.97 (women, 2025–26). The overall error barely moves (men 2025–26: 11.454 → 11.445).
- After widening, the bias shrinks in every bin over 20 points and keeps its sign. It still under-corrects at the extremes (women 40+: +2.6).
- Win chances use the margin before widening. Widening changed test log loss by +0.0001 ± 0.0001, so the tuned 10.7 / 11.4 / 11.8 stay.
- The bracket simulator uses win chances only, so widening does not change it.

**Tested and not used** (tuned on 2022–23 and 2023–24, tested on 2024–25 to 2026–27):

| Idea | Result |
|---|---|
| A separate home-court edge per team | First-half vs second-half correlation 0.03 (men), 0.02 (women): noise |
| Win-probability spread that grows with pace or with margin size | Log loss change −0.00004 ± 0.00005 (men), +0.00015 ± 0.00014 (women): noise |

## Women's site (NCAAW)

The dashboard has a women's copy at `/w/` (the Men / Women switch in the header). CBBD has no women's data, so it comes from the [sportsdataverse](https://github.com/sportsdataverse/sportsdataverse-data) season files: ESPN box scores and schedules, one Parquet file per season, CC BY 4.0, updated daily upstream. `src/ncaab/women.py` loads them into the same tables as the men's data, in `data/ncaaw.duckdb`.

```bash
uv run ncaab daily --women              # this season (and the last 3 once): no API calls, ~5 s
uv run ncaab site --women --out site/w  # after the men's site, which replaces site/
```

The rating model is the men's, tested on women's games (2022–23 to 2025–26, each projected from ratings fit on earlier games only):

| | Women | Men, same seasons |
|---|---|---|
| Regular-season games | 18,313 | 19,176 |
| Favorite won | 75.4% | 70.8% |
| Margin RMSE | 12.1 | 11.4 |
| NCAA tournament winners picked (268 games) | 80.2% | 71.6% |
| Home-court edge | 2.85 pts | 3.02 pts |
| Win-probability spread (`MARGIN_SD`) | 11.8 | 11.4 |

Win probabilities landed within 2 points of actual results in every 10-point band (about 3,500 games each). The women now have their own settings (`src/ncaab/settings.json`): ridge 200 (men 300), recency half-life 120 days (men: off), and 100% of last season's rating as the starting point (men 80% at the time). On the 2021–22 to 2025–26 holdout they beat the men's settings in all 5 seasons: margin RMSE 12.085 → 12.046, log loss 0.4858 → 0.4839, and in the NCAA tournaments (not used to choose them) RMSE 12.24 → 12.11. This season through Dec 13, margin RMSE fell from 13.08 to 12.98 and the margin slope from 1.09 to 1.00 (the old settings underpredicted margins). The win-probability spread stays 11.8: 12.3 helped the regular season by 0.0002 in log loss and hurt the tournaments by 0.002. Opponents' three-point percentage carried over from Nov–Dec to Jan–Mar at 0.00–0.07 for women (the team luck note uses these numbers); the share of threes allowed at 0.51–0.57.

Not on the women's site yet: player pages and availability (the player box scores are loaded, but only for the ratings' starting point), shot profile and pace, betting lines (no free women's source found), and the bracket (the files have no seeds; a `brackets/w/<season>.csv` file would supply them in March).

## AP poll projection

`ncaab polls` projects next week's AP Top 25 (men's and women's), for questions like who will be ranked next week and who can reach No. 1.

```bash
uv run ncaab polls                    # fetch polls, project the next one
uv run ncaab polls --women
uv run ncaab polls --backtest         # score the method on past seasons
```

**How it works.**

1. Every weekly AP poll since 2021–22 comes from ESPN's public API (`polls` table; about 20 requests a season, no CBBD calls). Men's ESPN team ids are matched to ours by name; every team matched.
2. A linear model learns how voters move a team from one poll to the next, separately for ranked and unranked teams. Inputs: this week's vote share (points ÷ 25 × voters), our rating, wins, losses, whether the team avoided a loss, upset wins (weighted by how unlikely), votes held by the teams it beat, bad losses (weighted by how likely the win was), and the margin against expectation. A win moves a team less the closer it already is to every vote. Noise is drawn from the model's real misses on similar teams: by rank or votes, and by whether the week was quiet, had a win that mattered, or had a loss. For the men, losses and wins over teams with votes also count more early in the season, and one week's big wins level off (see "Early season" below).
3. The week's games are simulated 4,000 times from this site's win probabilities. Games already played count with their real results. Each simulation produces a poll; the projection is the spread of ranks across them. In 60% of them, ranked teams that did not lose keep their order, because voters mostly do that. A team that beat opponents holding at least 0.7 of the votes (about one top-7 team) can still move up in them.

**Season edges.** The preseason poll stands until the first Monday at least 6 days after the first game, so its projection covers that whole stretch. Until 90% of teams have played, last season's ratings (pulled toward average, as in the preseason prior) stand in. From the preseason polls of 2022, 2023, 2024 and 2026, the projection beat how often teams near each rank kept their place in all four (log loss summed over six cutoffs: 26.6 against 31.7 before the games, 14.9 against 31.7 after). After the last poll before the NCAA tournament nothing is projected: the final poll follows the tournament, and this model did worse on it than current rank alone. ESPN filed the final poll of April 2026 a second time as a November week; such copies are dropped.

**Backtest.** Each of 2021–22 to 2025–26 was held out in turn: the model was fit on the other seasons, then every week of the held-out season was projected before its games (86 weeks a league). Baselines: "no change" (next poll = this poll) and "persistence" (how often a team at each rank stayed in the top 25, from the other seasons).

| | Men | Women |
|---|---|---|
| Top-25 membership, Brier score (lower is better): model / persistence | 0.049 / 0.060 | 0.032 / 0.039 |
| No. 1, Brier × 100: model / persistence | 0.62 / 0.73 | 0.15 / 0.16 |
| Top 25 named correctly, per week: model / no change | 22.7 / 22.7 | 23.6 / 23.6 |
| Rank miss for teams ranked both weeks: model / no change | 2.52 / 2.55 | 1.65 / 1.72 |
| Real rank inside the 80% range | 84% | 86% |

The model beats persistence on top-25 chances in all 10 league-seasons. It does not beat "no change" as a single best guess of rank: most teams barely move, and the value is in the probabilities. Known weakness: ranked 16–20 teams that lose are still overrated (81% to stay, 74% stayed), and unranked teams with at least 1% of the points that do not lose are still underrated (34% to get in, 42% did).

**Change of 2026-12-25.** Kalshi's prices showed the earlier model was wrong near the cutoffs: it had a No. 24 with no loss that week at 39% to stay ranked, and No. 24 and 25 teams like it had stayed 83 times in 86. Log loss per poll on held-out men's seasons, averaged before and after the week's games (lower is better; about 40 variants were compared on the same seasons, so expect somewhat less in future):

| | No. 1 | Top 2 | Top 3 | Top 5 | Top 10 | Top 25 |
|---|---|---|---|---|---|---|
| Before | 1.10 | 1.67 | 2.19 | 3.57 | 4.54 | 10.01 |
| After | 1.06 | 1.58 | 2.08 | 3.27 | 3.95 | 8.00 |
| Seasons better | 4 of 5 | 5 of 5 | 4 of 5 | 5 of 5 | 5 of 5 | 5 of 5 |

On the first six polls of 2026–27, not used to fit the model or set its constants (though we looked at them along the way), it was better overall (sum 28.5 against 29.7) but worse for the top 5 (6.6 against 5.7).

**Big wins, same day.** Keeping the order undervalued wins over the very best teams. Men's teams 1 to 5 places outside the top 5 or top 10 that did not lose and beat a top-10 team got in 82% of the time (51 cases); the model said 58%. They may now move up out of the kept order, and it says 70%. Teams that beat No. 11 to 25 were already about right (47% said, 46% did). Log loss per poll, averaged before and after the week's games, before → after:

| | No. 1 | Top 2 | Top 3 | Top 5 | Top 10 | Top 25 | Sum |
|---|---|---|---|---|---|---|---|
| Men 2022–26, held out | 1.06 → 1.08 | 1.58 → 1.60 | 2.08 → 2.05 | 3.27 → 3.11 | 3.95 → 3.88 | 8.00 → 8.00 | 19.94 → 19.71 |
| Men 2026–27, six polls | 1.35 → 1.21 | 2.85 → 2.72 | 2.70 → 2.57 | 6.91 → 6.40 | 7.15 → 6.57 | 7.99 → 7.99 | 28.95 → 27.46 |
| Women 2022–26, held out | 0.49 → 0.51 | 1.16 → 1.17 | 1.60 → 1.58 | 2.20 → 2.20 | 2.95 → 2.90 | 5.43 → 5.43 | 13.83 → 13.79 |

About 12 variants were compared on the men's 2022–26 seasons. The other two rows were not used to choose; the women's difference is within noise, and No. 1 and top 2 were slightly worse in both leagues over 2022–26.

**Early season, 2026-12-27 (men only).** The model treated a December result like a February one. In November and December voters move teams much further after one result. Two terms now let losses, and wins over teams with votes, count more early on. Their weight fades as exp(-weeks / 6) from November 8. Misses are also drawn apart for the first six weeks, and one week's big wins level off, because three top wins in a week had put a team at No. 1 that voters put 7th.

| Log loss per poll, sum over the cutoffs (lower is better) | Before | After | Seasons better |
|---|---|---|---|
| Men 2022–26 held out, week's games played | 12.26 | 11.05 | 5 of 5 |
| Men 2022–26 held out, before the games | 26.75 | 26.23 | 4 of 5 |
| Women 2022–26 held out, games played | 9.74 | 9.53 (within noise) | 4 of 5 |

The women's gain was within noise (0.22, standard error 0.26), so their model is unchanged (`poll_early` in `settings.json`). Checks against overcorrecting, on the men's held-out seasons:

- Early in the season, teams that beat opponents holding half the votes or more were 5.5 points of vote share too low. With the tested five-term version they were 2.0 too low, so it does not overshoot.
- Half the correction gained less, and one and a half times gained less.
- With the weeks shuffled, so that "early" meant nothing, the same terms made the model worse in five tries of five.
- Two terms did nearly as well as five (within 0.05), so only two were kept.
- Fitted only on earlier seasons, the five-term version was better for 2025 and 2026 but slightly worse for 2024, which had two seasons to learn from.

About 35 variants were compared on these seasons, and the leveling-off was added after seeing a November 2026 miss, so expect somewhat less in future.

Each projection the site shows is stored (`poll_projections`) and scored on the Model page when its poll comes out.

## Kalshi futures

`ncaab futures` prices Kalshi's college basketball futures with our model and keeps score. Prices come from Kalshi's public market data: no key, and nothing here can place an order.

```bash
uv run ncaab futures                  # fetch prices, price them, store both, show the values
uv run ncaab futures --replay         # also price contracts that already paid out, at their old prices
uv run ncaab futures --backtest       # score the model on past seasons (no prices)
uv run ncaab futures --women          # the women's title and conference tournaments (also with --backtest)
```

**What is priced (men).** The next AP poll and the polls 2 to 4 weeks out (top 5, 10, 25 and exact rank 1, 2, 3), and the regular-season and tournament champions of the ACC, Big Ten, Big 12, SEC and Big East. The final AP poll in April, later weekly polls, and national title, seed and win-total markets are not priced.

**Our chance.**

- Next AP poll: the poll projection above, as it is.
- AP polls 2 to 4 weeks out (unproven): see below.
- Conferences: the remaining conference games and the bracket are simulated 20,000 times. Strength is the same 50/50 blend of stats and line ratings as game projections, plus random drift before March (1.5 points at 74 days). Seeding ties are broken at random. Tournament prices stop once the tournament starts.
- Range: the chance from each rating alone, including CollegeBasketballData's own rating (1 API call a day). Our two ratings can miss the same way; the third is a check, and never changes our chance. For the AP poll, the range holds 90% of our chances when the model is refit 40 times on past polls redrawn at random, with the keep-order share at 0.5, 0.6 or 0.7. It shows how much a chance depends on the polls we learned from, not news or voters acting in a new way. On held-out men's seasons 2022–26, sides we gave 65–80% won 73% (average range 65–81%), 80–90% won 90% (79–91%), and 90–97% won 95% (91–97%).

**Value.** Our chance minus the asking price minus Kalshi's taker fee (0.07 × price × (1 − price)), per $1 contract. The site lists it when it is 3¢ or more, still above zero across the whole range, and the bid-ask gap is 20¢ or less.

**One page layout.** The men's and women's pages share one renderer (`renderFutures` in `app.js`) and one row format (`contract_row` in `futures.py`): same columns, order and wording. A section shows only when it has data, so later AP polls appear for men and held-back values for women. The amount for sale is shown for both, but only the women's markets and player of the year hold a value back for it.

**Last trade.** The site shows the last Yes price paid and how long before our prices that was. Many contracts go days without a trade, so their bid and ask are only offers. One request per contract that has traded, and only when its volume has changed since the last run.

**Why.** Each listed value has a short reason, written from the data at every site build (`futures_why.py`). A poll reason gives the week's results and how often past teams in the same spot did what the contract needs. A conference reason gives the rating gap, the games left against the best rivals, and the least favorable rating. The past counts are context only. Tested without the ranked-win part, on the 87 polls of 2022-26: when they differed from our held-out chance by more than 10 points (796 cases), our chance was closer in every season. The reasons do not change our chance, and do not cover injuries or news.

**AP polls 2 to 4 weeks out (unproven).** `src/ncaab/pollahead.py` uses two methods:

1. Path: simulate the season week by week, 4,000 times, feeding each simulated poll into the next week. Our ratings also move at random, by the weekly amounts seen in past seasons, and part of each team's miss carries over from week to week (about 13% on 2022-26). Conference tournaments that have not begun are played as seeded brackets, because their pairings are not known.
2. Direct: a logistic model from a team's votes, rank and rating to its chance of being in the top N that many polls later, started from the simulated next poll.

Two polls out our chance is the path; three and four out it is the average. The range is the two methods, so a value is listed only when both find it. "Weeks out" counts polls from the latest one. These contracts are stored under their own source (`ahead`), listed apart on the site, and scored apart, so they never change the record of the next poll.

| Log loss per poll, each of 2021-22 to 2025-26 held out (lower is better) | 2 out | 3 out | 4 out |
|---|---|---|---|
| Current rank alone | 44.9 | 54.3 | 61.0 |
| Direct | 41.3 | 50.1 | 56.6 |
| Path | 39.7 | 48.5 | 55.1 |
| **Ours** | **39.7** | **48.8** | **55.3** |
| Ours, once the current week's games are over | 30.6 | 41.6 | 49.0 |

Ours beat rank alone and the direct model in all 5 seasons at each distance. The average is not clearly better than the path. The weights, and the two additions to the path, were chosen on these same seasons, so expect somewhat worse in future. Early-season tournament pairings are taken as known, which also flatters it a little. Few of these contracts trade.

Against Kalshi's old prices, taken the day after the poll each forecast starts from (`--replay`, polls of November 16 to December 21, 2026): on 63 contracts in six polls our miss was 0.074 and Kalshi's 0.081, no clear difference. 19 paper bets were expected to make $1.90 and made $3.32 (before the early-season change of 2026-12-27: 17 bets, $1.92 and $1.38), so a few contracts decide the result. Nearly all of these were exact-rank contracts: no top 5 or top 10 contract had a usable price. **It has not been shown to beat Kalshi's prices.**

Top 5 and top 10 contracts, checked separately on 2026-12-25. For the settled polls of November 9 to December 21, no hour two or more polls ahead had a bid-ask gap of 20 cents or less, and none of these contracts traded, so later-poll chances cannot be scored against those prices. What could be measured:

- **One poll ahead** (December 21 poll, first hour with prices, December 16): on 18 contested contracts our miss was 0.070 and Kalshi's 0.084; top 5 alone was worse than Kalshi (0.091 against 0.069), top 10 better (0.053 against 0.096). One poll, so no conclusion.
- **Two to four ahead, not settled yet**: from December 16 to 24, prices moved 39% of the way toward our chances (95% range 0% to 94%, resampling teams). From December 21 to 24 they did not (-5%, range -17% to 8%).
- **Without Kalshi**, five held-out seasons: closer than going by current rank in all five, at 2, 3 and 4 polls out, for both top 5 and top 10.

These contracts have had prices since December 16. The first that `--replay` can score settle with the January 4 poll.

**Evals.** Each price is stored with our chance at that moment and not changed later. When a contract pays out it is scored two ways: average squared miss (Brier score) against Kalshi's midpoint, and a paper bet of one contract the first time its value qualified. Standard errors treat one poll, or one conference race, as a single event. Live prices and the replay are reported separately. The replay is rebuilt when the model changes (`REPLAY_VERSION` in `futures.py`); live rows never are.

| Backtest: log loss of the champion's chance, 25 conference seasons | December | January | February | March | Guessing evenly |
|---|---|---|---|---|---|
| Regular season | 1.28 | 0.94 | 0.47 | 0.14 | 2.63 |
| Tournament | 1.73 | 1.68 | 1.59 | 1.55 | 2.63 |

**Replay, as of 2026-12-27** (five AP polls from November and December 2026 and the five March 2026 tournaments; other poll contracts had no usable price): on 126 contracts our miss was 0.033 and Kalshi's 0.044, a gap within the noise of ten events. 12 paper bets were expected to make $1.59 and made $1.56. The poll model was changed after looking at this season's prices, so this is not an independent test. **The model has not been shown to beat Kalshi's prices**; the live record will tell.

### Player of the year

`poy.py` prices the men's Wooden, Naismith and AP player of the year markets. **It is unproven.** `ncaab futures` runs it, and the Futures page lists it apart from the team markets.

- **Chance:** a softmax over the 60 players with the best average Game Score, plus the AP preseason All-America team. It uses Game Score, team strength (from this season's margins) and the preseason team, with weights that change through the season.
- **Training:** `poy_history.csv`, 14 seasons (2013–26) on six dates each, with the winners and the AP All-America teams. Box scores are from CollegeBasketballData; awards were read from Wikipedia. A date holds only the players who were in the pool that day. Until 2026-12-28 it also held 418 rows of players who made an All-America team later, which leaked the future into both the weights and the backtest.
- **Range:** the chance without the preseason vote and with it; ours is the average. The vote helped in 7 of 14 held-out seasons, which is within noise.
- **Held back:** Yes on a player who missed his team's last game, and prices with under $10 for sale.
- **Each fall:** add the new AP preseason team to `PRESEASON` in `poy.py`. Without it the season is priced without that vote.

| Each season held out | Dec 1 | Dec 24 | Jan 15 | Feb 5 | Feb 25 | Mar 14 |
|---|---|---|---|---|---|---|
| Log loss of the winner's chance (even guess over 60 players: 4.09) | 2.50 | 1.59 | 1.09 | 0.79 | 0.89 | 0.89 |
| Winner's median rank | 2 | 2 | 1 | 1 | 1 | 1 |
| Our favorite: said | 34% | 49% | 54% | 60% | 54% | 60% |
| Our favorite: won | 38% | 43% | 64% | 64% | 57% | 57% |

Do not compare this table with figures from before 2026-12-28. The average fell from 1.361 to 1.270 when the leaked players were removed, but 0.056 of that is the cleaner pool being easier to score. The weights themselves gained 0.035 (se 0.040, better in 9 of 14 seasons), which is within noise. The table is still slightly flattering: `TIER_WEIGHT` and `L2` were compared on these same seasons, and December 1 skips 2021, when the winner's team had played too few games to be in the pool.

**Against Kalshi** there is one past market with prices, Naismith 2026, and Kalshi was closer until February. On December 25, 2025 the winner, Cameron Boozer, was at 46–60 cents there and 20% here; on January 16, 63–69 cents and 33%; on February 6, 81–86 cents and 85%.

**Tried and not added (2026-12-28).** Each was added alone to the corrected history, with seasons held out. Gain is in log loss (the error is 1.27); "se" is its standard error over 14 seasons.

| Idea | Gain | se |
|---|---|---|
| Lead over his best teammate | +0.024 | 0.039 |
| Better than usual against strong teams | +0.005 | 0.011 |
| Last eight games | +0.004 | 0.016 |
| Last season's All-America team | −0.006 | 0.042 |
| Win percentage | −0.006 | 0.016 |
| Strength of opponents | −0.019 | 0.065 |
| Points per game | −0.038 | 0.057 |
| Share of his team's plays | −0.050 | 0.053 |

None is clear of noise. Picking the best idea without seeing the test season lost 0.022. Points, share of plays and opponents did predict the All-America first team better, but not the winner. A pool of 150 players was no better than 60. Sharpening the chances gained 0.018 (se 0.043) when its strength was picked without the test season, and made the All-America first team worse.

### Women's futures

`women_futures.py` prices the national title and the SEC, Big Ten, ACC, Big 12 and Big East tournaments. Only the title has real volume: about 358,000 contracts on 2026-12-28, against about 300 to 1,500 for each conference. AP poll, seed, round and win-total markets are not priced.

- **Title:** 20,000 simulated tournaments. Each shifts every team at random (2.6 points from December 23, shrinking to 0 by April), picks and seeds 64 teams, and gives the top-4 seeds home games for two rounds. Nothing is priced from Selection Sunday on, because the real bracket is not used.
- **Conferences:** the same simulation as the men's, with 15 teams in the ACC and Big Ten fields.
- **Range:** the lowest and highest chance when the ratings start from who is playing this season (ours), from last season's team, or from nothing.
- **Missing players:** a regular averages 20 minutes. A Yes value is held back when one missed the team's latest game, until she has missed more games than she played. A No value is held back when one has played 5 games or fewer since missing 3 or more. A No also names rivals missing a regular. This reads box scores, not injury reports.
- **For sale:** what everything offered at the better side's price costs. Under $10 the value is held back.

Backtest on 2018, 2019 and 2021–2026 from December 23, using only data from before that day:

| Market | Races | Log loss | Guessing evenly | Favorite: said | Favorite: won |
|---|---|---|---|---|---|
| Conference tournaments | 40 | 1.00 | 2.59 | 58% | 58% |
| National title | 8 | 1.96 | 4.58 | 42% | 38% |

This tests the chances, not the prices: there is no replay of past women's prices, so no value has been shown to make money. Over all dates, a title favorite above 50% came up in three seasons and won in one, which is too few to judge.

## Report card and weekly tuning

**Every update** (`ncaab report`, in the daily job) checks the data and the model, stores the result (`model_reports`), and shows it on the Model page:

- data checks: duplicate rows, games with one side missing, scores that disagree, teams with few games;
- accuracy so far: every game day predicted from data through the day before it, overall and the last 14 days, with calibration. This scores the projection the site shows: line ratings blended in, lopsided margins widened. (`backtest --to-date` still scores the stats model alone.) It does not include the missing-player adjustment on the matchup page;
- the closing line (men only): margin, total and favorite accuracy of the shown projection and the line on the same games. The gap is our margin RMSE minus the line's, with a standard error. It also gives the record against the closing spread, taking the side the projection prefers in every game. Reports before this comparison was added scored the stats model alone; the trend table marks those days with `*`;
- outside rankings: rank correlation and top-25 overlap with the NCAA NET (scraped from ncaa.com) and the AP poll, and whether each team's D1 game count matches NET's record;
- the last AP projection, scored.

**Every week** (`.github/workflows/tune.yml`, Tuesday morning) `ncaab tune` searches the rating settings for each league on the last 5 complete seasons and keeps a change only when all of these hold:

1. holdout margin RMSE improves by at least 0.02 points;
2. holdout log loss does not rise;
3. the change wins in at least 4 of the 5 seasons;
4. NCAA tournament log loss (never used to choose) rises by no more than 0.003.

The win-probability spread is re-checked the same way. A passing change is pushed to a branch `tune/<date>` with an entry in `docs/tuning_ledger.md`, and an issue opens with the evidence and a link to create the pull request. A person merges it. The job can only change `src/ncaab/settings.json`; it never edits the backtest, the data, or the tests. Every run, change or not, writes its results and a fresh AP-projection backtest to the job summary. (GitHub Actions in this repository may not open pull requests itself; turning on "Allow GitHub Actions to create and approve pull requests" in the repository settings would let the job open the pull request directly.)

The poll model needs no tuning job: it is refit from all stored polls on every update.

## Game recaps

`src/ncaab/recap.py` turns each ESPN game summary into a recap page (`#/recap/<ESPN game id>`). Open one from the Past games tab, a team page, or the Matchup page of two teams that have played. The text is computed from the numbers; no language model writes it.

**Where the margin came from.** The final margin splits exactly into points from five sources, plus a small remainder:

| Source | Points for one team (c = both teams' field-goal points per shot in this game) |
|---|---|
| Shot quality | expected points of its shots − c × FGA |
| Shot making | field-goal points − expected points |
| Turnovers | −c × turnovers |
| Offensive rebounds | +c × offensive rebounds |
| Free throws | FTM − 0.475 × c × FTA |
| Extra possessions | +c × possessions (each team's own estimate) |

A shot's expected points are this season's D1 average for its zone. It knows the location only: not the defender, the shooter, or the clock. When fewer than 90% of a team's shots have a location, shot quality and shot making are shown as one number.

**Written recap.** `src/ncaab/writeup.py` writes it, in this order: the swings of the lead and who scored in them; efficiency against expectation, scoring chances and where the points came from; each team's top-60 and bottom-60 national traits and whether they showed; pace; each team's players, with halves, absences and foul trouble; and what the margin would be with both teams shooting as expected. A sentence appears only when its condition holds. An absence means a regular (20 or more minutes a game) who played in one of the last three games did not play; the data does not say why.

**Shooting swings.** About 11% of a one-game gap in shooting from a team's earlier average was still there in its next game (2,487 team-games, 2026-27). Turnovers (12%), offensive rebounds (11%) and free throw rate (15%) carried over about as little.

**Checked against published writers.** The rules were designed on 12 games. They were then scored on 8 other games. Two judges read each version without knowing there was another, and marked which of the 114 points made by writers (SI, AP, Field Level Media, Fox, AJC and others) it also makes. Points our data cannot show, such as schemes and quotes, are left out.

| Page | Writers' points covered | Covered or partly | Main points covered |
|---|---|---|---|
| Without the write-up | 35% / 31% | 67% / 67% | 44% / 44% |
| With the write-up | 61% / 60% | 81% / 83% | 70% / 67% |

The judges also listed misleading lines. Those were fixed afterwards, so the text on the site differs a little from the text that was scored.

**Takeaways.** Each rate is compared with what this offense should do against this defense on opponent-adjusted season numbers. A rate is listed when the gap is at least one usual game-to-game spread. The season numbers are today's and include the game itself, so a recap can change slightly as the season goes on.

**Game order.** ESPN numbers a corrected play when it was entered, not when it happened, and the score printed on a play can lag. Recaps order plays by the game clock and add up each play's points. When the total misses the final score, the page says so.

The compact data behind each recap is in `pbp_recaps` (about 10 KB a game). Raise `VERSION` in `recap.py` when `extract()` changes; the daily run then fetches the season again.

## Shot profile and pace (ESPN play-by-play)

`src/ncaab/pbp.py` reads ESPN's public play-by-play (no key, no CBBD calls) and keeps per-team counts for each game. Team pages show a **shot profile and pace** table; the matchup page shows a **style matchup** (each offense's habits against what the other defense allows, with 70+ point percentile gaps marked "clash").

| Shown | Reliability* | Left out (mostly noise) | Reliability* |
|---|---|---|---|
| Mid-range share of shots | 0.89 | Rim FG%, made or allowed | 0.42–0.45 |
| Seconds to first shot or turnover (pace) | 0.80 offense, 0.63 defense | Transition FG% | 0.22 |
| Three-point share | 0.78 | Mid-range FG% | 0.20 |
| Rim share | 0.65 offense, 0.54 defense | Putbacks per offensive rebound | 0.28 |
| Corner share of threes | 0.64 offense, 0.67 defense | | |
| Transition share (shot within 10 s of a steal or defensive rebound) | 0.61 offense, 0.60 defense | | |

\* Split-half reliability on 2,113 games of 2026–27, 367 teams (1 = pure team trait, 0 = noise). Details in [docs/pbp_study.md](docs/pbp_study.md). Not adjusted for opponents. Zone vs man defense is not in any free data.

`ncaab daily` fetches ESPN games since the last stored day, 4 requests at a time, for at most 15 minutes a run; a first run catches up over a few runs.

## Players to watch and regression

Team pages show three **players to watch** (best average Game Score, with their top skill) and a **regression watch**. The matchup page picks players for each side: the go-to player, then players whose strength meets something the opponent gives up (for example a shooter against a team that allows many threes), filled to three by Game Score, plus one regression candidate. Skills are ranked per 40 minutes against D1 rotation players.

Walk-forward tests on 2024–25 to 2026–27 box scores:

| Finding | Result | Used for |
|---|---|---|
| Player stats move with what the opponent allows | Share of the tilt that shows up: defensive rebounds 0.83, two-point attempts 0.68, assists 0.67, three-point attempts 0.62, free throws 0.57, offensive rebounds 0.40, steals 0.40, blocks 0.27 (each ± 0.04–0.11) | Expected numbers on the matchup page |
| Cold starters from three (7+ points below last season, 60+ attempts) | 25.7% in Nov → 37.1% in Dec; last season 38.1% (121 players). Kept 12% of the drop on average | "Cold start" |
| Hot starters from three (7+ points above last season, 38%+ now) | 45.3% in Nov → 35.5% in Dec; last season 32.7% (123 players). Kept 16% of the gain on average | "Hot start" |
| Best guess from here: both seasons pooled with 300 league-average attempts | December error 0.117, vs 0.123 for last season alone and 0.141 for this season alone. Pure binomial noise is 0.110, so single-player outcomes stay uncertain | "Best guess" on each flag |
| Hot starters whose FT% also rose 5+ points | 37.8% in Dec vs 33.8% for other hot starters (48 vs 63 players, about 1.7 standard errors): suggestive, not proven | Noted on the flag; not in the best guess |
| Opponents' 3P% against a team, Nov–Dec → Jan–Mar | Correlation 0.08–0.09 (a team's own 3P%: 0.25–0.29; share of opponent shots that are threes: 0.49–0.60) | Team defense "opponents cold / hot from three", shown at 2+ points a game |
| Points: shot type vs the opponent's defense | No gain over pace and defense alone | Not used |

Not in the data: zone vs man defense, charges, deflections. "Allows many threes" is a share of attempts, not a scheme.

## Preseason priors

Each team starts the season from ratings of the end of last season, relative to the D1 average, times 0.9 (women: 1.0). For the men (the women's version is below), 25% of that is the team's own rating and 75% follows its players (`ratings.roster_start`): each player who has appeared this season brings the rating of the team he played most minutes for last season, weighted by his minutes so far. A player with no minutes last season counts at his new team's own rating, so a team that kept its players starts from its own. This season's games then pull the team away from that starting point. The pull toward the start is fixed, worth about 4 games of possessions, so its share of the rating fades as games pile up. Teams with no D1 games last season start at average. Tempo works the same way.

This is the same idea KenPom uses early in the season. Without it, a team's December rating rests on about 10 games, which is noisy.

**A start for every team at 80% of its own last season** (the men's setting until 2026-12-26) was tuned on 2023–2026, since 2022 has no earlier season stored. Change in squared margin error against the no-prior model:

| Games predicted | Games | RMSE without → with prior | Change |
|---|---|---|---|
| Early season (cutoffs Nov 25 – Jan 10) | 8,908 | 11.93 → 11.66 | 10 standard errors better |
| Mid/late season (cutoffs Jan 15 – Mar 1) | 10,268 | 11.17 → 11.11 | about 6 standard errors better |
| NCAA tournament (not used for tuning) | 268 | 11.73 → 11.71 | no measurable change |

- The best settings form a flat optimum: ridge 300–400 with 70–90% of last season all score within 0.15 of the best.
- The tournament shows no change, as expected: by March the prior carries little weight.
- Agreement with KenPom's top 30 in mid-December 2026 rose from a rank correlation of 0.67 to 0.88.
- Scaling the starting point by returning minutes (the share of last season's minutes played by players who have appeared this season) did not help: on the women's 2021–22 to 2025–26 holdout the best version lowered margin RMSE by 0.006 overall and 0.010 before mid-January. It is not used.

**Following the players (men, 2026-12-26).** The settings were chosen among 20 on 2023 and 2024, then run once on 2025 and 2026. Error is margin RMSE on the same early and late cutoffs as above:

| Games predicted | Games | Own last season only | Following the players |
|---|---|---|---|
| 2023 and 2024 (used to choose) | 9,688 | 11.317 | 11.307 |
| 2025 | 4,763 | 11.364 | 11.335 |
| 2026 | 4,725 | 11.471 | 11.450 |
| 2025 and 2026, NCAA tournament | 134 | 10.899 | 10.895 |
| 2027 to December 24 | 1,108 | 12.050 | 12.074 (within noise) |

- The gain on 2025 and 2026 is about four standard errors in squared error, but small: 0.026 points against the 0.02 bar.
- Also tried on 2023 and 2024: shrinking the start toward average when few players return gained 0.003; letting this season's games take over faster for new rosters was worse.
- Downstream, on held-out men's seasons 2022–26: log loss per AP poll, summed over the cutoffs, fell from 26.87 to 26.73 before the week's games and from 12.25 to 12.17 after (about one standard error each). Polls 2 to 4 weeks out did not change (each within 0.1). Conference title chances moved by 0.02 or less in log loss: regular season slightly worse, tournament slightly better.
- A player's old team stands in for his own quality, so a bench player from a strong team counts like a starter there. The women's version below credits production.

**Following the players (women, 2026-12-27).** The women start entirely from their players (`ratings.player_start`), with two additions. A player with under 100 minutes last season is judged on the latest of the past 3 seasons he played (JuJu Watkins missed 2025–26 and counts from 2024–25). And each player brings, on top of his old team's rating, 5 × his game score per 40 minutes above that team's average, shrunk for few minutes. ESPN's player box scores, from the same source as the games, are in `player_lines`. The settings were chosen on 2018, 2019, 2021 and 2022, then checked on 2023–2026. Error is margin RMSE on the early and late cutoffs above:

| Games predicted | Last season's team | Following the players |
|---|---|---|
| 2018, 2019, 2021, 2022 (used to choose) | 12.139 | 12.081 |
| 2023–2026 | 12.041 | 11.973 |
| 2023–2026, log loss | 0.4806 | 0.4774 |
| 2023–2026, NCAA tournament | 11.872 | 11.852 |

- Better in all 8 seasons. In the tournament, log loss is level (0.3795 → 0.3803).
- Checks against overcorrecting, predicting the rest of each season from December 23: every credit from 2 to 8 beat the old start in all 8 seasons, moving teams 1.5 or 2 times as far did worse than moving them once, and shuffling the moves between teams did worse than the old start in 29 of 32 tries.
- The old start overrated the fifth of teams that lost the most by 1.45 points a game and underrated the fifth that gained the most by 0.99. Those are now 0.33 and 0.07.
- Games between two top-50 teams: no clear gain (mean error 10.16 → 10.15 on 2023–2026).
- Freshmen count at their new team's own last-season rating, and a player who is hurt now still counts for the minutes he has played.
- When a season's box scores are missing, every team starts from its own last season.

## Layout

| Path | Purpose |
|---|---|
| `src/ncaab/schema.sql` | Tables `teams`, `team_games`, `raw_game_teams`, `api_calls`, `ratings`, `rating_fits`, `api_ratings`, `schedule`, `player_games`, `lines`, `odds`, `odds_fetches`, `pbp_games`, `pbp_team_games`, `pbp_recaps`; views `d1_team_games`, `team_season_profile` |
| `src/ncaab/ratings.py` | Ridge-regression adjusted efficiency and tempo |
| `src/ncaab/matchup.py` | Game projection, win probability, style flags |
| `src/ncaab/backtest.py` | Tournament backtest, regular-season holdout, tuning |
| `src/ncaab/lines.py`, `market.py` | Past betting lines; the model tested against them |
| `src/ncaab/odds.py` | Current Pinnacle lines for the dashboard |
| `src/ncaab/pbp.py` | ESPN play-by-play: shot locations, pace, transition per team |
| `src/ncaab/recap.py` | Recaps of finished games: margin split, game flow, takeaways |
| `src/ncaab/writeup.py` | The paragraphs of a recap |
| `src/ncaab/women.py` | Women's games and schedule from the sportsdataverse files |
| `src/ncaab/settings.json`, `settings.py` | Tunable rating settings per league (ridge, recency, prior, win-probability spread) |
| `src/ncaab/polls.py` | AP polls from ESPN, every week of a season |
| `src/ncaab/pollproj.py` | AP poll projection: voter model, simulation, backtest |
| `src/ncaab/kalshi.py` | Kalshi futures prices, price history and results |
| `src/ncaab/women_futures.py` | Women's futures: title simulation, missing regulars, values held back, backtest |
| `src/ncaab/poy.py` | Men's player of the year: chances, Kalshi prices, backtest (training data in `poy_history.csv`) |
| `src/ncaab/futures.py` | Futures: conference simulation, chances, value, backtest, replay, evals |
| `src/ncaab/report.py` | Report card: data checks, accuracy so far, NET and AP comparison |
| `src/ncaab/tune.py` | Weekly settings search with the acceptance bars |
| `src/ncaab/lineratings.py` | Ratings fitted to closing spreads and totals; the 50/50 projection blends |
| `src/ncaab/blowout.py` | Widens lopsided projected margins |
| `src/ncaab/bracket.py` | Bracket files, past-bracket rebuild, Monte Carlo simulation |
| `src/ncaab/profile.py` | Opponent-adjusted stats, team profiles, head-to-head data |
| `src/ncaab/schedule.py` | Upcoming games: refresh, next meeting, venue |
| `src/ncaab/players.py` | Player box scores, availability flags, player cards and what each team allows |
| `src/ncaab/espn.py` | ESPN's unofficial injury feed (fails soft) |
| `src/ncaab/notes.py` | Reads and checks `injuries.csv` |
| `src/ncaab/absence.py` | Measures how much missing players move the margin (`ncaab absence`) |
| `src/ncaab/site.py`, `site_static/` | Static dashboard builder and its front end |
| `.github/workflows/daily.yml` | Twice-daily update and GitHub Pages deploy |
| `.github/workflows/tune.yml` | Weekly tuning: proposes settings changes as a branch and an issue |
| `docs/tuning_ledger.md` | Accepted tuning changes, with the evidence |
| `.claude/skills/scout/` | Claude Code skill: scouting reports from `profile` / `matchup --json` |
| `brackets/` | Bracket CSV files (`2026.csv` is a real example) |
| `src/ncaab/flatten.py` | API payload to flat row; possession formula |
| `src/ncaab/ingest.py` | Date-window fetching, upserts, call logging |
| `src/ncaab/client.py` | Wrapper over the `cbbd` client with retries |
| `src/ncaab/db.py` | DuckDB connection and schema setup |
| `src/ncaab/cli.py` | `init`, `backfill`, `update`, `status`, `ratings`, `compare`, `matchup`, `profile`, `schedule`, `players`, `availability`, `absence`, `daily`, `site`, `backtest`, `bracket`, `lines`, `market`, `polls`, `futures`, `report`, `tune` |
| `scripts/smoke_site.py` | Headless-browser check of a built site |
| `docs/pbp_study.md` | Which play-by-play stats are team traits and which are noise |
| `injuries.csv` | Manual injury notes shown on the dashboard |
| `data/ncaab.duckdb`, `data/ncaaw.duckdb` | The men's and women's databases (not committed) |

## Data notes

- **Season labels:** season `2027` means 2026-27.
**Following the players (men, 2026-12-26).** The settings were chosen among 20 on 2023 and 2024, then run once on 2025 and 2026. Error is margin RMSE on the same early and late cutoffs as above:

| Games predicted | Games | Own last season only | Following the players |
|---|---|---|---|
| 2023 and 2024 (used to choose) | 9,688 | 11.317 | 11.307 |
| 2025 | 4,763 | 11.364 | 11.335 |
| 2026 | 4,725 | 11.471 | 11.450 |
| 2025 and 2026, NCAA tournament | 134 | 10.899 | 10.895 |
| 2027 to December 24 | 1,108 | 12.050 | 12.074 (within noise) |

- The gain on 2025 and 2026 is about four standard errors in squared error, but small: 0.026 points against the 0.02 bar.
- Also tried on 2023 and 2024: shrinking the start toward average when few players return gained 0.003; letting this season's games take over faster for new rosters was worse.
- Downstream, on held-out men's seasons 2022–26: log loss per AP poll, summed over the cutoffs, fell from 26.87 to 26.73 before the week's games and from 12.25 to 12.17 after (about one standard error each). Polls 2 to 4 weeks out did not change (each within 0.1). Conference title chances moved by 0.02 or less in log loss: regular season slightly worse, tournament slightly better.
- A player's old team stands in for his own quality, so a bench player from a strong team counts like a starter there. The women's version below credits production.

**Following the players (women, 2026-12-27).** The women start entirely from their players (`ratings.player_start`), with two additions. A player with under 100 minutes last season is judged on the latest of the past 3 seasons he played (JuJu Watkins missed 2025–26 and counts from 2024–25). And each player brings, on top of his old team's rating, 5 × his game score per 40 minutes above that team's average, shrunk for few minutes. ESPN's player box scores, from the same source as the games, are in `player_lines`. The settings were chosen on 2018, 2019, 2021 and 2022, then checked on 2023–2026. Error is margin RMSE on the early and late cutoffs above:

| Games predicted | Last season's team | Following the players |
|---|---|---|
| 2018, 2019, 2021, 2022 (used to choose) | 12.139 | 12.081 |
| 2023–2026 | 12.041 | 11.973 |
| 2023–2026, log loss | 0.4806 | 0.4774 |
| 2023–2026, NCAA tournament | 11.872 | 11.852 |

- Better in all 8 seasons. In the tournament, log loss is level (0.3795 → 0.3803).
- Checks against overcorrecting, predicting the rest of each season from December 23: every credit from 2 to 8 beat the old start in all 8 seasons, moving teams 1.5 or 2 times as far did worse than moving them once, and shuffling the moves between teams did worse than the old start in 29 of 32 tries.
- The old start overrated the fifth of teams that lost the most by 1.45 points a game and underrated the fifth that gained the most by 0.99. Those are now 0.33 and 0.07.
- Games between two top-50 teams: no clear gain (mean error 10.16 → 10.15 on 2023–2026).
- Freshmen count at their new team's own last-season rating, and a player who is hurt now still counts for the minutes he has played.
- When a season's box scores are missing, every team starts from its own last season.

- **Database path:** commands use `data/ncaab.duckdb`. Set `NCAAB_DB=data/ncaaw.duckdb` to run `ratings`, `matchup`, `profile` or `backtest` on the women's data.
- **Rows per game:** `team_games` has two rows per game, one from each team's side. Each row also carries the opponent's box score as `opp_*` columns.
- **Possessions:** `poss` = `FGA − OREB + TOV + 0.475 × FTA`, averaged over both teams. `api_poss` keeps the API's own estimate for comparison.
- **Raw data:** `raw_game_teams` keeps the untouched JSON. New metrics can be derived later without spending API calls.
- **Call budget:** the free tier is listed at 1,000 calls/month. Every call is logged, and the CLI refuses a run that would go over the limit. Change the limit with `NCAAB_MONTHLY_LIMIT`.
- **D1 filter:** games against non-D1 schools (no conference in the API) are excluded from ratings. This matches the official team list exactly for 2022–2027.
- **Home court:** fitted from the data, but pulled toward the average of past seasons (~5 pts/100 in margin). Early-season data alone overstates it.
- **Rows-per-response guard:** if one window returns 3,000 or more rows, the window is split and fetched again. This guards against an undocumented cap on rows per response.

## Tests

`uv run pytest`. The tests use payloads validated against the real `cbbd` models and a fake API, so they need no key.

`tests/test_model_js.py` runs the browser's `model.js` under Node and checks it against the Python model (projection, head-to-head rates, verdicts), so the matchup page and the CLI cannot drift apart.

Browser smoke test of a built site: `uv run --with playwright python scripts/smoke_site.py site` (set `SMOKE_CHROMIUM=/path/to/chrome` to use an installed Chromium).

## Next steps

1. Better priors: rate the players themselves, not just the teams they came from.
2. Use player data in the scout skill: name who drives each strength. The dashboard already does this; `profile --json` and `matchup --json` do not.
3. Rerun `ncaab absence` later in the season. Projections adjust for missing players only if it finds a reliable effect.
4. Fill the gaps on the women's site: player pages, availability, shot profile and pace, and the bracket.
