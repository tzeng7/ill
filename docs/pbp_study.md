# Play-by-play study: which team numbers are real?

ESPN's public play-by-play for every 2026–27 game through Dec 13 (2,113 games, 0 CBBD API calls).
Scripts: `scripts/pbp_study/` (fetch, study, validate). Data was kept outside the repo.

## Is the data good?

| Check | Result |
|---|---|
| Games vs CBBD, Nov 30 – Dec 13 | 667 vs 666, same count every day but one (+1) |
| Games with plays | 2,104 of 2,113 |
| Shots with court coordinates | 97.9% |
| Coordinate distance vs distance in the play text | median error 0.25 ft |
| PBP 3PA share vs box-score 3PA rate (same teams) | r = 0.97 |
| PBP defense 3PA share vs box-score opponent 3PA rate | r = 0.96 |
| Seconds to first shot or turnover vs our tempo rating | r = −0.81 |
| ESPN teams mapped to our D1 ids by name | 363 of 365 |

League values look right: 20% of shots in transition (within 10 s of a steal or defensive rebound), transition FG% 50.5% vs 44.2% overall, 15.1 s from possession start to first shot or turnover.

## Which numbers are real? (split-half reliability)

Each team's games split into odd and even games; the number from one half compared with the other across 367 teams (8+ games), then stepped up to the full sample. 1.0 = a pure team trait, 0 = pure noise. Benchmarks from box scores: opponents' 3P% (known noise) and share of opponent shots that are threes (known stable).

| Number | Reliability | Link to rating* | Read it as |
|---|---|---|---|
| Mid-range share of shots | 0.89 | −0.26 (offense) | Style, very stable |
| Seconds to first shot/turnover (offense pace) | 0.80 | −0.32 | Style, very stable |
| 3PA share | 0.78 | 0.14 | Style, very stable |
| Corner share of 3PA, defense | 0.67 | 0.17 | Stable |
| Rim share of shots | 0.65 | 0.21 | Stable |
| Corner share of 3PA, offense | 0.64 | 0.03 | Stable, unrelated to quality |
| Opponent seconds per possession (defense) | 0.63 | −0.43 (defense) | Stable; good defenses make possessions longer |
| Transition share of shots | 0.61 | 0.28 | Stable |
| Transition share allowed | 0.60 | 0.45 (defense) | Stable; good defenses allow less transition |
| Mid-range share allowed | 0.56 | −0.38 (defense) | Stable; good defenses force mid-range shots |
| Rim share allowed | 0.54 | 0.30 (defense) | Stable |
| *Benchmark: share of opponent shots that are threes* | *0.64* | | *known stable* |
| Turnovers forced within 10 s of own made basket (press proxy) | 0.44 | 0.00 | Somewhat stable; no link to defense quality |
| Rim FG% allowed | 0.45 | 0.35 | Half noise |
| Rim FG% | 0.42 | 0.53 | Half noise |
| Putback rate per offensive rebound | 0.28 | 0.00 | Mostly noise |
| Transition FG% | 0.22 | 0.40 | Mostly noise |
| Mid-range FG% | 0.20 | 0.22 | Mostly noise |
| *Benchmark: own 3P%* | *0.22* | | *mostly noise* |
| *Benchmark: opponents' 3P%* | *0.15* | | *known noise* |

\* Correlation with our adjusted offense (offense rows) or adjusted defense (defense rows; positive = worse defense). Same games feed both, so shooting percentages are partly linked by construction.

## What this means

1. **Shot choices and pace are team traits.** Where a team shoots from, how fast it plays, and how much it runs are as stable as anything in the box score. These are safe to show.
2. **Shooting percentages by zone are mostly noise this early**, same as 3P%. Showing "rim FG%" as a skill would mislead.
3. **Defense:** the stable, quality-linked numbers are how long opponents take, how often they get out in transition, and whether they are pushed to mid-range. Those describe a defense better than percentages allowed.
4. **The press proxy is stable but unrelated to defensive quality.** It can describe style, not value.

## Limits

- One season, through mid-December. Odd/even games test consistency within a stretch of the season, not whether early numbers predict March.
- Not adjusted for opponents: a team that played many fast opponents looks faster.
- Zone vs man is still not measurable. No data source shows it except paid services.
- ESPN's feed is unofficial and slow (about 8 s per game, about 220 KB stored per game). A full season is about 5,500 games and 1.2 GB stored; daily updates would be 20–120 games.
