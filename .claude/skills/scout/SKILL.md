---
name: scout
description: Write a college basketball scouting report from this project's data — one team's strengths, weaknesses, and style, or how two teams match up (where each side's strengths meet the other's weaknesses, the key battles, and what decides the game). For two teams it looks up their next scheduled game and uses that venue. Use when the user asks to scout a team, break down a matchup, compare two teams' strengths and weaknesses, or preview an NCAA tournament game. Arguments: one team, or two teams, optionally "at <team>", "neutral", or "in March" to set the site.
---

# Scout

Turn the `ncaab` data into a scouting report a fan can act on: what each team is good and bad at, and how those collide.

## 1. Get the data

Run from the project root (the folder with `pyproject.toml`):

| Request | Command |
|---|---|
| Two teams (default) | `uv run ncaab matchup "Team A" "Team B" --next --json` |
| User names the site ("at Duke") | `--home a` or `--home b` instead of `--next` (a = first team) |
| User says neutral, "in March", or "tournament" | no `--next`, no `--home` (neutral site) |
| One team | `uv run ncaab profile "Team" --json`, plus `uv run ncaab schedule "Team" -n 3` |
| Past season or date | add `--season 2026` and/or `--as-of 2026-03-15`; skip `--next` |

**Venue (`--next`).** The command finds the two teams' next scheduled game and projects it at that venue: home court or neutral site. The JSON field `scheduled_game` has the date, tip time (ET), venue, city, and `neutral_site`. Then:

- `scheduled_game` is set: open the report with the game ("Sun Dec 20, 7:30 PM ET, Enterprise Center, St. Louis — neutral site").
- `scheduled_game` is null: the teams have no upcoming game in the schedule. Say so in one line, and note the projection assumes a neutral site.
- The schedule refreshes itself when it is over 3 days old (about 5 API calls). Progress lines go to stderr; stdout is pure JSON.

- Team names are forgiving (`st johns`, `uconn`). If the command fails with "Did you mean", pick the obvious match or ask.
- If it says no ratings are stored, run `uv run ncaab ratings` first (no API calls). Do not run `update` or `backfill` unless the user asks: they spend API calls.
- Check `as_of` in the output. If it is more than 3 days old during the season, say so in the report.

## 2. Read the data correctly

- **Percentiles** (`pctile`) are across all D1 teams. 100 = best in D1 for that side: highest eFG% on offense, lowest eFG% allowed on defense, fewest turnovers on offense, most forced on defense. For **style** stats (`kind: "style"`: 3-point attempt rate, assisted share) 100 = the most, not the best.
- **`adjusted`** = against an average D1 opponent. Use it for every judgment. **`raw`** = the plain season number; quote it only as color ("they shoot 38.5% from three").
- **`strengths` / `weaknesses`** = stats at the 80th percentile and up / 20th and below.
- **`head_to_head`**: each stat with one team on offense against the other on defense. `expected` is the model's rate for this game; compare it with `d1_average` to say who wins that battle and by how much. `verdict` is a label: "strength vs strength" (both 75+), "offense edge" / "defense edge" (30+ point gap), "weakness vs weakness", "even".
- **`rating`**: `adj_o` / `adj_d` = points scored / allowed per 100 possessions vs an average team (lower `adj_d` is better); `adj_t` = pace.
- **`projection`**: score, margin, win probability. Win probability is calibrated on past games (within about 3 percentage points per band in NCAA tournament games).
- **`schedule_strength`** = mean opponent `adj_em`; above +5 is a tough schedule, below 0 a soft one. `vs_top50` = record against the current top 50.

## 3. Write the report

Use this structure. Every claim cites a number from the JSON.

**Matchup report:**

1. **Game and bottom line**: one line with the date, time, venue, and site (from `scheduled_game`, or "no game scheduled; neutral site assumed"). Then 2–3 sentences: projected score, favorite and win probability, and the one or two battles most likely to decide it. For a home game, say the projection includes home court.
2. **Team identities**, one short section per team: how it wins (top strengths, offense and defense), where it is exposed (weaknesses), pace and shot profile, schedule strength and record vs the top 50.
3. **Key battles**: a table of the 3–5 `head_to_head` rows that matter most. Pick rows where a strength meets a weakness (big percentile gaps), strength vs strength on a high-leverage factor (eFG% matters most, then turnovers, then rebounding, then free throws), and style collisions (a heavy 3-point team vs a defense that allows or denies threes; fast vs slow pace). For each: offense pctile, defense pctile, expected rate vs D1 average, and who has the edge.
4. **How each team wins**: 2–3 concrete conditions per team, drawn from the battles ("Houston wins if it keeps Illinois off the offensive glass: Illinois is 100th pct in OR%, Houston's defense 85th").
5. **Variance and caveats**: three-point-heavy games and big pace gaps widen the range of outcomes; early-season numbers (under ~15 games) are noisy; the model has no player-level data (injuries, transfers, lineup changes).

**Single-team report:** bottom line (rank, rating, record, schedule), strengths, weaknesses, style, then "how to beat them" built from the weaknesses and style. End with the next 3 games from `ncaab schedule`.

## 4. Rules

- Use only numbers from the command output. Do not add player names, injuries, coaching, or news unless the user supplies them or asks you to look them up; label anything from outside the data as such.
- Keep the direction straight: a high defensive percentile is good for the defense. Say "Houston's defense is 94th percentile at forcing turnovers", not "Houston has a 94th percentile turnover rate".
- Format rates as percentages with one decimal ("55.1% eFG"). Round percentiles to whole numbers with ordinals ("96th").
- Do not overstate the projection: a 77% favorite loses about 1 game in 4.
- Lead with the answer. Keep sentences short.
