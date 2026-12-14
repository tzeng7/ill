---
name: scout
description: Write a college basketball scouting report from this project's data — one team's strengths, weaknesses, and style, or how two teams match up (where each side's strengths meet the other's weaknesses, the key battles, and what decides the game). Use when the user asks to scout a team, break down a matchup, compare two teams' strengths and weaknesses, or preview an NCAA tournament game. Arguments: one team, or two teams, optionally "at <team>" for a home game.
---

# Scout

Turn the `ncaab` data into a scouting report a fan can act on: what each team is good and bad at, and how those collide.

## 1. Get the data

Run from the project root (`/Users/ktzeng/Projects/ncaab`):

| Request | Command |
|---|---|
| Two teams, neutral site (March default) | `uv run ncaab matchup "Team A" "Team B" --json` |
| Team A at home | add `--home a`; Team B at home: `--home b` |
| One team | `uv run ncaab profile "Team" --json` |
| Past season or date | add `--season 2026` and/or `--as-of 2026-03-15` |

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

1. **Bottom line** (2–3 sentences): projected score, favorite and win probability, and the one or two battles most likely to decide it.
2. **Team identities**, one short section per team: how it wins (top strengths, offense and defense), where it is exposed (weaknesses), pace and shot profile, schedule strength and record vs the top 50.
3. **Key battles**: a table of the 3–5 `head_to_head` rows that matter most. Pick rows where a strength meets a weakness (big percentile gaps), strength vs strength on a high-leverage factor (eFG% matters most, then turnovers, then rebounding, then free throws), and style collisions (a heavy 3-point team vs a defense that allows or denies threes; fast vs slow pace). For each: offense pctile, defense pctile, expected rate vs D1 average, and who has the edge.
4. **How each team wins**: 2–3 concrete conditions per team, drawn from the battles ("Houston wins if it keeps Illinois off the offensive glass: Illinois is 100th pct in OR%, Houston's defense 85th").
5. **Variance and caveats**: three-point-heavy games and big pace gaps widen the range of outcomes; early-season numbers (under ~15 games) are noisy; the model has no player-level data (injuries, transfers, lineup changes).

**Single-team report:** bottom line (rank, rating, record, schedule), strengths, weaknesses, style, then "how to beat them" built from the weaknesses and style.

## 4. Rules

- Use only numbers from the command output. Do not add player names, injuries, coaching, or news unless the user supplies them or asks you to look them up; label anything from outside the data as such.
- Keep the direction straight: a high defensive percentile is good for the defense. Say "Houston's defense is 94th percentile at forcing turnovers", not "Houston has a 94th percentile turnover rate".
- Format rates as percentages with one decimal ("55.1% eFG"). Round percentiles to whole numbers with ordinals ("96th").
- Do not overstate the projection: a 77% favorite loses about 1 game in 4.
- Lead with the answer. Keep sentences short.
