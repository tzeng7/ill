"""Tunable model settings, one set per league, in settings.json.

The values are data, not code, so the weekly tuning job (`ncaab tune`) can
propose a change as a one-file pull request. Each value is chosen by backtest:

- ridge: pull of each team toward its preseason starting point (ratings.EFF_LAMBDA)
- half_life_days: recency weighting of games; 0 = every game counts the same
- prior_regress: share of last season's rating each team starts from
- roster_share: share of that starting point taken from the teams this year's players were on
  last season, instead of the team's own (0 = off)
- roster_credit: above 0, that share also credits each player for his own production, and looks back
  up to roster_years seasons for one he played (ratings.player_start; needs player_lines: women only)
- poll_early: whether the AP poll model lets results count more early in the season and levels off a
  week's big wins (pollproj.EARLY)
- margin_sd: win probability = Phi(predicted margin / margin_sd)

`ratings` reads the men's values at import. `activate("women")` switches the
running process to the women's values; each command works on one league.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from importlib.resources import files
from pathlib import Path

LEAGUES = ("men", "women")
PATH = Path(str(files("ncaab").joinpath("settings.json")))


@dataclass(frozen=True)
class Settings:
    ridge: float
    half_life_days: float
    prior_regress: float
    margin_sd: float
    roster_share: float = 0.0
    poll_early: bool = False
    roster_credit: float = 0.0
    roster_years: int = 1


def load(league: str, path: Path = PATH) -> Settings:
    return Settings(**json.loads(path.read_text())[league])


def save(league: str, s: Settings, path: Path = PATH) -> None:
    data = json.loads(path.read_text())
    data[league] = asdict(s)
    path.write_text(json.dumps(data, indent=2) + "\n")


def activate(league: str) -> Settings:
    """Use `league`'s settings as the defaults for every fit in this process."""
    from . import matchup, pollproj, ratings
    s = load(league)
    ratings.EFF_LAMBDA = s.ridge
    ratings.HALF_LIFE_DAYS = s.half_life_days
    ratings.PRIOR_REGRESS = s.prior_regress
    ratings.ROSTER_SHARE = s.roster_share
    ratings.ROSTER_CREDIT = s.roster_credit
    ratings.ROSTER_YEARS = s.roster_years
    matchup.MARGIN_SD = s.margin_sd
    pollproj.EARLY = s.poll_early
    return s
