"""Turn API box-score payloads (camelCase dicts) into flat team_games rows."""

from __future__ import annotations

from typing import Any

# KenPom's free-throw weight. Dean Oliver's original formula uses 0.44.
FTA_POSS_WEIGHT = 0.475


def _get(d: dict | None, *path: str) -> Any:
    for key in path:
        if not isinstance(d, dict):
            return None
        d = d.get(key)
    return d


def _num(x: Any) -> float | None:
    return None if x is None else float(x)


def box(stats: dict) -> dict[str, float | None]:
    """Extract the box-score counts used for ratings from one side of a game."""
    return {
        "pts": _num(_get(stats, "points", "total")),
        "fgm": _num(_get(stats, "fieldGoals", "made")),
        "fga": _num(_get(stats, "fieldGoals", "attempted")),
        "fg3m": _num(_get(stats, "threePointFieldGoals", "made")),
        "fg3a": _num(_get(stats, "threePointFieldGoals", "attempted")),
        "ftm": _num(_get(stats, "freeThrows", "made")),
        "fta": _num(_get(stats, "freeThrows", "attempted")),
        "oreb": _num(_get(stats, "rebounds", "offensive")),
        "dreb": _num(_get(stats, "rebounds", "defensive")),
        "tov": _num(_get(stats, "turnovers", "total")),
        "tov_team": _num(_get(stats, "turnovers", "teamTotal")),
        "ast": _num(stats.get("assists")),
        "stl": _num(stats.get("steals")),
        "blk": _num(stats.get("blocks")),
        "pf": _num(_get(stats, "fouls", "total")),
        "pts_paint": _num(_get(stats, "points", "inPaint")),
        "pts_fast_break": _num(_get(stats, "points", "fastBreak")),
    }


def possessions(b: dict[str, float | None]) -> float | None:
    """Possession estimate for one team: FGA - OREB + TOV + 0.475 * FTA."""
    parts = (b["fga"], b["oreb"], b["tov"], b["fta"])
    if any(p is None for p in parts):
        return None
    fga, oreb, tov, fta = parts
    return fga - oreb + tov + FTA_POSS_WEIGHT * fta


def flatten_game_team(p: dict) -> dict[str, Any]:
    """Flatten one GameBoxScoreTeam payload into one team_games row."""
    team = box(p.get("teamStats") or {})
    opp = box(p.get("opponentStats") or {})

    # Both teams have (nearly) the same number of possessions in a game.
    # Averaging the two estimates removes most of the noise in each one.
    tp, op = possessions(team), possessions(opp)
    poss = (tp + op) / 2 if tp is not None and op is not None else None

    row: dict[str, Any] = {
        "game_id": p["gameId"],
        "team_id": p["teamId"],
        "season": p["season"],
        "season_type": p.get("seasonType"),
        "tournament": p.get("tournament"),
        "start_date": p["startDate"],
        "team": p["team"],
        "conference": p.get("conference"),
        "opponent_id": p["opponentId"],
        "opponent": p["opponent"],
        "opponent_conference": p.get("opponentConference"),
        "is_home": bool(p.get("isHome")),
        "neutral_site": bool(p.get("neutralSite")),
        "conference_game": bool(p.get("conferenceGame")),
        "game_minutes": _num(p.get("gameMinutes")),
        **team,
        "poss": poss,
        "api_poss": _num(_get(p, "teamStats", "possessions")),
    }
    for k in ("pts", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb",
              "tov", "ast", "stl", "blk", "pf"):
        row[f"opp_{k}"] = opp[k]
    return row


def is_complete(row: dict[str, Any]) -> bool:
    """True when the game has a final score. Scheduled games have no points yet."""
    return row["pts"] is not None and row["opp_pts"] is not None
