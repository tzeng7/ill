"""Thin adapter over the official `cbbd` client."""

from __future__ import annotations

import os
import time
from datetime import datetime

import cbbd
from cbbd.exceptions import ApiException


class MissingApiKey(RuntimeError):
    pass


class CbbdSource:
    """Implements ingest.Source against the real CollegeBasketballData API."""

    def __init__(self, api_key: str | None = None, retries: int = 3):
        key = api_key or os.environ.get("CBBD_API_KEY")
        if not key:
            raise MissingApiKey(
                "CBBD_API_KEY is not set. Get a free key at https://collegebasketballdata.com "
                "and put it in .env (see .env.example)."
            )
        config = cbbd.Configuration(access_token=key)
        self._client = cbbd.ApiClient(config)
        self._games = cbbd.GamesApi(self._client)
        self._teams = cbbd.TeamsApi(self._client)
        self._ratings = cbbd.RatingsApi(self._client)
        self._lines = cbbd.LinesApi(self._client)
        self._retries = retries

    def _call(self, fn, **kwargs):
        for attempt in range(self._retries):
            try:
                return fn(**kwargs)
            except ApiException as e:
                # 429 = rate limited, 5xx = server trouble: wait and retry.
                retryable = e.status == 429 or (e.status or 0) >= 500
                if not retryable or attempt == self._retries - 1:
                    raise
                time.sleep(2 ** attempt * 5)

    def get_game_teams(self, start_date_range: datetime, end_date_range: datetime) -> list:
        return self._call(self._games.get_game_teams,
                          start_date_range=start_date_range, end_date_range=end_date_range)

    def get_games(self, start_date_range: datetime, end_date_range: datetime) -> list:
        """Scheduled and finished games (venue, home/away, neutral site), no box scores."""
        return self._call(self._games.get_games,
                          start_date_range=start_date_range, end_date_range=end_date_range)

    def get_game_players(self, start_date_range: datetime, end_date_range: datetime) -> list:
        """Player box scores, one item per team per game."""
        return self._call(self._games.get_game_players,
                          start_date_range=start_date_range, end_date_range=end_date_range)

    def get_teams(self, season: int) -> list:
        return self._call(self._teams.get_teams, season=season)

    def get_adjusted_efficiency(self, season: int) -> list:
        return self._call(self._ratings.get_adjusted_efficiency, season=season)

    def get_lines(self, start_date_range: datetime, end_date_range: datetime) -> list:
        """Betting lines per game, one entry per sportsbook."""
        return self._call(self._lines.get_lines,
                          start_date_range=start_date_range, end_date_range=end_date_range)
