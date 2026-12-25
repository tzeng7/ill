"""Shared test setup."""

import pytest

from ncaab import kalshi, polls, report, settings


@pytest.fixture(autouse=True)
def men_settings():
    """Every test starts on the men's settings: settings.activate changes module globals."""
    settings.activate("men")
    yield
    settings.activate("men")


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """No test reaches ESPN or ncaa.com. Code that fetches polls or NET fails soft."""
    def off(*a, **k):
        raise RuntimeError("network off in tests")
    monkeypatch.setattr(polls, "_get", off)
    monkeypatch.setattr(report, "fetch_net", off)
    monkeypatch.setattr(kalshi, "_get", off)
