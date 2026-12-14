"""ESPN's public injury list for men's college basketball.

This feed is unofficial and undocumented: it can change or disappear without
notice. In Dec 2026 it returned no college entries at all (the NBA version of
the same endpoint is populated). The dashboard shows whatever it lists and
otherwise relies on box-score availability (players.py).

Any failure returns `None`, so a broken feed never stops the daily build.
"""

from __future__ import annotations

import json
import urllib.request

URL = "https://site.api.espn.com/apis/site/v2/sports/basketball/mens-college-basketball/injuries"
TIMEOUT_S = 20


def parse(payload: dict) -> list[dict]:
    """Flatten ESPN's {injuries: [{displayName, injuries: [...]}, ...]} shape."""
    out = []
    for team in payload.get("injuries") or []:
        tname = team.get("displayName") or (team.get("team") or {}).get("displayName")
        for i in team.get("injuries") or []:
            a = i.get("athlete") or {}
            out.append({
                "team": tname,
                "player": a.get("displayName") or a.get("fullName"),
                "status": i.get("status") or (i.get("type") or {}).get("description"),
                "detail": i.get("shortComment") or i.get("longComment") or "",
                "date": (i.get("date") or "")[:10],
            })
    return [x for x in out if x["player"]]


def fetch(url: str = URL) -> list[dict] | None:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "ncaab-dashboard"})
        with urllib.request.urlopen(req, timeout=TIMEOUT_S) as r:
            return parse(json.load(r))
    except Exception:
        return None
