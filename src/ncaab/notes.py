"""Manual injury notes: injuries.csv at the repo root.

    team,player,status,note,until
    Illinois,Kylan Boswell,out,ankle,2027-01-10
    Purdue,Braden Smith,questionable,illness,

- status: out | doubtful | questionable | available. "available" clears a
  box-score flag (a player back from injury).
- until: optional last day the note applies (YYYY-MM-DD). Past it, the note is
  ignored, so old notes expire without editing the file.
- team names are forgiving (the same matching as the CLI). player names match
  the box-score name, ignoring case and punctuation.

Any bad row raises NoteError with its line number, so the site build fails
before deploy instead of publishing a wrong note.
"""

from __future__ import annotations

import csv
import re
from datetime import date
from pathlib import Path

import duckdb

from . import matchup

STATUSES = ("out", "doubtful", "questionable", "available")
COLUMNS = ["team", "player", "status", "note", "until"]


class NoteError(ValueError):
    pass


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def load(path: str | Path, con: duckdb.DuckDBPyConnection, season: int, as_of: date,
         today: date) -> list[dict]:
    """Rows still in force on `today`: {team_id, team, player, key, status, note, until}."""
    path = Path(path)
    if not path.exists():
        return []
    teams = dict(con.execute("SELECT team_id, team FROM ratings WHERE season = ? AND as_of = ?",
                             [season, as_of]).fetchall())
    out = []
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
        header = rows[0].keys() if rows else COLUMNS
    if list(header) != COLUMNS:
        raise NoteError(f"{path}: header must be {','.join(COLUMNS)}")
    for i, r in enumerate(rows, start=2):                       # line 1 is the header
        where = f"{path}:{i}"
        if not any((v or "").strip() for v in r.values()):
            continue
        status = (r["status"] or "").strip().lower()
        if status not in STATUSES:
            raise NoteError(f"{where}: status must be one of {', '.join(STATUSES)}, not {r['status']!r}")
        player = (r["player"] or "").strip()
        if not player:
            raise NoteError(f"{where}: player is empty")
        until = (r["until"] or "").strip()
        try:
            until = date.fromisoformat(until) if until else None
        except ValueError:
            raise NoteError(f"{where}: until must be YYYY-MM-DD, not {until!r}") from None
        if until and until < today:
            continue
        try:
            tid = matchup.find_team(con, season, as_of, (r["team"] or "").strip())
        except LookupError as e:
            raise NoteError(f"{where}: {e}") from None
        out.append({"team_id": tid, "team": teams[tid], "player": player, "key": _norm(player),
                    "status": status, "note": (r["note"] or "").strip(),
                    "until": until.isoformat() if until else None})
    return out
