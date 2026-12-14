"""Manual injury notes: parsing, expiry, bad rows, and how they override box-score flags."""

import json

import pytest

from ncaab import matchup, notes, site

from .test_site import NOW, con  # noqa: F401  (rated league + team 1's box scores)

HEADER = "team,player,status,note,until\n"


def load(p, con):  # noqa: F811
    return notes.load(p, con, 2027, matchup.latest_as_of(con, 2027), NOW.date())


def write(tmp_path, body):
    p = tmp_path / "injuries.csv"
    p.write_text(HEADER + body)
    return p


def test_missing_file_means_no_notes(con, tmp_path):  # noqa: F811
    assert load(tmp_path / "nope.csv", con) == []


def test_expired_notes_are_dropped(con, tmp_path):  # noqa: F811
    p = write(tmp_path, "T1,Steady,out,ankle,2027-03-02\nT1,Cut,questionable,,2027-03-03\nt2,Someone,out,,\n")
    rows = load(p, con)          # today = Mar 3
    assert [(r["team_id"], r["player"], r["status"]) for r in rows] == [(1, "Cut", "questionable"), (2, "Someone", "out")]


@pytest.mark.parametrize("body, msg", [
    ("T1,Steady,injured,,\n", "status must be one of"),
    ("T1,,out,,\n", "player is empty"),
    ("T1,Steady,out,,March 9\n", "until must be YYYY-MM-DD"),
    ("Nowhere State,Steady,out,,\n", ":2:"),
])
def test_bad_rows_name_the_line(con, tmp_path, body, msg):  # noqa: F811
    with pytest.raises(notes.NoteError, match=msg):
        load(write(tmp_path, body), con)


def test_bad_header(con, tmp_path):  # noqa: F811
    p = tmp_path / "injuries.csv"
    p.write_text("team,player,status\nT1,Steady,out\n")
    with pytest.raises(notes.NoteError, match="header"):
        load(p, con)


def test_notes_override_box_score_flags(con, tmp_path):  # noqa: F811
    # Box scores flag Out Two and Gone Early (out) and Missed Last (missed last) on team 1.
    p = write(tmp_path, "T1,Out Two,available,back from ankle,\nT1,steady,doubtful,illness,\nT1,Ghost,out,,\n")
    s = site.build(con, 2027, tmp_path / "site", now=NOW, injuries=[], fetch_espn=False, fetch_odds=False, notes_path=p)
    assert s["notes"] == 3 and s["notes_unmatched"] == ["T1: Ghost"]
    data = json.loads((tmp_path / "site" / "data.json").read_text())
    g = next(g for g in data["games"] if g["away_id"] == 1)
    listed = {(x["name"], x["status"]) for x in g["away_out"]}
    assert listed == {("Gone Early", "out"), ("Missed Last", "missed last"),
                      ("Steady", "doubtful"), ("Ghost", "out")}     # Out Two cleared; "steady" takes the box-score spelling
    rot = {r["name"]: r for r in json.loads((tmp_path / "site" / "teams" / "1.json").read_text())["rotation"]}
    assert rot["Out Two"]["status"] == "out" and rot["Out Two"]["note_status"] == "available"
    assert rot["Steady"]["note"] == "illness" and "note_status" not in rot["Cut"]
