"""AP polls: parsing ESPN's format, storing, and fetching only what is new."""

from ncaab import db, polls


def rank(team, current, points, fpv=0):
    return {"current": current, "points": points, "firstPlaceVotes": fpv,
            "team": {"$ref": f"http://sports.core.api.espn.com/v2/.../teams/{team}?lang=en"}}


WEEK = {"date": "2026-12-08T08:00Z", "ranks": [rank(10, 1, 50, 2), rank(20, 2, 40)],
        "others": [rank(30, 0, 3)]}


def test_parse_week():
    rows = polls.parse_week(WEEK, 2027, 2, 6)
    assert [(r["espn_id"], r["rank"], r["points"]) for r in rows] == [("10", 1, 50.0), ("20", 2, 40.0), ("30", 0, 3.0)]
    assert rows[0]["first_place"] == 2 and str(rows[0]["poll_date"]) == "2026-12-08 08:00:00"


def test_refresh_fetches_only_new_weeks(tmp_path, monkeypatch):
    con = db.connect(tmp_path / "p.duckdb")
    con.execute("INSERT INTO teams VALUES (2027, 10, 'A', 'A', 'C'), (2027, 20, 'B', 'B', 'C'), (2027, 30, 'C', 'C', 'C')")
    calls = []
    base = "https://sports.core.api.espn.com/v2/sports/basketball/leagues/womens-college-basketball"
    pages = {f"{base}/seasons/2027/rankings/1": {"rankings": [
        {"$ref": f"http://x/seasons/2027/types/2/weeks/{w}/rankings/1"} for w in (5, 6)]}}
    for w in (5, 6):
        pages[f"https://x/seasons/2027/types/2/weeks/{w}/rankings/1"] = {**WEEK, "date": f"2026-12-0{w}T08:00Z"}

    def get(url):
        url = url.replace("http://", "https://")
        calls.append(url)
        return pages[url]
    monkeypatch.setattr(polls, "_get", get)
    assert polls.refresh(con, "women", 2027) == (2, [])
    assert con.execute("SELECT count(*), count(team_id) FROM polls").fetchone() == (6, 6)
    calls.clear()
    assert polls.refresh(con, "women", 2027, refetch_last=0)[0] == 0      # nothing new: list only
    assert len(calls) == 1
    assert polls.refresh(con, "women", 2027, refetch_last=1)[0] == 1      # the latest week again
    assert con.execute("SELECT count(*) FROM polls").fetchone()[0] == 6   # replaced, not duplicated
