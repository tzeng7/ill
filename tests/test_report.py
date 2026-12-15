"""Report card: data checks catch bad rows; NET parsing and name matching."""

import pandas as pd

from ncaab import db, report

from .test_ratings import synthetic_rows


def test_data_checks_pass_then_catch_a_score_mismatch(tmp_path):
    con = db.connect(tmp_path / "r.duckdb")
    df = synthetic_rows()
    con.register("syn", df)
    con.execute("INSERT INTO team_games BY NAME SELECT * FROM syn")
    ok = {c["check"]: c["ok"] for c in report.data_checks(con, 2027)}
    assert all(ok.values()), ok
    con.execute("UPDATE team_games SET pts = pts + 1 WHERE game_id = 1 AND team_id = 0")
    bad = {c["check"]: c for c in report.data_checks(con, 2027)}
    assert not bad["Scores that differ between the two sides"]["ok"]
    assert bad["Scores that differ between the two sides"]["value"] == 2      # both rows disagree


HTML = """<html><body><table class="sticky"><thead><tr><th>Rank</th><th>School</th><th>Record</th></tr></thead>
<tbody><tr><td>1</td><td>Michigan St.</td><td>9-1</td></tr>
<tr><td>2</td><td>Southern California</td><td>8-2</td></tr>
<tr><td>3</td><td>Miami (OH)</td><td>7-1</td></tr>
<tr><td>4</td><td>St. Thomas (MN)</td><td>5-5</td></tr></tbody></table>
<table><tr><td>not this one</td></tr></table></body></html>"""


def test_parse_net_and_match_names():
    net = report.parse_net(HTML)
    assert net["Rank"].tolist() == [1, 2, 3, 4] and net["School"].iloc[0] == "Michigan St."
    ours = pd.DataFrame({"team_id": [1, 2, 3, 4, 5],
                         "team": ["Michigan State", "USC", "Miami (OH)", "St. Thomas", "Miami"]})
    assert report.match_names(net["School"], ours).tolist() == [1, 2, 3, 4]   # not Miami (FL)
