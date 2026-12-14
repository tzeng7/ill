import pandas as pd
import pytest

from ncaab import db, matchup, ratings
from tests.test_ratings import synthetic_rows


@pytest.fixture
def con(tmp_path):
    c = db.connect(tmp_path / "m.duckdb")
    df = synthetic_rows()
    names = {0: "St. John's", 1: "Michigan", 2: "Michigan State", 3: "Texas A&M"}
    for col, idcol in (("team", "team_id"), ("opponent", "opponent_id")):
        df[col] = df[idcol].map(lambda i: names.get(i, f"T{i}"))
    c.register("syn", df)
    c.execute("INSERT INTO team_games BY NAME SELECT * FROM syn")
    c.unregister("syn")
    ratings.save(c, ratings.fit(c, 2027))
    yield c
    c.close()


def side(o, d, t):
    return matchup.Side(1, "A", None, 1, o, d, o - d, t)


def test_predict_math():
    a, b = side(115, 95, 70), side(105, 100, 66)
    poss, margin = matchup.predict(a, b, avg_eff=105, avg_tempo=68, hca=2.5, site_a=0)
    assert poss == pytest.approx(68)                  # 70 + 66 - 68
    assert a.eff == pytest.approx(110)                # 115 + 100 - 105
    assert b.eff == pytest.approx(95)                 # 105 + 95 - 105
    assert margin == pytest.approx((110 - 95) * 68 / 100)
    assert a.win_prob + b.win_prob == pytest.approx(1)
    assert a.win_prob == pytest.approx(matchup._phi(margin / matchup.MARGIN_SD))


def test_home_court_adds_twice_hca():
    a, b = side(110, 100, 68), side(108, 99, 68)
    _, neutral = matchup.predict(a, b, 105, 68, 2.5, site_a=0)
    _, home = matchup.predict(side(110, 100, 68), side(108, 99, 68), 105, 68, 2.5, site_a=1)
    assert home - neutral == pytest.approx(2 * 2.5 * 68 / 100)


def test_matchup_is_symmetric(con):
    ab = matchup.matchup(con, "Michigan", "T10", 2027)
    ba = matchup.matchup(con, "T10", "Michigan", 2027)
    assert ab.margin == pytest.approx(-ba.margin)
    assert ab.a.win_prob == pytest.approx(ba.b.win_prob)
    home = matchup.matchup(con, "Michigan", "T10", 2027, home="a")
    assert home.margin > ab.margin and home.site == "Michigan"


@pytest.mark.parametrize("query,expected", [
    ("st johns", "St. John's"), ("ST. JOHN'S", "St. John's"),
    ("michigan", "Michigan"),            # exact beats prefix "Michigan State"
    ("michigan st", "Michigan State"),   # unique prefix
    ("texas a&m", "Texas A&M"),
])
def test_find_team(con, query, expected):
    as_of = matchup.latest_as_of(con, 2027)
    tid = matchup.find_team(con, 2027, as_of, query)
    name = con.execute("SELECT team FROM ratings WHERE team_id = ? AND as_of = ?",
                       [tid, as_of]).fetchall()[0][0]
    assert name == expected


def test_find_team_errors(con):
    as_of = matchup.latest_as_of(con, 2027)
    with pytest.raises(LookupError, match="several teams"):
        matchup.find_team(con, 2027, as_of, "T1")       # T1, T10..T19
    with pytest.raises(LookupError, match="Did you mean: Michigan"):
        matchup.find_team(con, 2027, as_of, "Michgan")


def test_style_report_shape(con):
    m = matchup.matchup(con, "Michigan", "St. John's", 2027)
    assert len(m.factors) == 2 * len(matchup.FACTORS)
    assert m.factors[["off_pctile", "def_pctile"]].stack().between(0, 100).all()
    assert "Michigan vs St. John's, neutral site" in matchup.format_report(m)


@pytest.mark.parametrize("n,s", [(1, "1st"), (2, "2nd"), (3, "3rd"), (11, "11th"),
                                 (12, "12th"), (21, "21st"), (92, "92nd"), (100, "100th")])
def test_ordinals(n, s):
    assert matchup._ord(n) == s
