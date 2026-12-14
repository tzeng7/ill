from datetime import datetime

import pandas as pd
import pytest

from ncaab import db, odds

NOW = datetime(2026, 12, 14, 18, 0)


def matchup(mid, home, away, start="2026-12-15T00:00:00Z", **kw):
    return {"id": mid, "type": "matchup", "startTime": start, "isLive": False,
            "participants": [{"alignment": "home", "name": home}, {"alignment": "away", "name": away}], **kw}


def market(mid, kind, prices, alternate=False, period=0, status="open"):
    return {"matchupId": mid, "type": kind, "period": period, "isAlternate": alternate, "status": status,
            "prices": [{"designation": d, "points": pts, "price": pr} for d, pts, pr in prices]}


MATCHUPS = [
    matchup(1, "Iowa State", "Mississippi"),
    matchup(2, "Belmont", "College of Charleston"),
    matchup(3, "Live Game", "Other", isLive=True),
    matchup(4, "Half", "Game", parentId=1),
    {"id": 5, "type": "special", "participants": [{"name": "Duke"}]},
]
MARKETS = [
    market(1, "moneyline", [("home", None, -150), ("away", None, 130)]),
    market(1, "spread", [("home", -3.5, -105), ("away", 3.5, -115)]),
    market(1, "spread", [("home", -6.5, 150), ("away", 6.5, -180)], alternate=True),
    market(1, "total", [("over", 141.5, -110), ("under", 141.5, -110)]),
    market(1, "total", [("over", 70.5, -110), ("under", 70.5, -110)], period=1),
    market(2, "spread", [("home", 1.0, -113), ("away", -1.0, -103)]),
    market(3, "spread", [("home", 1.0, -110), ("away", -1.0, -110)]),
    market(4, "spread", [("home", 1.0, -110), ("away", -1.0, -110)]),
]


def test_parse_keeps_full_game_main_lines_only():
    df = parse = odds.parse(MATCHUPS, MARKETS, NOW).set_index("matchup_id")
    assert list(parse.index) == [1, 2]
    g = df.loc[1]
    assert (g.ml_home, g.ml_away, g.spread, g.spread_home_price, g.total, g.over_price) == \
        (-150, 130, -3.5, -105, 141.5, -110)
    assert pd.isna(df.loc[2, "ml_home"]) and df.loc[2, "spread"] == 1.0


def schedule(*rows):
    return pd.DataFrame([{"game_id": gid, "start_date": pd.Timestamp(t), "home_team": h, "away_team": a}
                         for gid, t, h, a in rows])


def test_match_uses_aliases_and_flips_when_teams_are_reversed():
    o = odds.parse(MATCHUPS, MARKETS, NOW)
    s = schedule((10, "2026-12-15 00:00", "Ole Miss", "Iowa State"),       # reversed vs Pinnacle
                 (11, "2026-12-15 00:30", "Belmont", "Charleston"),
                 (12, "2026-12-15 00:00", "Iowa", "Drake"))
    m, missed = odds.match(o, s)
    assert missed == []
    assert m[10]["spread"] == 3.5                                         # Ole Miss +3.5
    assert (m[10]["ml_home"], m[10]["ml_away"]) == (130, -150)
    assert (m[10]["spread_home_price"], m[10]["spread_away_price"]) == (-115, -105)
    assert m[10]["home_win"] == pytest.approx(1 - odds.implied(-150, 130))
    assert m[11]["spread"] == 1.0 and m[11]["ml_home"] is None


def test_match_needs_the_same_day():
    o = odds.parse(MATCHUPS, MARKETS, NOW)
    m, missed = odds.match(o, schedule((10, "2026-12-20 00:00", "Iowa State", "Ole Miss")))
    assert m == {} and len(missed) == 2


def test_implied_removes_the_margin():
    assert odds.implied(-110, -110) == pytest.approx(0.5)
    assert odds.implied(-200, 170) == pytest.approx((2 / 3) / (2 / 3 + 100 / 270))
    assert odds.implied(None, 120) is None


def test_refresh_stores_a_snapshot_and_survives_failure():
    con = db.connect(":memory:")
    fake = {"matchups": MATCHUPS, "markets/straight": MARKETS}
    assert odds.refresh(con, NOW, get=fake.__getitem__) == "2 games with lines"
    assert odds.last_fetch(con) == NOW
    assert len(odds.latest(con, NOW)) == 2

    def broken(path):
        raise OSError("down")
    later = NOW.replace(hour=20)
    assert odds.refresh(con, later, get=broken) == "fetch failed (OSError)"
    assert odds.last_fetch(con) == NOW                                    # the good copy stays
    assert len(odds.latest(con, later)) == 2


def test_one_exact_name_anchors_a_spelling_difference():
    o = odds.parse([matchup(7, "Tennessee Martn", "Northwestern State")],
                   [market(7, "spread", [("home", -4.0, -110), ("away", 4.0, -110)])], NOW)
    s = schedule((20, "2026-12-15 00:00", "UT Martin", "Northwestern State"),
                 (21, "2026-12-15 00:00", "Tennessee State", "Lipscomb"))
    m, missed = odds.match(o, s)
    assert list(m) == [20] and m[20]["spread"] == -4.0 and missed == []
    # neither name exact: no guess
    o2 = odds.parse([matchup(8, "Tennessee Martn", "Northwestern St Demons")],
                    [market(8, "spread", [("home", -4.0, -110)])], NOW)
    assert odds.match(o2, s)[0] == {}
