"""Backtest: no look-ahead, correct scoring, correct game selection."""

from datetime import date, datetime

import numpy as np
import pandas as pd
import pytest

from ncaab import backtest as bt
from ncaab import db, ratings

from .test_ratings import MU_T, TRUE_D, TRUE_O, TRUE_T, synthetic_rows

FIRST_NCAA = datetime(2027, 3, 16, 23, 0)
PAIRS = [(0, 1), (2, 3), (4, 5), (6, 7)]


def ncaa_rows(template: pd.DataFrame) -> pd.DataFrame:
    """Neutral-site NCAA games with absurd scores (pairs' lower id wins by 100).

    If any of these leaked into the fit, the ratings would move a lot.
    """
    rows = []
    for i, (a, b) in enumerate(PAIRS):
        for team, opp, pts, opp_pts in ((a, b, 150.0, 50.0), (b, a, 50.0, 150.0)):
            r = template.iloc[0].to_dict()
            r.update(game_id=10_000 + i, team_id=team, opponent_id=opp, team=f"T{team}",
                     opponent=f"T{opp}", start_date=FIRST_NCAA.replace(day=16 + i),
                     season_type="postseason", tournament="NCAA", is_home=False,
                     neutral_site=True, conference_game=False, poss=70.0,
                     pts=pts, opp_pts=opp_pts)
            rows.append(r)
    return pd.DataFrame(rows)


@pytest.fixture
def con(tmp_path):
    c = db.connect(tmp_path / "b.duckdb")
    df = synthetic_rows()
    df = pd.concat([df, ncaa_rows(df)], ignore_index=True)
    c.register("syn", df)
    c.execute("INSERT INTO team_games BY NAME SELECT * FROM syn")
    c.unregister("syn")
    yield c
    c.close()


def test_pre_tournament_date(con):
    assert bt.first_ncaa_date(con, 2027) == date(2027, 3, 16)
    assert bt.pre_tournament_date(con, 2027) == date(2027, 3, 15)
    assert bt.first_ncaa_date(con, 2026) is None
    with pytest.raises(ValueError):
        bt.pre_tournament_date(con, 2026)


def test_tournament_uses_only_pre_tournament_games(con, monkeypatch):
    monkeypatch.setattr(ratings, "TEMPO_LAMBDA", 1e-6)
    p = bt.tournament(con, [2026, 2027], lam=1e-6)   # 2026 has no games: skipped
    assert len(p) == len(PAIRS)
    for (a, b), row in zip(PAIRS, p.sort_values("date").itertuples()):
        assert {row.team, row.opponent} == {f"T{a}", f"T{b}"}
        sign = 1 if row.team == f"T{a}" else -1
        poss = MU_T + TRUE_T[a] + TRUE_T[b]
        true_margin = (TRUE_O[a] + TRUE_D[b] - TRUE_O[b] - TRUE_D[a]) * poss / 100
        # Exactly the noiseless truth: the +100 results did not leak in.
        assert sign * row.pred_margin == pytest.approx(true_margin, abs=1e-3)
        assert row.margin == sign * 100


def test_holdout_excludes_ncaa_and_past_games(con):
    p = bt.holdout(con, [2027], cutoffs=[(3, 1)], days=30)
    assert (pd.to_datetime(p["date"]) > pd.Timestamp(2027, 3, 1)).all()
    assert (p["margin"].abs() != 100).all()
    assert len(p) > 0


def test_score_known_values():
    p = pd.DataFrame({"p_win": [0.8, 0.8, 0.3, 0.5], "won": [1, 0, 0, 1],
                      "pred_margin": [9.0, 9.0, -6.0, 0.5], "margin": [10, -2, -4, 3]})
    s = bt.score(p)
    assert s.n == 4
    assert s.accuracy == pytest.approx(3 / 4)
    assert s.brier == pytest.approx((0.04 + 0.64 + 0.09 + 0.25) / 4)
    assert s.log_loss == pytest.approx(-np.mean(np.log([0.8, 0.2, 0.7, 0.5])))
    assert s.bias == pytest.approx(np.mean([1, -11, 2, 2.5]))


def test_best_sd_recovers_true_sd():
    rng = np.random.default_rng(3)
    pred = rng.normal(0, 10, 20_000)
    won = (pred + rng.normal(0, 11, pred.size) > 0).astype(int)
    assert abs(bt._best_sd(pred, won) - 11) < 0.6


def test_calibration_table_folds_to_favorite():
    p = pd.DataFrame({"p_win": [0.95, 0.05, 0.55, 0.45], "won": [1, 1, 0, 0]})
    t = bt.calibration_table(p).set_index("games")
    # 0.95 (won) and 0.05 (underdog won) both fall in the 0.9-1.0 bin.
    hi = bt.calibration_table(p).iloc[-1]
    assert hi["games"] == 2 and hi["actual"] == pytest.approx(0.5)
    lo = bt.calibration_table(p).iloc[0]
    assert lo["games"] == 2 and lo["actual"] == pytest.approx(0.5)
    assert len(t) == 2


def test_season_to_date_never_sees_the_day_it_predicts(con, monkeypatch):
    # The +100 NCAA results start on Mar 16. Predicting Mar 16 must use only
    # games before it, so it equals the noiseless truth.
    monkeypatch.setattr(ratings, "TEMPO_LAMBDA", 1e-6)
    d = FIRST_NCAA.date()
    p = bt.season_to_date(con, 2027, start=d, end=d, lam=1e-6, prior_regress=0)
    assert len(p) == 1 and p["date"].iloc[0] == d
    row = p.iloc[0]
    a, b = PAIRS[0]
    poss = MU_T + TRUE_T[a] + TRUE_T[b]
    true_margin = (TRUE_O[a] + TRUE_D[b] - TRUE_O[b] - TRUE_D[a]) * poss / 100
    assert row.pred_margin == pytest.approx(true_margin, abs=1e-3)
    assert row.margin == 100


def test_season_to_date_defaults_and_one_row_per_game(con):
    p = bt.season_to_date(con, 2027, prior_regress=0)
    first = con.execute("SELECT min(start_date::DATE) FROM d1_team_games WHERE season = 2027").fetchall()[0][0]
    n = con.execute("SELECT count(DISTINCT game_id) FROM d1_team_games WHERE season = 2027 "
                    "AND start_date::DATE >= ?", [first + pd.Timedelta(days=14)]).fetchall()[0][0]
    assert len(p) == n == p["game_id"].nunique()
    assert min(p["date"]) >= first + pd.Timedelta(days=14)
    with pytest.raises(ValueError):
        bt.season_to_date(con, 2026)                     # nothing stored


def test_backtest_cli_women_to_date(con, tmp_path, monkeypatch, capsys):
    from ncaab import cli, women
    monkeypatch.setattr(women, "DB_PATH", tmp_path / "b.duckdb")   # the fixture's database
    con.close()
    cli.main(["backtest", "--women", "--to-date", "--season", "2027", "--prior", "0"])
    out = capsys.readouterr().out
    assert out.startswith("women, season 2027 to date") and "sd 11.8" in out and "all" in out
    cli.main(["backtest", "--women", "--first", "2025", "--last", "2027", "--prior", "0"])
    out = capsys.readouterr().out
    assert "seasons 2025, 2026 not stored; skipped" in out and "women, NCAA tournament" in out
