"""Tuning: a change passes only when every bar passes."""

from ncaab import tune


def res(rmse, ll, tll, seasons):
    return {"rmse": rmse, "log_loss": ll, "tourney_log_loss": tll, "season_rmse": dict(enumerate(seasons))}


CUR = res(12.10, 0.4860, 0.3900, [12.0, 12.1, 12.2, 12.1, 12.1])


def test_clear_win_passes():
    ok, why = tune.decide(CUR, res(12.05, 0.4850, 0.3890, [11.9, 12.0, 12.2, 12.0, 12.0]))
    assert ok and all(w.startswith("pass") for w in why)


def test_each_bar_can_fail():
    small = res(12.09, 0.4850, 0.3890, [11.99, 12.09, 12.19, 12.09, 12.09])        # gain under 0.02
    worse_ll = res(12.05, 0.4870, 0.3890, [11.9, 12.0, 12.1, 12.0, 12.0])
    few_wins = res(12.05, 0.4850, 0.3890, [11.5, 11.9, 12.3, 12.2, 12.2])          # 2 of 5 seasons
    tourney = res(12.05, 0.4850, 0.3950, [11.9, 12.0, 12.1, 12.0, 12.0])            # +0.005 in the tournament
    for cand, bar in [(small, 0), (worse_ll, 1), (few_wins, 2), (tourney, 3)]:
        ok, why = tune.decide(CUR, cand)
        assert not ok and why[bar].startswith("FAIL"), (bar, why)


def test_grid_includes_current():
    from ncaab import settings
    s = settings.load("men")
    assert (round(s.ridge), s.half_life_days, s.prior_regress) in tune.grid(s)
