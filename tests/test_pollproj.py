"""AP poll projection: features, one draw per game, pinned results, probabilities that add up."""

from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from ncaab import pollproj as pp, settings


def cands(n=30):
    c = pd.DataFrame(index=pd.Index(range(1, n + 1), name="team_id"))
    c["share"] = np.clip(1 - (c.index - 1) / 25, 0, None)
    c["in_poll"] = (c["share"] > 0).astype(float)
    c["rating"] = 3.0 - c.index / 10
    c["team"] = [f"T{i}" for i in c.index]
    c["ap_rank"] = np.where(c.index <= 25, c.index, 0)
    c["our_rank"] = c.index
    return c


def game(gid, a, b, pred_a):
    """Both rows of one game: a vs b with a predicted margin for a."""
    return pd.DataFrame({"game_id": [gid, gid], "team_id": [a, b], "opponent_id": [b, a],
                         "is_home": [True, False], "neutral_site": [False, False],
                         "pred_margin": [pred_a, -pred_a], "opp_share": [0.0, 0.0]})


def model():
    # share_next = share - 0.3 * losses: only results move teams; tiny noise
    coef = np.zeros((2, len(pp.FEATURES) + 1))
    coef[:, 1 + pp.FEATURES.index("share")] = 1.0
    coef[:, 1 + pp.FEATURES.index("losses")] = -0.3
    return pp.Model(coef, [np.array([-1e-4, 1e-4])] * pp.N_GROUPS, 0)


def test_features_count_results_per_team():
    c = cands(4)
    g = game(1, 1, 2, 5.0)
    X = pp.features(c, g, np.array([-3.0, 3.0]), 10.0)          # team 1 loses by 3
    col = {f: i for i, f in enumerate(pp.FEATURES)}
    assert X[0, col["losses"]] == 1 and X[1, col["wins"]] == 1 and X[2, col["wins"]] == 0
    assert X[0, col["bad_losses"]] == pytest.approx(pp._phi(0.5))   # lost a game it was favored in
    assert X[0, col["surprise"]] == pytest.approx(-3 * np.tanh(0.8 / 3))      # (-3 - 5) / 10, leveling off at 3
    assert X[0, col["loss_x_share"]] == pytest.approx(c.loc[1, "share"])


def test_simulation_probabilities_add_up_and_follow_results():
    c = cands(30)
    g = game(1, 1, 30, 40.0)                                      # #1 is a 40-point favorite
    sim = pp.simulate(model(), c, g, 10.0, n=400)
    assert sim["p_top25"].sum() == pytest.approx(25.0)
    assert sim["p_1"].sum() == pytest.approx(1.0)
    assert sim.loc[1, "p_1"] > 0.99                               # almost never loses
    lost = g.assign(margin=[-1.0, 1.0])                           # but it did lose (already played)
    sim2 = pp.simulate(model(), c, lost, 10.0, n=200, pin_known=True)
    assert sim2.loc[1, "p_1"] == 0.0 and sim2.loc[2, "p_1"] > 0.99


def test_both_rows_of_a_game_share_one_draw():
    # Teams 3 and 4 play a coin flip; team 5 is idle. Exactly one of 3 and 4 loses
    # (and drops 0.3 in share, below team 5), so team 5 is 4th in every simulation.
    # Separate draws per row would sometimes sink both (team 5 3rd) or neither (5th).
    c = cands(6)
    sim = pp.simulate(model(), c, game(1, 3, 4, 0.0), 10.0, n=400)
    assert (sim.loc[5, ["rank_lo", "rank_med", "rank_hi"]] == 4).all()


def test_votes_of_beaten_teams_count_only_after_a_win():
    c = cands(4)
    c["share"] = [0.6, 0.9, 1.0, 0.0]
    g = pd.concat([game(1, 1, 2, 5.0).assign(opp_share=[0.9, 0.6]), game(2, 3, 4, 5.0).assign(opp_share=[0.5, 1.0])])
    col = {f: i for i, f in enumerate(pp.FEATURES)}
    X = pp.features(c, g, np.array([3.0, -3.0, 3.0, -3.0]), 10.0)  # teams 1 and 3 win
    assert X[0, col["beat_votes"]] == pytest.approx(np.tanh(0.9 * 0.4)) and X[1, col["beat_votes"]] == 0.0
    assert X[2, col["beat_votes"]] == 0.0 and X[2, col["upset_wins"]] == 0.0      # every vote already: no room
    assert X[:, col["no_loss"]].tolist() == [1, 0, 1, 0]
    assert X[1, col["loss_x_rating"]] == pytest.approx(c.loc[2, "rating"]) and X[0, col["loss_x_rating"]] == 0


def test_noise_groups_split_by_rank_votes_and_week():
    X = np.zeros((10, len(pp.FEATURES)))
    col = {f: i for i, f in enumerate(pp.FEATURES)}
    X[:, col["share"]] = [1, .9, .8, .05, .03, .01, .001, .001, .8, .8]
    X[7, col["losses"]] = 1                                       # lost
    X[8, col["upset_wins"]] = 0.5                                 # won a game it might have lost
    X[9, col["beat_votes"]] = 0.1                                 # beat a team voters like
    grp = pp._noise_group(np.array([1, 5, 6, 25, 0, 0, 0, 0, 6, 6]), X)
    assert grp.tolist() == [0, 0, 3, 6, 9, 12, 15, 17, 4, 4] and grp.max() < pp.N_GROUPS


def test_ranked_and_unranked_teams_are_fitted_apart():
    # Ranked teams keep their share; unranked ones lose all of it.
    rng = np.random.default_rng(0)
    rows = pd.DataFrame(0.0, index=range(400), columns=pp.FEATURES)
    rows["share"], rows["ap_rank"] = rng.uniform(0, 1, 400), np.arange(400) % 2 * 10
    rows["target"] = np.where(rows["ap_rank"] > 0, rows["share"], 0.0)
    m = pp.fit_model(rows, ridge=1e-6)
    X = np.zeros((2, len(pp.FEATURES)))
    X[:, pp.FEATURES.index("share")] = 0.5
    mu, _ = pp.predict_share(m, X, np.array([10, 0]))
    assert mu == pytest.approx([0.5, 0.0], abs=1e-3)


def test_unbeaten_ranked_teams_can_keep_their_order():
    nxt = np.array([0.5, 0.9, 0.7, 0.8, 0.6])
    out = pp._keep_order(nxt, np.array([1, 2, 3, 0, 4]), np.array([0, 0, 1, 0, 0]))
    assert out.tolist() == [0.9, 0.6, 0.7, 0.8, 0.5]              # team 3 lost and team 4 is unranked: untouched


def test_tied_ranks_are_treated_alike():
    c = cands(30)
    c.loc[8:9, ["share", "rating", "ap_rank"]] = [0.7, 2.2, 8]
    m = model()
    m.misses[:] = [np.linspace(-0.1, 0.1, 41)] * pp.N_GROUPS
    sim = pp.simulate(m, c, game(1, 29, 30, 0.0), 10.0, n=3000)
    assert sim.loc[8, "p_top5"] == pytest.approx(sim.loc[9, "p_top5"], abs=0.03)
    assert abs(sim.loc[8, "exp_share"] - sim.loc[9, "exp_share"]) < 0.005


def test_a_big_win_can_move_a_team_up_but_never_down():
    rank, none = np.array([1, 2, 3, 4]), np.zeros(4)
    big = np.array([False, False, True, False])
    place = lambda nxt, b: list(np.argsort(np.argsort(-pp._keep_order(np.array(nxt), rank, none, b))) + 1)
    assert place([0.9, 0.7, 0.8, 0.5], big) == [1, 3, 2, 4]              # drew better than No. 2: passes it
    assert place([0.9, 0.7, 0.4, 0.5], big) == [1, 2, 3, 4]              # drew worse than No. 4: keeps its place
    assert place([0.9, 0.7, 0.8, 0.5], ~big & False) == [1, 2, 3, 4]     # no big win: order kept


def test_beaten_share_undoes_the_room_factor():
    X = np.zeros((1, len(pp.FEATURES)))
    X[0, pp.FEATURES.index("share")], X[0, pp.FEATURES.index("beat_votes")] = 0.6, np.tanh(0.8 * 0.4)
    assert np.isclose(pp._beaten_share(X)[0], 0.8)


def test_a_result_counts_more_early_in_the_season_only():
    day = lambda *d: pp.early_weight(2027, datetime(*d))
    assert day(2026, 10, 19) == day(2026, 11, 8) == 1.0
    assert day(2026, 11, 23) > day(2026, 12, 21) > day(2027, 2, 15) and day(2027, 2, 15) < 0.1
    c, g = cands(4), game(1, 1, 2, 5.0).assign(opp_share=[0.9, 0.6])
    col = {f: i for i, f in enumerate(pp.FEATURES)}
    X = pp.features(c.assign(early=0.5), g, np.array([-3.0, 3.0]), 10.0)
    assert X[0, col["early_losses"]] == 0.5 and X[1, col["early_beat_votes"]] == pytest.approx(0.5 * X[1, col["beat_votes"]])
    late = pp.features(c, g, np.array([-3.0, 3.0]), 10.0)
    assert (late[:, col["early"]:] == 0).all() and np.array_equal(late[:, :col["early"]], X[:, :col["early"]])
    a, b = pp._noise_group(np.array([5]), X[:1]), pp._noise_group(np.array([5]), late[:1])
    assert a[0] == b[0] + pp.WEEK_GROUPS and a[0] < pp.N_GROUPS


def test_one_huge_week_levels_off():
    # Three wins over top teams (as Louisville had in November 2026) are not worth three times one.
    one, three = (pp.columns(np.array([0.1]), np.array([2.0]), np.array([k]), np.zeros(1), np.array([0.7 * k]), np.zeros(1),
                             np.array([1.0 * k]), np.array([0.7 * k]), 1.0)[0] for k in (1.0, 3.0))
    for f in ("upset_wins", "beat_votes", "early_beat_votes"):
        i = pp.FEATURES.index(f)
        assert one[i] < three[i] < 1.0 < 3 * one[i]


def test_the_womens_poll_model_has_no_early_terms_or_caps():
    settings.activate("women")
    assert pp.early_weight(2027, datetime(2026, 11, 9)) == 0.0
    X = pp.columns(np.array([0.2]), np.array([2.0]), np.array([3.0]), np.zeros(1), np.array([2.0]), np.zeros(1),
                   np.array([5.0]), np.array([2.0]), 0.0)[0]
    assert X[pp.FEATURES.index("upset_wins")] == pytest.approx(1.6) and X[pp.FEATURES.index("surprise")] == 5.0
    assert pp._beaten_share(X[None])[0] == pytest.approx(2.0)
