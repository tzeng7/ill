"""AP poll projection: features, one draw per game, pinned results, probabilities that add up."""

import numpy as np
import pandas as pd
import pytest

from ncaab import pollproj as pp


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
                         "pred_margin": [pred_a, -pred_a]})


def model():
    # share_next = share - 0.3 * losses: only results move teams; tiny noise
    coef = np.zeros(len(pp.FEATURES) + 1)
    coef[1 + pp.FEATURES.index("share")] = 1.0
    coef[1 + pp.FEATURES.index("losses")] = -0.3
    return pp.Model(coef, np.full(len(pp.RANK_GROUPS) * 2, 1e-4), 0)


def test_features_count_results_per_team():
    c = cands(4)
    g = game(1, 1, 2, 5.0)
    X = pp.features(c, g, np.array([-3.0, 3.0]), 10.0)          # team 1 loses by 3
    col = {f: i for i, f in enumerate(pp.FEATURES)}
    assert X[0, col["losses"]] == 1 and X[1, col["wins"]] == 1 and X[2, col["wins"]] == 0
    assert X[0, col["bad_losses"]] == pytest.approx(pp._phi(0.5))   # lost a game it was favored in
    assert X[0, col["surprise"]] == pytest.approx(-0.8)            # (-3 - 5) / 10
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
