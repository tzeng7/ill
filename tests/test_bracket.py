"""Bracket simulator: structure, simulation invariants, probabilities, rebuild checks."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from ncaab import bracket as br
from ncaab import matchup

REGIONS = ["East", "West", "South", "Midwest"]


def field_68() -> pd.DataFrame:
    """64 seed lines plus 4 First Four extras (East 16, West 16, South 11, Midwest 11)."""
    rows, tid = [], 0
    for reg in REGIONS:
        for seed in range(1, 17):
            rows.append({"team_id": tid, "region": reg, "seed": seed}); tid += 1
    for reg, seed in [("East", 16), ("West", 16), ("South", 11), ("Midwest", 11)]:
        rows.append({"team_id": tid, "region": reg, "seed": seed}); tid += 1
    return pd.DataFrame(rows)


def strengths(teams: pd.DataFrame, em) -> br.Strengths:
    r = pd.DataFrame({"team_id": teams["team_id"], "team": [f"T{t}" for t in teams["team_id"]],
                      "adj_o": 105 + np.asarray(em) / 2, "adj_d": 105 - np.asarray(em) / 2,
                      "adj_t": 68.0}).set_index("team_id")
    r["adj_em"] = r["adj_o"] - r["adj_d"]
    r["rank"] = r["adj_em"].rank(ascending=False, method="first").astype(int)
    return br.Strengths(r, 105.0, 68.0, date(2027, 3, 15))


def test_slots_follow_seed_order_and_first_four():
    b = br.Bracket(REGIONS, field_68())
    assert len(b.slots) == 64
    seeds = [b.teams.at[s[0], "seed"] for s in b.slots[:16]]
    assert seeds == br.SEED_ORDER
    assert sum(len(s) == 2 for s in b.slots) == 4


@pytest.mark.parametrize("mutate, msg", [
    (lambda t: t[~((t.region == "East") & (t.seed == 1))], "East seed 1"),
    (lambda t: pd.concat([t] + [t[(t.region == "East") & (t.seed == 5)].assign(team_id=i) for i in (900, 901)]), "need 1 team"),
])
def test_invalid_brackets_rejected(mutate, msg):
    with pytest.raises(ValueError, match=msg):
        br.Bracket(REGIONS, mutate(field_68()).reset_index(drop=True))
    with pytest.raises(ValueError, match="4 regions"):
        br.Bracket(REGIONS[:3], field_68())


def test_win_matrix_matches_matchup_predict():
    t = field_68()
    s = strengths(t, np.linspace(30, -10, len(t)))
    P = br.win_matrix(s, t["team_id"])
    np.testing.assert_allclose(P + P.T, 1.0)
    np.testing.assert_allclose(np.diag(P), 0.5)
    a = matchup.Side(0, "T0", "C", 1, *s.ratings.loc[0, ["adj_o", "adj_d", "adj_em", "adj_t"]])
    b = matchup.Side(9, "T9", "C", 2, *s.ratings.loc[9, ["adj_o", "adj_d", "adj_em", "adj_t"]])
    matchup.predict(a, b, s.avg_eff, s.avg_tempo, hca=0.0, site_a=0)
    assert P[0, 9] == pytest.approx(a.win_prob)


def test_every_round_has_exactly_the_right_number_of_teams():
    t = field_68()
    b = br.Bracket(REGIONS, t)
    P = br.win_matrix(strengths(t, np.random.default_rng(1).normal(10, 10, len(t))), t["team_id"])
    reach = br.simulate(b, P, n=2000, seed=1)
    np.testing.assert_allclose(reach.sum(axis=0), [64, 32, 16, 8, 4, 2, 1])
    for s in b.slots:   # each slot's First Four pair fills the slot exactly once
        assert reach[s, 0].sum() == pytest.approx(1.0)
    assert ((reach[:, :-1] - reach[:, 1:]) >= 0).all()   # can't reach a later round more often


def test_coin_flips_give_equal_chances():
    t = field_68()
    b = br.Bracket(REGIONS, t)
    reach = br.simulate(b, np.full((len(t), len(t)), 0.5), n=200_000, seed=2)
    singles = [s[0] for s in b.slots if len(s) == 1]
    pairs = [i for s in b.slots if len(s) == 2 for i in s]
    np.testing.assert_allclose(reach[singles, -1], 1 / 64, atol=0.002)
    np.testing.assert_allclose(reach[pairs, -1], 1 / 128, atol=0.0015)


def test_dominant_team_wins_and_is_picked():
    t = field_68()
    em = np.zeros(len(t)); em[20] = 200   # absurdly strong West 5 seed
    s = strengths(t, em)
    b = br.Bracket(REGIONS, t)
    adv = br.advancement(b, s, n=1000)
    assert adv.iloc[0]["team_id"] == 20 and adv.iloc[0]["Champ"] == pytest.approx(1.0)
    rounds = br.picks(b, adv)
    assert [len(r) for r in rounds] == [32, 16, 8, 4, 2, 1]
    assert rounds[-1] == ["T20"] and all("T20" in r for r in rounds)


def test_same_seed_same_result():
    t = field_68()
    s = strengths(t, np.random.default_rng(5).normal(10, 10, len(t)))
    b = br.Bracket(REGIONS, t)
    a1 = br.advancement(b, s, n=500, seed=7)
    a2 = br.advancement(b, s, n=500, seed=7)
    pd.testing.assert_frame_equal(a1, a2)


def test_check_tree_accepts_right_level_and_rejects_wrong():
    t = field_68()
    b = br.Bracket(REGIONS, t)
    tid = lambda k: t.at[b.slots[k][0], "team_id"]
    ok = pd.DataFrame([{"game_id": 1, "team_id": tid(0), "opponent_id": tid(1), "notes": "East - 1st Round"},
                       {"game_id": 2, "team_id": tid(0), "opponent_id": tid(3), "notes": "East - 2nd Round"},
                       {"game_id": 3, "team_id": tid(0), "opponent_id": tid(63), "notes": "National Championship"}])
    br._check_tree(b, ok)
    bad = ok.assign(notes=["East - 2nd Round", "East - 2nd Round", "Final Four"])
    with pytest.raises(ValueError, match="mismatch"):
        br._check_tree(b, bad)


def test_win_matrix_averages_line_ratings_when_given():
    import math
    from datetime import date
    from ncaab import bracket as br, lineratings
    r = pd.DataFrame({"team": ["A", "B", "C"], "adj_o": [110.0, 100.0, 100.0], "adj_d": [100.0, 100.0, 100.0],
                      "adj_t": [70.0, 70.0, 70.0], "adj_em": [10.0, 0.0, 0.0], "rank": [1, 2, 3]},
                     index=pd.Index([1, 2, 3], name="team_id"))
    s = br.Strengths(r, 100.0, 70.0, date(2027, 3, 1))
    stats = br.win_matrix(s, [1, 2, 3])
    s.line = pd.Series({1: 2.0, 2: 0.0})                       # team 3 has no line rating
    P = br.win_matrix(s, [1, 2, 3])
    stats_margin = 10.0 * 70 / 100
    want = 0.5 * math.erfc(-((stats_margin + 2.0) / 2) / lineratings.BLEND_SD / math.sqrt(2))
    assert P[0, 1] == pytest.approx(want)
    assert P[1, 0] == pytest.approx(1 - want)
    assert P[0, 2] == pytest.approx(0.5 * math.erfc(-stats_margin / lineratings.BLEND_SD / math.sqrt(2)))
    assert stats[0, 1] != pytest.approx(P[0, 1])
