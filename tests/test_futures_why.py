"""Reasons behind futures values: right past cases, right wording."""

import numpy as np
import pandas as pd

from ncaab import futures as fu, futures_why as fw

NAMES = {i: f"Team{i}" for i in range(1, 40)}


def past(rows):
    rows = [r if len(r) == 6 else (*r, False) for r in rows]             # last: beat a ranked team
    return pd.DataFrame(rows, columns=["week", "rank", "wins", "losses", "next", "strong"]).astype({"wins": float, "losses": float})


def week(losses=(), left=None, history=None, n=12, strong=()):
    ids = range(1, n + 1)
    t = pd.DataFrame({"rank": ids, "points": [1000 - 50 * i for i in ids], "wins": [0.0 if i in losses else 1.0 for i in ids],
                      "losses": [1.0 if i in losses else 0.0 for i in ids], "strong": [i in strong for i in ids]}, index=list(ids))
    return fw.Week(t, {i: [f"{'lost to' if i in losses else 'beat'} Foe by 9"] for i in ids}, left or {}, NAMES,
                   past([]) if history is None else history)


def swaps(upper, lower, passed, cases, strong=False, tag=""):
    return past([r for k in range(cases) for r in
                 ((f"{tag}{k}", upper, 1, 0, lower if k < passed else upper), (f"{tag}{k}", lower, 1, 0, upper if k < passed else lower, strong))])


def test_pass_rate_only_counts_weeks_when_neither_lost():
    d = pd.concat([swaps(10, 11, 3, 12), past([("x", 10, 0, 1, 15), ("x", 11, 1, 0, 10)])])
    assert fw._passed(d, 10, 11, False, False)[:2] == (3, 12)


def test_teams_around_the_cutoff_get_the_pass_count():
    w = week(history=swaps(10, 11, 3, 12))
    for team in (10, 11):                                      # the same event from both sides
        assert "moved ahead 3 of 12 times, a small sample." in fw._history(w, team, "top", 10)


def test_a_rivals_big_win_is_compared_with_past_big_wins():
    h = pd.concat([swaps(5, 6, 1, 20), swaps(5, 6, 9, 16, strong=True, tag="s")])
    assert "neither beat a ranked team, the lower team moved ahead 1 of 20 times." in fw._history(week(history=h), 5, "top", 5)
    said = fw._history(week(history=h, strong=(6,)), 5, "top", 5)
    assert "only the lower team beat a ranked team, the lower team moved ahead 9 of 16 times" in said


def test_few_cases_widen_to_nearby_ranks_the_same_distance_apart():
    h = pd.concat([swaps(5, 6, 1, 8), swaps(6, 7, 2, 8, tag="b"), swaps(6, 8, 8, 8, tag="c")])
    assert fw._passed(h, 5, 6, False, False) == (3, 16, 4, 6)


def test_one_loss_is_not_compared_with_two():
    h = past([(k, 11, 0, 1, 12) for k in range(15)] + [(k, 11, 0, 2, 99) for k in range(15)])
    said = fw._history(week(losses=(11,), history=h), 11, "top", 25)
    assert "lost once and won none" in said and "15 of 15" in said


def test_silent_about_the_past_when_cases_are_few_or_games_remain():
    assert fw._history(week(history=swaps(10, 11, 1, 5)), 10, "top", 10) is None
    w = week(history=swaps(10, 11, 1, 30), left={10: ["Rival"]})
    r = fw.poll_reason(w, 10, "top", 10, "Yes")
    assert "Still to play before the next poll: Rival." in r and "past seasons" not in r
    assert fw._history(week(losses=(4,), history=swaps(10, 11, 1, 30)), 11, "top", 10) is None    # a spot opened up


def test_reason_names_the_week_and_the_gap():
    why = fw.poll_reason(week(losses=(4,)), 10, "top", 10, "Yes")
    assert "Ranked No. 10. Since the last poll it beat Foe by 9." in why
    assert "Team4, in the top 10, lost." in why and "50 points ahead of Team11, No. 11" in why
    assert "Got no votes" in fw.poll_reason(week(), 30, "top", 10, "No")


def test_exact_rank_reason_starts_with_what_the_contract_needs():
    why = lambda team, n, side: fw.poll_reason(week(), team, "rank", n, side)
    assert why(1, 2, "Yes").startswith("A Yes bet wins only if Team1 drops from No. 1 to exactly No. 2.")
    assert why(2, 1, "Yes").startswith("A Yes bet wins only if Team2 climbs from No. 2 to No. 1.")
    assert why(3, 2, "No").startswith("A No bet wins unless Team3 climbs from No. 3 to exactly No. 2.")
    assert why(2, 2, "Yes").startswith("A Yes bet wins only if Team2 stays at No. 2.")


def test_conference_reason_counts_rivals_and_uses_the_right_end_of_the_range():
    st = fu.Strengths([1, 2, 3], ["A", "B", "C"], {"blend": np.array([20.0, 16.5, 10.0])}, 3.0)
    g = pd.DataFrame({"home_team_id": [1, 1, 2], "away_team_id": [2, 3, 1]})
    why = fw.conf_reason(st, g, 1, "reg", "Yes", 0.4, 0.6, 0.3)
    assert "3.5 points per game better than B" in why and "2 left at home and 1 away" in why and "puts Yes at 40%" in why
    assert "puts No at 40%" in fw.conf_reason(st, g, 2, "reg", "No", 0.1, 0.6, 0.3)
