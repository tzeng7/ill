"""Per-league settings: load, save, and switching the running process."""

import json

from ncaab import matchup, ratings, settings


def test_save_and_load_round_trip(tmp_path):
    p = tmp_path / "s.json"
    p.write_text(settings.PATH.read_text())
    s = settings.load("women", p)
    settings.save("women", settings.Settings(150.0, 60.0, 0.9, 12.0), p)
    assert settings.load("women", p) == settings.Settings(150.0, 60.0, 0.9, 12.0)
    assert json.loads(p.read_text())["men"] == json.loads(settings.PATH.read_text())["men"]   # other league kept
    assert s == settings.load("women")


def test_activate_switches_fit_defaults():
    w, m = settings.load("women"), settings.load("men")
    settings.activate("women")
    assert (ratings.EFF_LAMBDA, ratings.HALF_LIFE_DAYS, ratings.PRIOR_REGRESS, matchup.MARGIN_SD) == \
        (w.ridge, w.half_life_days, w.prior_regress, w.margin_sd)
    settings.activate("men")
    assert ratings.EFF_LAMBDA == m.ridge and ratings.PRIOR_REGRESS == m.prior_regress
