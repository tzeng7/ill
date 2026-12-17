"""The browser's model.js must match the Python model (run under Node)."""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from ncaab import matchup, profile
from ncaab.matchup import MARGIN_SD, Side

from .test_profile import con  # noqa: F401  (synthetic league fixture)

MODEL_JS = Path(__file__).parents[1] / "src" / "ncaab" / "site_static" / "model.js"
pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")


def node(script: str, payload) -> object:
    code = f"const M = require({json.dumps(str(MODEL_JS))}); const IN = {json.dumps(payload)};\n{script}"
    out = subprocess.run(["node", "-e", code], capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


def test_predict_matches_python():
    rng = np.random.default_rng(3)
    m = {"avg_eff": 104.0, "avg_tempo": 68.0, "hca": 1.7, "margin_sd": MARGIN_SD}
    cases = []
    for _ in range(25):
        a = dict(adj_o=float(rng.normal(110, 8)), adj_d=float(rng.normal(100, 8)), adj_t=float(rng.normal(68, 3)))
        b = dict(adj_o=float(rng.normal(110, 8)), adj_d=float(rng.normal(100, 8)), adj_t=float(rng.normal(68, 3)))
        cases.append({"a": a, "b": b, "site": int(rng.integers(-1, 2))})
    js = node("console.log(JSON.stringify(IN.cases.map(c => M.predict(c.a, c.b, IN.m, c.site))))",
              {"cases": cases, "m": m})
    for c, j in zip(cases, js):
        sa = Side(1, "A", None, 1, c["a"]["adj_o"], c["a"]["adj_d"], 0, c["a"]["adj_t"])
        sb = Side(2, "B", None, 2, c["b"]["adj_o"], c["b"]["adj_d"], 0, c["b"]["adj_t"])
        poss, margin = matchup.predict(sa, sb, m["avg_eff"], m["avg_tempo"], m["hca"], c["site"])
        assert j["poss"] == pytest.approx(poss, abs=1e-9)
        assert j["margin"] == pytest.approx(margin, abs=1e-9)
        assert j["ptsA"] == pytest.approx(sa.pts, abs=1e-9)
        assert j["winA"] == pytest.approx(sa.win_prob, abs=1e-6)     # erf approximation


def test_head_to_head_matches_python(con):  # noqa: F811
    as_of = matchup.latest_as_of(con, 2027)
    table, mus = profile.adjusted(con, 2027, as_of)
    pa = profile.team_profile(con, 2027, as_of, 3, table)
    pb = profile.team_profile(con, 2027, as_of, 7, table)
    py = profile.head_to_head(table, mus, 3, 7)
    js = node("console.log(JSON.stringify(M.headToHead(IN.pa, IN.pb, IN.mus)))",
              {"pa": pa, "pb": pb, "mus": {k: float(v) for k, v in mus.items()}})
    key = lambda r: (r["offense_team_id"], r["key"])
    js_by = {key(r): r for r in js}
    assert len(js) == len(py)
    for r in py:
        j = js_by[key(r)]
        assert j["expected"] == pytest.approx(r["expected"], abs=2e-4)     # profile values are rounded to 4 places
        assert (j["off_pctile"], j["def_pctile"]) == (r["off_pctile"], r["def_pctile"])
        if not r["style"]:
            assert j["verdict"] == matchup._classify(r["off_pctile"], r["def_pctile"])


def test_absence_shift():
    js = node("console.log(JSON.stringify([M.absenceShift(IN.miss, {absence_k: 10}), "
              "M.absenceShift(IN.miss, {absence_k: 0}), M.predict(IN.t, IN.t, IN.m, 0, 4, 0).margin]))",
              {"miss": [{"minute_share": 0.6}, {"minute_share": 0.25}],
               "t": {"adj_o": 110, "adj_d": 100, "adj_t": 68}, "m": {"avg_eff": 104, "avg_tempo": 68, "hca": 1.7, "margin_sd": 11.4}})
    assert js[0] == pytest.approx(8.5) and js[1] == 0
    assert js[2] == pytest.approx(-4.0)          # even teams, A missing 4 points of margin


def test_project_blends_like_python():
    from ncaab import lineratings
    rng = np.random.default_rng(5)
    from ncaab import blowout
    c, k = blowout.STRETCH["men"]
    m = {"avg_eff": 104.0, "avg_tempo": 68.0, "hca": 1.7, "margin_sd": MARGIN_SD,
         "line_hca": 3.1, "line_weight": lineratings.WEIGHT, "blend_sd": lineratings.BLEND_SD,
         "tot_mu": 141.0, "tot_weight": lineratings.TOT_WEIGHT, "stretch_c": c, "stretch_k": k}
    cases = []
    for _ in range(20):
        side = lambda: dict(adj_o=float(rng.normal(110, 8)), adj_d=float(rng.normal(100, 8)),
                            adj_t=float(rng.normal(68, 3)), lr=float(rng.normal(0, 8)), lt=float(rng.normal(0, 4)))
        cases.append({"a": side(), "b": side(), "site": int(rng.integers(-1, 2))})
    cases.append({**cases[0], "b": {**cases[0]["b"], "lr": None, "lt": None}})   # no line ratings: stats only
    js = node("console.log(JSON.stringify(IN.cases.map(c => M.project(c.a, c.b, IN.m, c.site))))",
              {"cases": cases, "m": m})
    for c, j in zip(cases, js):
        sa = Side(1, "A", None, 1, c["a"]["adj_o"], c["a"]["adj_d"], 0, c["a"]["adj_t"])
        sb = Side(2, "B", None, 2, c["b"]["adj_o"], c["b"]["adj_d"], 0, c["b"]["adj_t"])
        _, stats = matchup.predict(sa, sb, m["avg_eff"], m["avg_tempo"], m["hca"], c["site"])
        if c["b"]["lr"] is None:
            assert j["margin"] == pytest.approx(blowout.widen(stats, "men"), abs=1e-9) and j["lineMargin"] is None
            assert j["winA"] == pytest.approx(sa.win_prob, abs=1e-6)
            assert j["ptsA"] + j["ptsB"] == pytest.approx(sa.pts + sb.pts, abs=1e-9) and j["lineTotal"] is None
            continue
        pd = __import__("pandas")
        lf = lineratings.LineFit(2027, None, pd.Series({1: c["a"]["lr"], 2: c["b"]["lr"]}), m["line_hca"], 1,
                                 tot=pd.Series({1: c["a"]["lt"], 2: c["b"]["lt"]}), tot_mu=m["tot_mu"])
        line = lf.ratings[1] - lf.ratings[2] + m["line_hca"] * c["site"]
        raw = lineratings.blend(stats, line)
        assert j["margin"] == pytest.approx(blowout.widen(raw, "men"), abs=1e-9)
        assert j["winA"] == pytest.approx(lineratings.win_prob(raw), abs=1e-6)
        total = lineratings.blend_total(sa.pts + sb.pts, lineratings.line_total(lf, 1, 2))
        assert j["ptsA"] + j["ptsB"] == pytest.approx(total, abs=1e-9)
        assert j["ptsA"] - j["ptsB"] == pytest.approx(j["margin"], abs=1e-9)
    assert any(abs(j["margin"]) > k for j in js)          # the widening was exercised
