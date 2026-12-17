// Projection math for the browser. Mirrors the Python model exactly:
//   predict      <- ncaab.matchup.predict
//   headToHead   <- ncaab.profile.head_to_head (+ matchup._classify)
//   absenceShift <- ncaab.absence (missing-player adjustment)
// tests/test_model_js.py runs these under Node and compares them with the Python results.
"use strict";

(function (root) {
  // erf, Abramowitz & Stegun 7.1.26 (max error 1.5e-7)
  function erf(x) {
    const s = Math.sign(x), a = Math.abs(x), t = 1 / (1 + 0.3275911 * a);
    const y = 1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-a * a);
    return s * y;
  }
  const phi = (x) => 0.5 * (1 + erf(x / Math.SQRT2));

  // a, b: {adj_o, adj_d, adj_t}. siteA: +1 a at home, -1 b at home, 0 neutral.
  // shiftA / shiftB: points of margin removed for missing players (absenceShift).
  function predict(a, b, m, siteA, shiftA = 0, shiftB = 0) {
    const poss = a.adj_t + b.adj_t - m.avg_tempo;
    const effA = a.adj_o + b.adj_d - m.avg_eff + m.hca * siteA;
    const effB = b.adj_o + a.adj_d - m.avg_eff - m.hca * siteA;
    let ptsA = effA * poss / 100, ptsB = effB * poss / 100;
    const shift = shiftA - shiftB;                 // split the adjustment between the two scores
    ptsA -= shift / 2; ptsB += shift / 2;
    const margin = ptsA - ptsB;
    return { poss, ptsA, ptsB, margin, winA: phi(margin / m.margin_sd) };
  }

  // Widen a lopsided margin (ncaab.blowout.widen): the ridge ratings compress extremes.
  function widen(margin, m) {
    const c = m.stretch_c || 0, extra = Math.abs(margin) - (m.stretch_k || 0);
    return c === 0 || extra <= 0 ? margin : margin + c * extra * Math.sign(margin);
  }

  // The site's projection (ncaab.site.project). Margin: the stats margin averaged
  // with the line-rating margin when both teams have one, then widened; the win
  // chance uses the margin before widening. Total: the stats total averaged with
  // the line-fitted total when both teams have one. Scores split around the margin.
  function project(a, b, m, siteA, shiftA = 0, shiftB = 0) {
    const s = predict(a, b, m, siteA, shiftA, shiftB);
    const statsTotal = s.ptsA + s.ptsB;
    const lineTotal = a.lt == null || b.lt == null || m.tot_mu == null ? null : m.tot_mu + a.lt + b.lt;
    const total = lineTotal == null ? statsTotal : (1 - m.tot_weight) * statsTotal + m.tot_weight * lineTotal;
    let lineMargin = null, raw = s.margin, winA = s.winA;
    if (a.lr != null && b.lr != null && m.line_hca != null) {
      lineMargin = a.lr - b.lr + m.line_hca * siteA;
      raw = (1 - m.line_weight) * s.margin + m.line_weight * lineMargin;
      winA = phi(raw / m.blend_sd);
    }
    const margin = widen(raw, m);
    return { poss: s.poss, ptsA: (total + margin) / 2, ptsB: (total - margin) / 2, margin, winA,
             statsMargin: s.margin, lineMargin, statsTotal, lineTotal };
  }

  // Points of margin a team loses with these players out.
  // missing: [{minute_share, ...}]; m.absence_k = points per 1.0 of missing minute share.
  function absenceShift(missing, m) {
    if (!m.absence_k) return 0;
    const share = missing.reduce((s, x) => s + (x.minute_share || 0), 0);
    return m.absence_k * share;
  }

  function classify(off, def) {
    if (off >= 75 && def >= 75) return "strength vs strength";
    if (off <= 25 && def <= 25) return "weakness vs weakness";
    if (off - def >= 30) return "offense edge";
    if (def - off >= 30) return "defense edge";
    return "even";
  }

  // pa, pb: team profiles (profile.stats rows); mus: D1 averages by stat key.
  function headToHead(pa, pb, mus) {
    const rows = [];
    const get = (p, key, side) => p.stats.find((x) => x.key === key && x.side === side);
    for (const [off, dfn] of [[pa, pb], [pb, pa]]) {
      for (const key of Object.keys(mus)) {
        const o = get(off, key, "offense"), d = get(dfn, key, "defense");
        if (!o || !d || o.adjusted == null || d.adjusted == null) continue;
        rows.push({
          offense_team_id: off.team_id, defense_team_id: dfn.team_id, key, label: o.label,
          style: o.kind === "style", off_pctile: o.pctile, def_pctile: d.pctile,
          d1_average: mus[key], expected: o.adjusted + d.adjusted - mus[key],
          verdict: o.kind === "style" ? "style" : classify(o.pctile, d.pctile),
        });
      }
    }
    return rows;
  }

  // How much a battle matters: factor weight x size of the mismatch (or both elite).
  const WEIGHT = { efg: 1.0, tov_pct: 0.7, orb_pct: 0.5, ft_rate: 0.35, fg3_pct: 0.6, fg2_pct: 0.6,
                   stl_rate: 0.35, blk_rate: 0.3, fg3a_rate: 0.4, ast_rate: 0.2 };
  function leverage(r) {
    const gap = Math.abs(r.off_pctile - r.def_pctile);
    const both = Math.min(r.off_pctile, r.def_pctile);
    return (WEIGHT[r.key] || 0.3) * Math.max(gap, both >= 75 ? both - 25 : 0);
  }

  const api = { erf, phi, predict, project, absenceShift, classify, headToHead, leverage };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.Model = api;
})(typeof window !== "undefined" ? window : globalThis);
