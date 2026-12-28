// NCAAB dashboard: plain JS, no build step. Data comes from data.json and teams/<id>.json.
// All data-derived text goes in through textContent (h() below), never innerHTML.
"use strict";

const app = document.getElementById("app");
const tip = document.getElementById("tip");
const SVGNS = "http://www.w3.org/2000/svg";
let DATA = null;
const state = { conf: "power", q: "", sort: "rank", asc: true, gamesPower: true, availPower: true };

// ---------- helpers ----------
function h(tag, attrs, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v == null || v === false) continue;
    if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (k === "class") el.className = v;
    else el.setAttribute(k, v === true ? "" : v);
  }
  for (const c of kids.flat()) if (c != null && c !== false) el.append(c instanceof Node ? c : String(c));
  return el;
}
function s(tag, attrs, ...kids) {
  const el = document.createElementNS(SVGNS, tag);
  for (const [k, v] of Object.entries(attrs || {})) if (v != null) el.setAttribute(k, v);
  for (const c of kids.flat()) if (c != null) el.append(c instanceof Node ? c : document.createTextNode(String(c)));
  return el;
}
const signed = (x, d = 1) => (x > 0 ? "+" : x < 0 ? "−" : "") + Math.abs(x).toFixed(d);
const pct = (x) => Math.round(x * 100) + "%";
// What the projections are, in one sentence (the line ratings exist once betting lines are stored).
const blendNote = () => DATA.model.line_hca != null
  ? "Projections average this site's stats model with team ratings fitted to past betting lines (spreads and totals)." : "";
// Betting lines: American price, points, and the favorite's spread from the home team's line.
const price = (x) => (x == null ? "—" : (x > 0 ? "+" : "−") + Math.abs(Math.round(x)));
const pts = (x) => (Number.isInteger(x) ? x.toFixed(0) : x.toFixed(1));
const favSpread = (o, home, away) => o.spread == null ? null
  : o.spread === 0 ? "Pick'em" : `${o.spread < 0 ? home : away} −${pts(Math.abs(o.spread))}`;
const linesTime = () => DATA.odds && DATA.odds.fetched_at ? new Date(DATA.odds.fetched_at)
  .toLocaleString([], { month: "short", day: "numeric", hour: "numeric", minute: "2-digit" }) : null;
const teamLink = (id, name) => h("a", { href: `#/team/${id}` }, name);
const confName = (c) => c || "—";

function showTip(evt, rows) {
  tip.replaceChildren(...rows);
  tip.hidden = false;
  const pad = 14, r = tip.getBoundingClientRect();
  let x = evt.clientX + pad, y = evt.clientY + pad;
  if (x + r.width > innerWidth - 8) x = evt.clientX - r.width - pad;
  if (y + r.height > innerHeight - 8) y = evt.clientY - r.height - pad;
  tip.style.left = x + "px"; tip.style.top = y + "px";
}
const hideTip = () => { tip.hidden = true; };

function niceTicks(lo, hi, n = 5) {
  const step0 = (hi - lo) / n, mag = 10 ** Math.floor(Math.log10(step0));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((m) => m >= step0);
  const out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(+v.toFixed(6));
  return out;
}

const STATUS = {
  "out": { cls: "out", icon: "✕", label: "Out 2+ games" },
  "missed last": { cls: "missed", icon: "!", label: "Missed last game" },
  "minutes down": { cls: "down", icon: "↓", label: "Minutes down" },
};
function statusEl(st) {
  const m = STATUS[st];
  return m ? h("span", { class: `status ${m.cls}` }, h("i", { "aria-hidden": "true" }, m.icon), m.label) : "";
}

// ---------- men / women ----------
// The women's site is a second copy of these files under w/, with its own data.
const WOMEN = () => DATA.league === "women";
const SHARED_PAGES = ["", "games", "matchup", "bracket", "polls", "futures", "model"];   // team ids differ between the two sites
function setupLeague() {
  const w = WOMEN();
  document.querySelector(".brand").textContent = w ? "NCAAW ratings" : "NCAAB ratings";
  document.title = w ? "NCAAW ratings" : "NCAAB ratings";
  if (w) {
    document.querySelector('nav a[data-route="availability"]').remove();   // needs player box scores
    document.querySelector('nav a[data-route="recaps"]').remove();         // men's play-by-play only
    document.querySelector("footer p").replaceChildren("Game data: ESPN, via ",
      h("a", { href: "https://github.com/sportsdataverse/wehoop" }, "sportsdataverse"),
      " (CC BY 4.0). Win probabilities are model estimates.");
  }
}
function leagueLinks(page) {
  const w = WOMEN(), keep = SHARED_PAGES.includes(page || "") ? `#/${page || ""}` : "#/";
  const other = (w ? "../" : "w/") + keep;
  document.getElementById("league").replaceChildren(
    h("a", { href: w ? other : "#/", class: w ? "" : "on", "aria-current": w ? null : "page" }, "Men"),
    h("a", { href: w ? "#/" : other, class: w ? "on" : "", "aria-current": w ? "page" : null }, "Women"));
}

// ---------- routing ----------
async function route() {
  hideTip();
  if (!DATA) {
    const r = await fetch("data.json", { cache: "no-cache" });
    DATA = await r.json();
    const t = new Date(DATA.generated_at);
    const stale = DATA.generated_at.slice(0, 10) > DATA.as_of;
    document.getElementById("updated").textContent =
      `Updated ${t.toLocaleString([], { month: "short", day: "numeric", hour: "numeric", minute: "2-digit" })}` +
      (stale ? ` · ratings through ${DATA.as_of}` : "");
    setupLeague();
  }
  const [, page, arg] = location.hash.split("/");
  leagueLinks(page);
  document.querySelectorAll("nav a").forEach((a) =>
    a.classList.toggle("on", a.dataset.route === (page === "recap" ? "recaps" : page || "ratings")));
  window.scrollTo(0, 0);
  if (page === "team" && arg) return renderTeam(+arg);
  if (page === "matchup") { const [, , x, y, v] = location.hash.split("/"); return renderMatchup(+x || null, +y || null, v || null); }
  if (page === "recaps") return renderRecaps();
  if (page === "recap" && arg) return renderRecap(arg);
  if (page === "bracket") return renderBracket();
  if (page === "polls") return renderPolls();
  if (page === "futures") return WOMEN() ? renderWomenFutures() : renderFutures();
  if (page === "model") return renderModel();
  if (page === "games") return renderGames();
  if (page === "availability") return renderAvailability();
  return renderRatings();
}
addEventListener("hashchange", route);
route().catch((e) => { app.replaceChildren(h("p", { class: "muted" }, "Could not load data: " + e.message)); });

// ---------- ratings ----------
function confOptions() {
  const confs = [...new Set(DATA.teams.map((t) => t.conf).filter(Boolean))].sort();
  return [["power", "Power conferences"], ["all", "All D1"], ...confs.map((c) => [c, c])];
}
function inConf(t) {
  return state.conf === "all" || (state.conf === "power" ? t.power : t.conf === state.conf);
}

function renderRatings() {
  const sel = h("select", { "aria-label": "Conference", onchange: (e) => { state.conf = e.target.value; renderRatings(); } },
    confOptions().map(([v, l]) => h("option", { value: v, selected: v === state.conf }, l)));
  const search = h("input", { type: "search", placeholder: "Find a team", value: state.q, "aria-label": "Find a team",
    oninput: (e) => { state.q = e.target.value; drawTable(); } });
  const tableBox = h("div", { class: "scroll" });
  const shown = DATA.teams.filter(inConf);

  const cols = [
    ["rank", "Rk", true], ["team", "Team", true, "l"], ["conf", "Conf", true, "l"], ["record", "W-L", false],
    ["adj_em", "AdjEM", false], ["adj_o", "AdjO", false], ["adj_d", "AdjD", true], ["adj_t", "Tempo", false],
    ["sos", "SOS", false], ["rank_change", "7-day", false], ["out", "Out", false],
  ];
  const outBy = new Map();
  for (const a of DATA.availability) if (a.status !== "minutes down") outBy.set(a.team_id, (outBy.get(a.team_id) || 0) + 1);
  for (const t of DATA.teams) t.out = outBy.get(t.id) || 0;
  function drawTable() {
    const q = state.q.trim().toLowerCase();
    let rows = shown.filter((t) => !q || t.team.toLowerCase().includes(q));
    const k = state.sort, dir = state.asc ? 1 : -1;
    rows = rows.slice().sort((a, b) => {
      const x = a[k], y = b[k];
      if (x == null) return 1; if (y == null) return -1;
      return (typeof x === "string" ? x.localeCompare(y) : x - y) * dir;
    });
    const head = h("tr", null, cols.map(([key, label, defAsc, cls]) => h("th", {
      class: ["sort", cls, state.sort === key && "sorted", state.sort === key && state.asc && "asc"].filter(Boolean).join(" "),
      scope: "col", tabindex: "0",
      onclick: () => { if (state.sort === key) state.asc = !state.asc; else { state.sort = key; state.asc = defAsc; } drawTable(); },
      onkeydown: (e) => { if (e.key === "Enter") e.target.click(); },
    }, label)));
    const body = rows.map((t) => h("tr", null,
      h("td", null, t.rank), h("td", { class: "l" }, teamLink(t.id, t.team)), h("td", { class: "l" }, confName(t.conf)),
      h("td", null, t.record), h("td", null, signed(t.adj_em, 2)),
      h("td", null, t.adj_o.toFixed(1), h("span", { class: "rk" }, t.adj_o_rank)),
      h("td", null, t.adj_d.toFixed(1), h("span", { class: "rk" }, t.adj_d_rank)),
      h("td", null, t.adj_t.toFixed(1), h("span", { class: "rk" }, t.adj_t_rank)),
      h("td", null, t.sos == null ? "—" : signed(t.sos, 1), t.sos_rank && h("span", { class: "rk" }, t.sos_rank)),
      h("td", { class: t.rank_change > 0 ? "up" : t.rank_change < 0 ? "down" : "" },
        t.rank_change == null || t.rank_change === 0 ? "–" : (t.rank_change > 0 ? "▲" : "▼") + Math.abs(t.rank_change)),
      h("td", null, t.out ? h("a", { href: `#/team/${t.id}`, title: "Rotation players who missed the latest game or more" }, t.out) : ""),
    ));
    tableBox.replaceChildren(h("table", { class: "ratings" }, h("thead", null, head), h("tbody", null, body)));
  }
  drawTable();

  const chart = h("div", { class: "chart" });
  app.replaceChildren(
    h("h1", null, "Ratings"),
    h("p", { class: "sub" }, "Points per 100 possessions against an average D1 team. AdjEM = AdjO − AdjD. Small numbers are national ranks."),
    h("div", { class: "filters" }, sel, search),
    h("section", null, h("h2", null, "Offense vs defense"), chart,
      h("div", { class: "legend" },
        h("span", null, h("span", { class: "dot", style: "background:var(--s1)" }), sel.selectedOptions[0].textContent),
        h("span", null, h("span", { class: "dot", style: "background:var(--ctx)" }), "Other D1 teams"),
        h("span", null, "Up and right is better. Dashed lines are D1 averages."))),
    h("section", null, tableBox),
  );
  scatter(chart, DATA.teams, new Set(shown.map((t) => t.id)));
}

function scatter(box, teams, hi) {
  const W = Math.max(320, Math.min(1000, box.clientWidth || 1000)), H = W < 600 ? Math.round(W * 0.95) : 440;
  const m = { l: 56, r: 16, t: 14, b: 44 };
  const xo = teams.map((t) => t.adj_o), yd = teams.map((t) => t.adj_d);
  const x0 = Math.min(...xo) - 1, x1 = Math.max(...xo) + 1, y0 = Math.min(...yd) - 1, y1 = Math.max(...yd) + 1;
  const X = (v) => m.l + (v - x0) / (x1 - x0) * (W - m.l - m.r);
  const Y = (v) => m.t + (v - y0) / (y1 - y0) * (H - m.t - m.b);       // low AdjD (good) at the top
  const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, role: "img",
    "aria-label": "Scatter plot of adjusted offense against adjusted defense. The table below lists every value." });
  for (const v of niceTicks(x0, x1, W < 600 ? 4 : 8)) {
    svg.append(s("line", { class: "gridl", x1: X(v), x2: X(v), y1: m.t, y2: H - m.b }),
      s("text", { x: X(v), y: H - m.b + 16, "text-anchor": "middle" }, v));
  }
  for (const v of niceTicks(y0, y1, 6)) {
    svg.append(s("line", { class: "gridl", x1: m.l, x2: W - m.r, y1: Y(v), y2: Y(v) }),
      s("text", { x: m.l - 8, y: Y(v) + 4, "text-anchor": "end" }, v));
  }
  const avgO = xo.reduce((a, b) => a + b) / xo.length, avgD = yd.reduce((a, b) => a + b) / yd.length;
  svg.append(s("line", { class: "avg", x1: X(avgO), x2: X(avgO), y1: m.t, y2: H - m.b }),
    s("line", { class: "avg", x1: m.l, x2: W - m.r, y1: Y(avgD), y2: Y(avgD) }),
    s("text", { x: (m.l + W - m.r) / 2, y: H - 6, "text-anchor": "middle" }, W < 600 ? "Adjusted offense →" : "Adjusted offense (points scored per 100 possessions) →"),
    s("text", { x: 14, y: (m.t + H - m.b) / 2, transform: `rotate(-90 14 ${(m.t + H - m.b) / 2})`, "text-anchor": "middle" },
      W < 600 ? "Adjusted defense, better ↑" : "Adjusted defense (points allowed) — better ↑"));
  const ctx = teams.filter((t) => !hi.has(t.id)), on = teams.filter((t) => hi.has(t.id));
  for (const t of ctx) svg.append(s("circle", { class: "ctx", cx: X(t.adj_o), cy: Y(t.adj_d), r: 3 }));
  for (const t of on) svg.append(s("circle", { class: "hi", cx: X(t.adj_o), cy: Y(t.adj_d), r: 5 }));
  // Direct labels for the top 6 highlighted teams only.
  for (const t of on.slice().sort((a, b) => a.rank - b.rank).slice(0, W < 600 ? 3 : 6)) {
    const left = X(t.adj_o) > W - m.r - 120;          // near the right edge: label on the left side
    svg.append(s("text", { class: "lbl", x: X(t.adj_o) + (left ? -9 : 9), y: Y(t.adj_d) + 4,
      "text-anchor": left ? "end" : "start" }, t.team));
  }
  const ring = s("circle", { class: "ring", r: 8, visibility: "hidden" });
  svg.append(ring);
  const pts = (on.length ? on : teams).map((t) => ({ t, x: X(t.adj_o), y: Y(t.adj_d) }));
  let cur = null;
  svg.addEventListener("pointermove", (e) => {
    const p = new DOMPoint(e.clientX, e.clientY).matrixTransform(svg.getScreenCTM().inverse());
    let best = null, bd = 24 * 24 * (W / svg.clientWidth) ** 2;
    for (const q of pts) { const d = (q.x - p.x) ** 2 + (q.y - p.y) ** 2; if (d < bd) { bd = d; best = q; } }
    cur = best;
    if (!best) { ring.setAttribute("visibility", "hidden"); svg.style.cursor = ""; return hideTip(); }
    ring.setAttribute("cx", best.x); ring.setAttribute("cy", best.y); ring.setAttribute("visibility", "visible");
    svg.style.cursor = "pointer";
    const t = best.t;
    showTip(e, [h("div", null, h("b", null, `#${t.rank} ${t.team}`)), h("div", { class: "k" }, `${confName(t.conf)} · ${t.record}`),
      h("div", null, h("b", null, signed(t.adj_em, 1)), h("span", { class: "k" }, " AdjEM")),
      h("div", null, `${t.adj_o.toFixed(1)} `, h("span", { class: "k" }, `AdjO (${t.adj_o_rank})`), ` · ${t.adj_d.toFixed(1)} `,
        h("span", { class: "k" }, `AdjD (${t.adj_d_rank})`))]);
  });
  svg.addEventListener("pointerleave", () => { ring.setAttribute("visibility", "hidden"); hideTip(); });
  svg.addEventListener("click", () => { if (cur) location.hash = `#/team/${cur.t.id}`; });
  box.replaceChildren(svg);
}

// ---------- games ----------
function gameRow(g, opts = {}) {
  const p = g.projection;
  const missingText = (list) => [["out", "Out"], ["doubtful", "Doubtful"], ["questionable", "Questionable"], ["missed last", "Missed last game"]]
    .map(([st, label]) => [label, list.filter((x) => x.status === st).map((x) => x.name + (x.note ? ` (${x.note})` : ""))])
    .filter(([, names]) => names.length).map(([label, names]) => `${label}: ${names.join(", ")}`).join(" · ");
  const sideLine = (name, id, rank, list) => h("div", null,
    rank ? h("span", { class: "r" }, rank) : "", teamLink(id, name),
    list && list.length ? h("span", { class: "note" }, "  " + missingText(list)) : "");
  const where = g.neutral_site ? "Neutral site" : `at ${g.home_team}`;
  let proj = h("div", { class: "proj muted" }, "No projection");
  let wp = "";
  if (p) {
    const homeFav = p.home_win >= 0.5;
    const fav = homeFav ? g.home_team : g.away_team, prob = homeFav ? p.home_win : 1 - p.home_win;
    proj = h("div", { class: "proj" },
      h("div", null, `${g.away_team} ${p.away_pts.toFixed(0)}, ${g.home_team} ${p.home_pts.toFixed(0)}`),
      h("div", { class: "muted" }, `${fav} by ${Math.abs(p.margin).toFixed(1)} · total ${p.total.toFixed(0)}`));
    const o = g.odds;
    if (o) {
      const bits = [favSpread(o, g.home_team, g.away_team), o.total != null ? `O/U ${pts(o.total)}` : null,
        o.home_win != null ? `${o.home_win >= 0.5 ? g.home_team : g.away_team} ${pct(Math.max(o.home_win, 1 - o.home_win))}` : null];
      proj.append(h("div", { class: "line" }, h("span", { class: "k" }, "Pinnacle "), bits.filter(Boolean).join(" · ")));
    }
    wp = h("div", null, h("div", null, h("b", null, pct(prob)), " ", h("span", { class: "muted" }, fav)),
      h("div", { class: "wp", role: "img", "aria-label": `${fav} win probability ${pct(prob)}` },
        h("span", { style: `width:${(prob * 100).toFixed(1)}%` })));
  }
  return h("div", { class: "game" },
    h("div", { class: "when" }, opts.date ? h("div", null, g.date_et.replace(/, \d{4}$/, "")) : "", g.time_et),
    h("div", { class: "teams" },
      sideLine(g.away_team, g.away_id, g.away_rank, g.away_out),
      sideLine(g.home_team, g.home_id, g.home_rank, g.home_out),
      h("div", { class: "venue" }, [where, g.venue, [g.city, g.state].filter(Boolean).join(", ")].filter(Boolean).join(" · "),
        g.tournament ? ` · ${g.tournament}` : "")),
    proj, h("div", null, wp, p ? h("a", { class: "small", href: `#/matchup/${g.away_id}/${g.home_id}/${g.neutral_site ? "n" : "b"}` }, "Breakdown") : ""));
}

// Upcoming / Past games switch, on both pages. Past games need recaps, which are men's only.
function gamesSwitch(past) {
  if (WOMEN()) return "";
  return h("div", { class: "seg" },
    h("a", { href: "#/games", class: past ? "" : "on", "aria-current": past ? null : "page" }, "Upcoming"),
    h("a", { href: "#/recaps", class: past ? "on" : "", "aria-current": past ? "page" : null }, "Past games"));
}

function renderGames() {
  const chk = h("label", { class: "chk" }, h("input", { type: "checkbox", checked: state.gamesPower,
    onchange: (e) => { state.gamesPower = e.target.checked; renderGames(); } }), "Power-conference teams only");
  const q = (state.gq || "").trim().toLowerCase();
  const games = DATA.games.filter((g) => (!state.gamesPower || g.power) &&
    (!q || g.home_team.toLowerCase().includes(q) || g.away_team.toLowerCase().includes(q)));
  const search = h("input", { type: "search", placeholder: "Find a team", "aria-label": "Find a team", value: state.gq || "" });
  search.addEventListener("input", (e) => {
    state.gq = e.target.value; renderGames();
    const el = app.querySelector('input[type="search"]'); el.focus(); el.setSelectionRange(el.value.length, el.value.length);
  });
  const byDay = new Map();
  for (const g of games) { if (!byDay.has(g.date_et)) byDay.set(g.date_et, []); byDay.get(g.date_et).push(g); }
  const sections = [...byDay].map(([day, gs]) => h("section", null, h("h2", null, day), gs.map((g) => gameRow(g))));
  app.replaceChildren(
    h("h1", null, "Upcoming games"), gamesSwitch(false),
    h("p", { class: "sub" }, `Next 7 days, projected at each game's venue. ${blendNote()} Home court is worth about ${DATA.hca_points} points.` +
      (linesTime() ? ` Pinnacle lines as of ${linesTime()}; Pinnacle posts most college lines on game day.` : "")),
    h("div", { class: "filters" }, search, chk),
    sections.length ? h("div", null, sections)
      : h("p", { class: "muted" }, q ? "No games for that team in the next 7 days." : "No games scheduled in the next 7 days."));
}

// ---------- availability ----------
function renderAvailability() {
  const chk = h("label", { class: "chk" }, h("input", { type: "checkbox", checked: state.availPower,
    onchange: (e) => { state.availPower = e.target.checked; renderAvailability(); } }), "Power conferences only");
  const rows = DATA.availability.filter((a) => !state.availPower || a.power)
    .sort((a, b) => (a.rank ?? 999) - (b.rank ?? 999) || b.minute_share - a.minute_share);
  const espn = DATA.espn_injuries;
  const heads = [["Team"], ["Player"], ["Status"], ["Missed", "Games missed in a row"], ["Min/g", "Minutes per game played"],
    ["Recent", "Minutes per game, last 3 games"], ["Min %", "Share of the team's available minutes this season"], ["Last played"]];
  app.replaceChildren(
    h("h1", null, "Player availability"),
    h("p", { class: "sub" }, "Rotation players (15+ minutes a game) who are missing from recent box scores or losing minutes. " +
      "Box scores don't say why a player sat."),
    h("div", { class: "filters" }, chk),
    DATA.notes && DATA.notes.length ? h("section", { class: "scroll" }, h("h2", null, "Injury notes"),
      h("table", null, h("thead", null, h("tr", null, ["Team", "Player", "Status", "Note", "Until"].map((c) => h("th", { class: "l", scope: "col" }, c)))),
        h("tbody", null, DATA.notes.map((x) => h("tr", null,
          h("td", { class: "l" }, teamLink(x.team_id, x.team)), h("td", { class: "l" }, x.player),
          h("td", { class: "l" }, x.status[0].toUpperCase() + x.status.slice(1)),
          h("td", { class: "l wrap" }, x.note || ""), h("td", { class: "l" }, x.until || "")))))) : "",
    h("section", { class: "scroll" }, DATA.notes && DATA.notes.length ? h("h2", null, "From box scores") : "", rows.length ? h("table", { class: "avail" },
      h("thead", null, h("tr", null, heads.map(([c, tip], i) => h("th", { class: i < 3 ? "l" : "", scope: "col", title: tip }, c)))),
      h("tbody", null, rows.map((a) => h("tr", null,
        h("td", { class: "l" }, a.rank ? h("span", { class: "rk" }, a.rank) : "", " ", teamLink(a.team_id, a.team)),
        h("td", { class: "l" }, a.name), h("td", { class: "l" }, statusEl(a.status)),
        h("td", null, a.missed || "–"), h("td", null, a.avg_min.toFixed(1)), h("td", null, a.recent_min.toFixed(1)),
        h("td", null, pct(a.minute_share)), h("td", null, a.last_played))))) : h("p", { class: "muted" }, "Nobody flagged.")),
    espn && espn.length ? h("section", { class: "scroll" }, h("h2", null, "ESPN injury report"),
      h("table", null, h("thead", null, h("tr", null, ["Team", "Player", "Status", "Note", "Date"].map((c) => h("th", { class: "l" }, c)))),
        h("tbody", null, espn.map((x) => h("tr", null, [x.team, x.player, x.status, x.detail, x.date]
          .map((v) => h("td", { class: "l wrap" }, v ?? ""))))))) : "");
}

// ---------- matchup ----------
const teamCache = new Map();
async function loadTeam(id) {
  if (!teamCache.has(id)) {
    const r = await fetch(`teams/${id}.json`, { cache: "no-cache" });
    if (!r.ok) throw new Error(`team ${id} not found`);
    teamCache.set(id, await r.json());
  }
  return teamCache.get(id);
}
function findTeamByName(q) {
  const n = q.trim().toLowerCase();
  if (!n) return null;
  return DATA.teams.find((t) => t.team.toLowerCase() === n)
    || DATA.teams.find((t) => t.team.toLowerCase().startsWith(n))
    || DATA.teams.find((t) => t.team.toLowerCase().includes(n)) || null;
}
const fmtRate = (x) => (x * 100).toFixed(1) + "%";
// Notes override box-score flags for the same player ("available" clears a flag).
const missingOf = (t) => t.rotation.filter((x) => x.note_status ? x.note_status !== "available" : x.status === "out" || x.status === "missed last");
const isOut = (x) => x.note_status ? x.note_status === "out" : x.status === "out";

// ---------- style (ESPN play-by-play) ----------
const STYLE_KEYS = ["secs", "trans", "rim", "mid", "three", "corner"];
const CLASH = 70;   // percentile gap between an offense's habit and what the defense allows
const styleVal = (x) => x ? `${x.value.toFixed(1)}${x.unit === "%" ? "%" : " s"}` : "—";
const pctBar = (x) => x ? [h("span", { class: "pnum" }, x.pctile),
  h("span", { class: "pbar", role: "img", "aria-label": `${x.pctile}th percentile` }, h("span", { style: `width:${x.pctile}%` }))] : "";
const STYLE_NOTE = "From ESPN play-by-play. Percentile 100 = the most in D1 (more is not better or worse). " +
  "Not adjusted for opponents. Shooting percentages by zone are left out: in tests they were mostly noise.";

function styleTable(st) {
  return h("table", { class: "profile" },
    h("thead", null, h("tr", null, h("th", { class: "l", scope: "col" }, "Share of shots / pace"),
      h("th", { scope: "col" }, "Offense"), h("th", { class: "l", scope: "col" }, "Pct"),
      h("th", { scope: "col" }, "Defense allows"), h("th", { class: "l", scope: "col" }, "Pct"))),
    h("tbody", null, STYLE_KEYS.map((k) => {
      const o = st.offense[k], d = st.defense[k], any = o || d;
      return any ? h("tr", null, h("td", { class: "l" }, any.label, h("div", { class: "muted small" }, `D1 ${styleVal({ ...any, value: any.d1 })}`)),
        h("td", null, styleVal(o)), h("td", { class: "l" }, pctBar(o)),
        h("td", null, styleVal(d)), h("td", { class: "l" }, pctBar(d))) : "";
    })));
}

// One side's offense against the other's defense, for each style number.
function styleMatchup(O, D) {
  if (!O.style || !D.style) return "";
  const rows = STYLE_KEYS.filter((k) => O.style.offense[k] && D.style.defense[k]).map((k) => {
    const o = O.style.offense[k], d = D.style.defense[k];
    const clash = Math.abs(o.pctile - d.pctile) >= CLASH;
    return h("tr", null, h("td", { class: "l" }, clash ? h("b", null, o.label) : o.label,
        h("div", { class: "muted small" }, `D1 ${styleVal({ ...o, value: o.d1 })}${clash ? " · clash" : ""}`)),
      h("td", null, styleVal(o), h("div", { class: "muted small" }, ord(o.pctile))),
      h("td", null, styleVal(d), h("div", { class: "muted small" }, ord(d.pctile))));
  });
  return h("div", { class: "scroll" }, h("h3", null, `${O.team} offense vs ${D.team} defense`),
    h("table", null, h("thead", null, h("tr", null, ["", `${O.team} does`, `${D.team} allows`]
      .map((c, i) => h("th", { class: i === 0 ? "l" : "", scope: "col" }, c)))), h("tbody", null, rows)));
}

// ---------- players ----------
const ord = (n) => n + (n % 100 >= 11 && n % 100 <= 13 ? "th" : ["th", "st", "nd", "rd"][n % 10] || "th");
const one = (x) => (x == null ? "—" : x.toFixed(1));
const statLine = (x) => [`${one(x.ppg)} pts`, `${one(x.rpg)} reb`, `${one(x.apg)} ast`,
  x.fg3a >= 1 ? `${one(x.fg3m)}/${one(x.fg3a)} 3P` : ""].filter(Boolean).join(" · ") + ` · ${one(x.mpg)} min`;
const standsOut = (x, min = 85) => x.specialties.filter((sp) => sp.pctile >= min).slice(0, 3)
  .map((sp) => `${sp.label} (${ord(sp.pctile)} pct): ${sp.text}`);

// Specialty -> the box-score stat that the opponent's allowed rate moves (players.PASS_THROUGH).
const ANGLES = {
  shooter: { stat: "fg3a", per: (x) => x.fg3a, unit: "three-point attempts", what: "three-point attempts per possession" },
  line: { stat: "fta", per: (x) => x.fta, unit: "free-throw attempts", what: "free throws per possession" },
  inside: { stat: "fg2a", per: (x) => x.fg2a, unit: "two-point attempts", what: "two-point attempts per possession" },
  playmaker: { stat: "ast", per: (x) => x.apg, unit: "assists", what: "assists per possession" },
  oreb: { stat: "oreb", per: (x) => x.orpg, unit: "offensive rebounds", what: "offensive rebounds (share of misses)" },
  dreb: { stat: "dreb", per: (x) => x.drpg, unit: "defensive rebounds", what: "defensive rebounds (share of its own misses)" },
  steals: { stat: "stl", per: (x) => x.spg, unit: "steals", what: "steals per possession" },
  blocks: { stat: "blk", per: (x) => x.bpg, unit: "blocks", what: "blocks (share of its twos)" },
};
const rankText = (r, n) => r <= n / 2 ? (r === 1 ? "the most" : `the ${ord(r)}-most`)
  : (r === n ? "the fewest" : `the ${ord(n - r + 1)}-fewest`);

// Each specialty of a player against what this opponent gives up. tilt = expected change in that stat.
function angles(x, opp, pace, M) {
  if (!opp.allowed) return [];
  return x.specialties.filter((sp) => ANGLES[sp.key] && sp.pctile >= 70).map((sp) => {
    const a = ANGLES[sp.key], al = opp.allowed[a.stat];
    const tilt = M.pass_through[a.stat] * (al.f - 1);
    const usual = a.per(x);
    return { sp, a, al, tilt, usual, expected: usual * pace * (1 + tilt), score: (sp.pctile / 100) * tilt };
  });
}
const angleText = (g, opp, M) => `${g.tilt < 0 ? "Harder matchup. " : ""}${g.sp.label} (${ord(g.sp.pctile)} pct): ${g.sp.text}. ` +
  `${opp.team} allows ${rankText(g.al.rank, M.n_teams)} ${g.a.what} in D1: about ${g.expected.toFixed(1)} ${g.a.unit} here.`;

// The go-to player plus up to three whose strength meets something this opponent gives up.
function playersToWatch(T, opp, poss, M) {
  const pace = T.avg_poss ? poss / T.avg_poss : 1;
  const ok = T.players.filter((x) => !isOut(T.rotation.find((r) => r.name === x.name) || {}));
  const picks = [];
  const add = (x, why) => { if (!picks.some((p) => p.x === x)) picks.push({ x, why }); };
  if (ok[0]) {
    const best = angles(ok[0], opp, pace, M).sort((u, v) => Math.abs(v.score) - Math.abs(u.score))[0];
    add(ok[0], ["Go-to player: top Game Score on the team (a one-number box-score rating).",
      best && Math.abs(best.tilt) >= 0.05 ? angleText(best, opp, M) : ""]);
  }
  const fits = ok.filter((x) => x.mpg >= 18)
    .flatMap((x) => angles(x, opp, pace, M).filter((g) => g.tilt >= 0.08 && g.sp.pctile >= 80).map((g) => ({ x, g })))
    .sort((u, v) => v.g.score - u.g.score);
  for (const { x, g } of fits) { if (picks.length >= 3) break; add(x, [angleText(g, opp, M)]); }
  for (const x of ok.filter((x) => x.mpg >= 18)) {           // fill to three with the next-best players
    if (picks.length >= 3) break;
    add(x, [standsOut(x)[0] || ""]);
  }
  const reg = ok.filter((x) => x.regression && !picks.some((p) => p.x === x) && x.mpg >= 20)
    .sort((u, v) => Math.abs(v.regression.gap) - Math.abs(u.regression.gap))[0];
  if (reg && picks.length < 4) add(reg, []);
  return picks.map(({ x, why }) => ({ x, why: why.filter(Boolean),
    pts: x.ppg * pace * (opp.adj_d / M.avg_eff), sd: x.pts_sd }));
}

function watchList(T, opp, poss, M) {
  const list = playersToWatch(T, opp, poss, M);
  if (!list.length) return h("p", { class: "muted" }, "No box scores yet.");
  return h("ul", { class: "players" }, list.map(({ x, why, pts: e, sd }) => h("li", null,
    h("div", null, h("b", null, x.name), h("span", { class: "muted" }, x.pos ? ` ${x.pos}` : ""),
      h("span", { class: "proj" }, ` · about ${Math.round(e)} pts`,
        sd ? h("span", { class: "muted" }, ` (usually ${Math.max(0, Math.round(e - sd))}–${Math.round(e + sd)})`) : "")),
    h("div", { class: "muted small" }, statLine(x)),
    why.map((w) => h("div", null, w)),
    regLine(x))));
}

const regLine = (x) => x.regression ? h("div", null, h("b", null, x.regression.label + ": "), x.regression.text) : "";
const LUCK_MIN = 2;   // points per game
const luckLine = (T) => T.luck && Math.abs(T.luck.lucky_pts) >= LUCK_MIN ? h("p", null,
  h("b", null, `${T.team} defense: opponents ${T.luck.lucky_pts > 0 ? "cold" : "hot"} from three. `),
  `Opponents have shot ${pct(T.luck.opp_fg3_pct)} from three against ${T.team} (D1 average ${pct(T.luck.d1_fg3_pct)}). ` +
  (WOMEN() ? `In women's games from 2022–23 to 2025–26 this did not carry over from Nov–Dec to Jan–Mar (correlation 0.00–0.07), so most of the `
            : `In 2024–25 and 2025–26 this barely carried over from Nov–Dec to Jan–Mar (correlation 0.08), so most of the `) +
  `${Math.abs(T.luck.lucky_pts).toFixed(1)} points a game it has ${T.luck.lucky_pts > 0 ? "saved" : "cost"} is likely to fade. ` +
  `What a defense controls shows up in how many threes it allows: that share carried over at ${WOMEN() ? "0.51–0.57" : "0.49–0.60"}.`) : "";

async function renderMatchup(aId, bId, venue) {
  const list = h("datalist", { id: "teamlist" }, DATA.teams.map((t) => h("option", { value: t.team })));
  const pick = (cur, label) => h("input", { type: "search", list: "teamlist", placeholder: label, "aria-label": label,
    value: cur ? DATA.teams.find((t) => t.id === cur)?.team || "" : "" });
  const inA = pick(aId, "First team"), inB = pick(bId, "Second team");
  const venueSel = h("select", { "aria-label": "Venue" });
  const go = (v) => {
    const a = findTeamByName(inA.value), b = findTeamByName(inB.value);
    if (a && b && a.id !== b.id) location.hash = `#/matchup/${a.id}/${b.id}${v ? "/" + v : ""}`;
  };
  inA.addEventListener("change", () => go()); inB.addEventListener("change", () => go());
  venueSel.addEventListener("change", (e) => go(e.target.value));
  const body = h("div");
  app.replaceChildren(h("h1", null, "Matchup"),
    h("p", { class: "sub" }, "Pick two teams. The projection uses the venue of their next scheduled game unless you choose one. " + blendNote()),
    h("div", { class: "filters" }, inA, h("span", { class: "muted" }, "vs"), inB, venueSel, list), body);
  if (!aId || !bId) { venueSel.hidden = true; body.append(h("p", { class: "muted" }, "Choose two teams to compare.")); return; }

  body.append(h("p", { class: "muted" }, "Loading…"));
  const [A, B] = await Promise.all([loadTeam(aId), loadTeam(bId)]);
  const M = DATA.model;
  const game = A.upcoming.find((g) => g.home_id === bId || g.away_id === bId);
  if (!venue) venue = !game ? "n" : game.neutral_site ? "n" : game.home_id === aId ? "a" : "b";
  for (const [v, l] of [["n", "Neutral site"], ["a", `At ${A.team}`], ["b", `At ${B.team}`]])
    venueSel.append(h("option", { value: v, selected: v === venue }, l));
  const siteA = venue === "a" ? 1 : venue === "b" ? -1 : 0;

  const p = Model.project(A, B, M, siteA);
  const missA = missingOf(A), missB = missingOf(B);
  const shiftA = Model.absenceShift(missA.filter(isOut), M);
  const shiftB = Model.absenceShift(missB.filter(isOut), M);
  const adj = shiftA || shiftB ? Model.project(A, B, M, siteA, shiftA, shiftB) : null;
  const line = (q) => {
    const fav = q.margin >= 0 ? A.team : B.team, prob = q.margin >= 0 ? q.winA : 1 - q.winA;
    return { fav, prob, text: `${fav} by ${Math.abs(q.margin).toFixed(1)}` };
  };
  const L = line(p);
  const gameLine = game ? `${game.date_et}, ${game.time_et}: ${[game.venue, [game.city, game.state].filter(Boolean).join(", ")].filter(Boolean).join(", ")}` +
    (game.neutral_site ? " (neutral site)" : "") : "No game between these teams is scheduled.";

  const sideSummary = (T) => h("div", null,
    h("h2", null, teamLink(T.id, T.team), h("span", { class: "rk" }, `#${T.rank}`)),
    h("p", { class: "muted" }, `${confName(T.conf)} · ${T.record} · AdjEM ${signed(T.adj_em, 1)} · ` +
      `O ${T.adj_o.toFixed(1)} (#${T.adj_o_rank}) · D ${T.adj_d.toFixed(1)} (#${T.adj_d_rank}) · Tempo ${T.adj_t.toFixed(1)}`),
    h("dl", { class: "sw" },
      T.profile.strengths.length ? [h("dt", null, "Strengths"), h("dd", null, T.profile.strengths.map((x) => `${x.label} (${x.side === "offense" ? "O" : "D"})`).join(", "))] : "",
      T.profile.weaknesses.length ? [h("dt", null, "Weaknesses"), h("dd", null, T.profile.weaknesses.map((x) => `${x.label} (${x.side === "offense" ? "O" : "D"})`).join(", "))] : ""));

  const rows = Model.headToHead(A.profile, B.profile, M.mus);
  const name = (id) => (id === A.id ? A.team : B.team);
  const edge = (r) => {
    if (r.style) return r.expected > r.d1_average ? "more than usual" : "less than usual";
    const lowerGood = r.key === "tov_pct" || r.key === "stl_rate" || r.key === "blk_rate";
    const gap = (r.expected - r.d1_average) * 100 * (lowerGood ? -1 : 1);   // + = good for the offense
    if (Math.abs(gap) < 0.5) return "Even";
    return `${name(gap > 0 ? r.offense_team_id : r.defense_team_id)} (${Math.abs(gap).toFixed(1)} pts vs avg)`;
  };
  const battleRow = (r) => h("tr", null,
    h("td", { class: "l" }, h("b", null, r.label), h("div", { class: "muted small" }, `${name(r.offense_team_id)} offense vs ${name(r.defense_team_id)} defense`)),
    h("td", null, r.off_pctile), h("td", null, r.def_pctile),
    h("td", null, fmtRate(r.expected), h("div", { class: "muted small" }, `D1 ${fmtRate(r.d1_average)}`)),
    h("td", { class: "l" }, r.style ? h("span", { class: "muted" }, r.verdict) : r.verdict),
    h("td", { class: "l" }, edge(r)));
  const head = h("thead", null, h("tr", null, ["Battle", "Off. pct", "Def. pct", "Expected", "Type", "Edge"]
    .map((c, i) => h("th", { class: i === 0 || i > 3 ? "l" : "", scope: "col" }, c))));
  const key = rows.filter((r) => !r.style).sort((x, y) => Model.leverage(y) - Model.leverage(x)).slice(0, 6);
  let linesBlock = "";
  if (game && game.odds) {
    const o = game.odds, aHome = game.home_id === aId;
    const q = Model.project(A, B, M, game.neutral_site ? 0 : aHome ? 1 : -1);       // at the real venue
    const home = aHome ? A.team : B.team, away = aHome ? B.team : A.team;
    const aPrice = (hp, ap) => `${A.team} ${price(aHome ? hp : ap)} · ${B.team} ${price(aHome ? ap : hp)}`;
    const winA = o.home_win == null ? null : aHome ? o.home_win : 1 - o.home_win;
    const favA = (x) => (x >= 0.5 ? `${A.team} ${pct(x)}` : `${B.team} ${pct(1 - x)}`);
    const r = (label, line, prices, model) => h("tr", null, h("th", { class: "l", scope: "row" }, label),
      h("td", { class: "l" }, line ?? "—", prices ? h("div", { class: "muted small" }, prices) : ""),
      h("td", { class: "l" }, model));
    linesBlock = h("section", { class: "scroll" }, h("h2", null, "Betting lines"),
      h("p", { class: "sub" }, `Pinnacle, as of ${linesTime()}. "Ours" is this site's projection at the scheduled venue. ` +
        "In 2025–26 tests the closing line was still more accurate (spread error 11.2 vs 11.4 points)."),
      h("table", { class: "lines" },
        h("thead", null, h("tr", null, ["", "Pinnacle", "Ours"].map((c) => h("th", { class: "l", scope: "col" }, c)))),
        h("tbody", null,
          r("Spread", favSpread(o, home, away), o.spread == null ? "" : aPrice(o.spread_home_price, o.spread_away_price),
            `${q.margin >= 0 ? A.team : B.team} by ${Math.abs(q.margin).toFixed(1)}`),
          r("Total", o.total == null ? null : pts(o.total),
            o.total == null ? "" : `Over ${price(o.over_price)} · Under ${price(o.under_price)}`, (q.ptsA + q.ptsB).toFixed(1)),
          r("Win chance", winA == null ? null : favA(winA), o.ml_home == null ? "" : aPrice(o.ml_home, o.ml_away), favA(q.winA)))));
  }
  const played = A.results.filter((g) => g.opp_id === bId);
  const meetings = played.length ? h("section", null, h("h2", null, "Already played this season"), played.map((g) => h("p", null,
    `${longDay(g.date)}: ${g.pts > g.opp_pts ? `${A.team} ${g.pts}, ${B.team} ${g.opp_pts}` : `${B.team} ${g.opp_pts}, ${A.team} ${g.pts}`}. `,
    g.recap ? h("a", { href: `#/recap/${g.recap}` }, "Read recap") : ""))) : "";
  const missingBlock = (T, list) => list.length ? h("p", null, h("b", null, T.team + ": "),
    list.map((x) => `${x.name} (${x.note_status ? x.note_status + (x.note ? ", " + x.note : "") : STATUS[x.status]?.label.toLowerCase() || x.status}, ${pct(x.minute_share)} of minutes)`).join("; ")) : "";

  body.replaceChildren(
    h("section", null,
      h("p", { class: "muted" }, gameLine),
      h("div", { class: "proj-head" }, `${A.team} ${p.ptsA.toFixed(0)}, ${B.team} ${p.ptsB.toFixed(0)}`),
      h("p", null, h("b", null, `${L.text} · ${pct(L.prob)} to win`),
        h("span", { class: "muted" }, ` · total ${(p.ptsA + p.ptsB).toFixed(0)} · ${p.poss.toFixed(0)} possessions`)),
      h("div", { class: "wp wide", role: "img", "aria-label": `${L.fav} win probability ${pct(L.prob)}` },
        h("span", { style: `width:${(L.prob * 100).toFixed(1)}%` })),
      adj ? h("p", null, `With players listed as out: `, h("b", null, `${line(adj).text} · ${pct(line(adj).prob)}`)) : ""),
    linesBlock, meetings,
    !(A.players || []).length && !(B.players || []).length
      ? (luckLine(A) || luckLine(B) ? h("section", null, h("h2", null, "Three-point luck"), luckLine(A), luckLine(B)) : "")
      : h("section", null, h("h2", null, "Players to watch"),
      h("p", { class: "sub" }, "Each team's go-to player, plus players whose strength meets something this opponent gives up. " +
        "Points scale the player's average for this game's pace and the opponent's defense. " +
        "Other expected numbers scale for what the opponent allows: in past games, 27–83% of that tilt showed up, depending on the stat."),
      h("div", { class: "grid2" },
        h("div", null, h("h3", null, A.team), watchList(A, B, p.poss, M)),
        h("div", null, h("h3", null, B.team), watchList(B, A, p.poss, M))),
      luckLine(A), luckLine(B)),
    A.style && B.style ? h("section", null, h("h2", null, "Style matchup"),
      h("p", { class: "sub" }, "How each offense likes to play against what the other defense usually allows. " +
        "Bold rows marked clash have a 70+ point percentile gap: one side will have to give. This describes style, not who wins. " + STYLE_NOTE),
      styleMatchup(A, B), styleMatchup(B, A)) : "",
    h("section", { class: "grid2" }, sideSummary(A), sideSummary(B)),
    h("section", { class: "scroll" }, h("h2", null, "Key battles"),
      h("p", { class: "sub" }, "Where one side's strength meets the other's weakness, or two strengths collide. " +
        "Expected is the model's rate for this game; percentiles are across D1 (100 = best for that side)."),
      h("table", { class: "battles" }, head, h("tbody", null, key.map(battleRow))),
      h("details", null, h("summary", null, "All battles"),
        h("table", null, head.cloneNode(true), h("tbody", null, rows.map(battleRow))))),
    missA.length || missB.length ? h("section", null, h("h2", null, "Missing players"),
      missingBlock(A, missA), missingBlock(B, missB)) : "",
  );
}

// ---------- bracket ----------
let BRACKET;
async function renderBracket() {
  if (BRACKET === undefined) {
    const r = await fetch("bracket.json", { cache: "no-cache" });
    BRACKET = r.ok ? await r.json() : null;
  }
  const B = BRACKET;
  if (!B) {
    app.replaceChildren(h("h1", null, "Bracket"), h("p", { class: "muted" }, "No bracket yet. It appears here once the field is set."));
    return;
  }
  const past = B.mode === "past";
  const LABEL = { R32: "R32", S16: "Sweet 16", E8: "Elite 8", F4: "Final 4", Final: "Final", Champ: "Champion" };
  const RESULT = ["Lost in R64", "Lost in R32", "Lost in Sweet 16", "Lost in Elite 8", "Lost in Final 4", "Lost in final", "Champion"];
  const sel = h("select", { "aria-label": "Region" }, h("option", { value: "" }, "All regions"),
    B.regions.map((r) => h("option", { value: r, selected: state.region === r }, r)));
  sel.addEventListener("change", (e) => { state.region = e.target.value; renderBracket(); });
  const shown = B.rounds.slice(1);                    // R64 is 100% for everyone but First Four teams
  const rows = B.teams.filter((t) => !state.region || t.region === state.region);
  const cell = (t, k) => {
    const p = t.odds[k];
    const reached = past && t.reached >= k;
    return h("td", { class: reached ? "hit" : "" }, p >= 0.995 ? ">99%" : p < 0.001 ? "–" : p < 0.01 ? "<1%" : pct(p));
  };
  app.replaceChildren(
    h("h1", null, past ? `${B.season} tournament: how the model saw it` : `${B.season} tournament`),
    h("p", { class: "sub" }, past
      ? `Chance to reach each round, from ratings through ${B.ratings_as_of} (the day before the tournament). ` +
        (B.line_ratings ? "Game odds average the stats model with ratings fitted to betting lines. " : "") +
        `Bold cells are rounds the team actually reached. ${B.champion ? B.champion + " won it." : ""} ` +
        `This season's bracket replaces this page after Selection Sunday.`
      : `Chance to reach each round, from ratings through ${B.ratings_as_of}. ` +
        (B.line_ratings ? "Game odds average the stats model with ratings fitted to betting lines. " : "") +
        `${B.sims.toLocaleString()} simulated tournaments.`),
    h("div", { class: "filters" }, sel),
    h("section", { class: "scroll" }, h("table", { class: "bracket" },
      h("thead", null, h("tr", null,
        h("th", { class: "l", scope: "col" }, "Seed"), h("th", { class: "l", scope: "col" }, "Team"),
        h("th", { class: "l", scope: "col" }, "Region"),
        shown.map((k) => h("th", { scope: "col" }, LABEL[k])),
        past ? h("th", { class: "l", scope: "col" }, "Result") : "")),
      h("tbody", null, rows.map((t) => h("tr", null,
        h("td", { class: "l" }, t.seed), h("td", { class: "l" }, h("span", { class: "rk" }, t.rank), " ",
          past ? t.team : teamLink(t.team_id, t.team)),
        h("td", { class: "l" }, t.region),
        shown.map((k) => cell(t, B.rounds.indexOf(k))),
        past ? h("td", { class: "l" }, t.reached < 0 ? "Lost in First Four" : RESULT[t.reached]) : ""))))),
  );
}

// ---------- AP poll projection ----------
async function fetchOptional(name) {
  const r = await fetch(name, { cache: "no-cache" });
  return r.ok ? r.json() : null;
}
let POLLS;
async function renderPolls() {
  if (POLLS === undefined) POLLS = await fetchOptional("polls.json");
  const P = POLLS;
  if (!P) {
    app.replaceChildren(h("h1", null, "AP poll"), h("p", { class: "muted" }, "No projection yet. It appears once this season's first AP poll is out."));
    return;
  }
  const due = P.due ? new Date(P.due + "T12:00:00Z")
    .toLocaleDateString([], { month: "short", day: "numeric" }) : "next week";
  const p = (x) => x >= 0.995 ? ">99%" : x < 0.005 ? "–" : x < 0.01 ? "<1%" : pct(x);
  const range = (t) => t.lo === t.hi ? `${t.lo}` : `${t.lo}–${t.hi > 40 ? "40+" : t.hi}`;
  const rows = P.teams.filter((t) => t.p25 >= 0.01 || t.ap);
  app.replaceChildren(
    h("h1", null, P.over ? `AP poll: last projection of the season, for ${due}` : `AP poll: projection for ${due}`),
    P.over ? h("p", null, "The weekly polls are over. The final poll, after the NCAA tournament, is not projected.") : "",
    h("p", { class: "sub" }, `Where each team should land in the next AP Top 25, starting from the week ${P.week} poll. ` +
      "Each game before the poll is simulated from this site's win probabilities; games already played count as played. " +
      "How voters react to wins, losses, upsets, and margins is learned from past seasons' polls. " +
      "The range covers 80% of simulations."),
    h("section", { class: "scroll" }, h("table", { class: "polls" },
      h("thead", null, h("tr", null,
        ["Projected", "Team", "AP now", "Our rank", "Range", "Top 25", "Top 10", "No. 1"].map((c, i) =>
          h("th", { class: i === 1 ? "l" : "", scope: "col" }, c)))),
      h("tbody", null, rows.map((t) => h("tr", null,
        h("td", null, t.p25 >= 0.5 ? Math.round(t.med) : "–"),
        h("td", { class: "l" }, teamLink(t.id, t.team)),
        h("td", null, t.ap || "–"), h("td", null, t.ours || "–"),
        h("td", null, range(t)), h("td", null, p(t.p25)), h("td", null, p(t.p10)), h("td", null, p(t.p1))))))),
    P.scored && P.scored.length ? h("section", { class: "scroll" }, h("h2", null, "How earlier projections did"),
      h("p", { class: "sub" }, "Each projection, scored when its poll came out."),
      h("table", null, h("thead", null, h("tr", null,
        ["Poll week", "Top 25 picked right", "Average rank miss", "Inside the range"].map((c) => h("th", { scope: "col" }, c)))),
        h("tbody", null, P.scored.slice().reverse().map((x) => h("tr", null,
          h("td", null, x.week), h("td", null, `${x.top25_hits} of 25`), h("td", null, x.rank_mae.toFixed(1)),
          h("td", null, pct(x.covered80))))))) : "",
  );
}

// ---------- model report ----------
function lineVerdict(v) {
  const by = `${Math.abs(v.gap).toFixed(2)} points (± ${(2 * v.gap_se).toFixed(2)})`;
  if (Math.abs(v.gap) < 2 * v.gap_se) return `Our margin miss and the line's differ by ${by}, too close to call.`;
  return v.gap > 0 ? `Our margins miss by ${by} more than the line's.` : `Our margins miss by ${by} less than the line's.`;
}

function atsRow(label, [w, l, push]) {
  const n = w + l, rate = n ? `${(100 * w / n).toFixed(1)}% ± ${(100 / Math.sqrt(n)).toFixed(1)}` : "–";
  return h("tr", null, h("td", { class: "l" }, label), h("td", null, w), h("td", null, l), h("td", null, push), h("td", null, rate));
}

function lineRows(v, when) {
  const row = (label, a, b) => h("tr", null, h("td", { class: "l" }, label + when), h("td", null, a), h("td", null, b));
  return [row("Margin RMSE", v.rmse.toFixed(2), v.line_rmse.toFixed(2)),
    v.total_rmse == null ? "" : row("Total RMSE", v.total_rmse.toFixed(2), v.line_total_rmse.toFixed(2)),
    row("Favorite won", pct(v.favorite_won), pct(v.line_favorite_won))];
}

let MODEL;
async function renderModel() {
  if (MODEL === undefined) MODEL = await fetchOptional("model.json");
  if (!MODEL) {
    app.replaceChildren(h("h1", null, "Model report"), h("p", { class: "muted" }, "No report yet."));
    return;
  }
  const R = MODEL.report, A = R.accuracy || {}, O = R.outside || {};
  const tile = (v, k) => h("div", { class: "tile" }, h("div", { class: "v" }, v), h("div", { class: "k" }, k));
  const all = A.all, recent = A.recent, net = O.net, ap = O.ap;
  const accRow = (label, x) => h("tr", null, h("td", { class: "l" }, label), h("td", null, x.games),
    h("td", null, pct(x.favorite_won)), h("td", null, x.rmse.toFixed(2)), h("td", null, x.log_loss.toFixed(3)));
  const err = (part) => part && part.error ? h("p", { class: "muted" }, `Not available this run (${part.error}).`) : "";
  app.replaceChildren(
    h("h1", null, "Model report"),
    h("p", { class: "sub" }, `How well the ratings are doing this season, checked with every update (${new Date(R.run_at)
      .toLocaleString([], { month: "short", day: "numeric", hour: "numeric", minute: "2-digit" })}). ` +
      (A.graded === "shown" ? "Every game gets the projection this site would have shown, using only the days before it."
        : "Every game is predicted from ratings fit only on the days before it.")),
    all ? h("div", { class: "stat-tiles" }, tile(pct(all.favorite_won), "Favorites won"),
      tile(all.rmse.toFixed(1), "Average margin miss (RMSE)"),
      net ? tile(net.spearman.toFixed(2), "Rank agreement with NET") : "",
      tile(`${R.checks.filter((c) => c.ok).length}/${R.checks.length}`, "Data checks passed")) : "",
    h("section", { class: "scroll" }, h("h2", null, "Accuracy so far"), err(A),
      all ? h("table", null, h("thead", null, h("tr", null, ["Games", "Count", "Favorite won", "Margin RMSE", "Log loss"]
        .map((c, i) => h("th", { class: i ? "" : "l", scope: "col" }, c)))),
        h("tbody", null, accRow(`${A.from} to ${A.to}`, all), recent ? accRow("Last 14 days", recent) : "")) : ""),
    A.vs_line ? h("section", { class: "scroll" }, h("h2", null, "Compared with the closing line"),
      h("p", { class: "sub" }, `${A.vs_line.games} games with a betting line. Lower misses are better. ` + lineVerdict(A.vs_line)),
      h("table", null, h("thead", null, h("tr", null, ["", "Ours", "Closing line"]
        .map((c, i) => h("th", { class: i ? "" : "l", scope: "col" }, c)))),
        h("tbody", null, lineRows(A.vs_line, ""), A.vs_line_recent ? lineRows(A.vs_line_recent, ", last 14 days") : ""))) : "",
    A.vs_line && A.vs_line.ats ? h("section", { class: "scroll" }, h("h2", null, "Against the spread"),
      h("p", { class: "sub" }, "How often the side our projection prefers beat the closing spread, in every game with a line. " +
        "At standard −110 odds, breaking even takes 52.4%."),
      h("table", null, h("thead", null, h("tr", null, ["Games", "Won", "Lost", "Push", "Win rate"]
        .map((c, i) => h("th", { class: i ? "" : "l", scope: "col" }, c)))),
        h("tbody", null, atsRow(`${A.from} to ${A.to}`, A.vs_line.ats),
          A.vs_line_recent ? atsRow("Last 14 days", A.vs_line_recent.ats) : "")),
      A.vs_line.repaired ? h("p", { class: "muted small" },
        `${A.vs_line.repaired} ${A.vs_line.repaired === 1 ? "game's spread was" : "games' spreads were"} stored with the teams swapped, and corrected here.`) : "") : "",
    A.calibration ? h("section", { class: "scroll" }, h("h2", null, "Win probabilities"),
      h("p", { class: "sub" }, "When the model gave the favorite a chance in each band, how often the favorite won."),
      h("table", null, h("thead", null, h("tr", null, ["Favorite's chance", "Games", "Predicted", "Won"]
        .map((c) => h("th", { scope: "col" }, c)))),
        h("tbody", null, A.calibration.map((c) => h("tr", null, h("td", null, c.bin),
          h("td", null, c.games), h("td", null, pct(c.predicted)), h("td", null, pct(c.actual))))))) : "",
    h("section", { class: "scroll" }, h("h2", null, "Compared with other rankings"), err(O),
      net ? h("p", null, `NCAA NET: rank correlation ${net.spearman.toFixed(3)} across ${net.matched} teams, ` +
        `${net.top25_overlap} of NET's top 25 are in ours. ` +
        (net.game_count_mismatches ? `${net.game_count_mismatches} teams have a different number of D1 games in NET than here.`
          : "Every team's D1 game count matches NET's.")) : "",
      ap ? h("p", null, `AP poll (week ${ap.week}): ${ap.top25_overlap} of the AP Top 25 are in our top 25; ` +
        `rank correlation among them ${ap.spearman.toFixed(2)}.`) : "",
      net && net.biggest_gaps.length ? h("table", null, h("thead", null, h("tr", null,
        ["Biggest differences", "NET", "Ours"].map((c, i) => h("th", { class: i ? "" : "l", scope: "col" }, c)))),
        h("tbody", null, net.biggest_gaps.map((g) => h("tr", null, h("td", { class: "l" }, g.team),
          h("td", null, g.net), h("td", null, g.ours))))) : ""),
    h("section", { class: "scroll" }, h("h2", null, "Data checks"),
      h("table", null, h("tbody", null, R.checks.map((c) => h("tr", null,
        h("td", { class: "l" }, c.check), h("td", null, c.value == null ? "–" : String(c.value)),
        h("td", null, c.ok ? "OK" : "Check")))))),
    MODEL.history.length > 1 ? h("section", { class: "scroll" }, h("h2", null, "Trend"),
      h("table", null, h("thead", null, h("tr", null, ["Date", "Margin RMSE", "Last 14 days", ...(A.vs_line ? ["Behind line"] : []), "NET agreement", "Checks failing"]
        .map((c) => h("th", { scope: "col" }, c)))),
        h("tbody", null, MODEL.history.slice(-14).reverse().map((x) => h("tr", null, h("td", null, x.date + (x.stats_only ? "*" : "")),
          h("td", null, x.rmse == null ? "–" : x.rmse.toFixed(2)), h("td", null, x.recent_rmse == null ? "–" : x.recent_rmse.toFixed(2)),
          A.vs_line ? h("td", null, x.gap == null ? "–" : signed(x.gap, 2)) : "",
          h("td", null, x.net_spearman == null ? "–" : x.net_spearman.toFixed(3)), h("td", null, x.checks_failed))))),
      MODEL.history.slice(-14).some((x) => x.stats_only)
        ? h("p", { class: "muted small" }, "* Scored the stats model alone. Later rows score the projection shown on the site.") : "") : "",
  );
}

// ---------- Kalshi futures ----------
let FUTURES;
const cents = (x) => x == null ? "–" : `${Math.round(x * 100)}¢`;
const chance = (p) => p > 0 && p < 0.01 ? "<1%" : p < 1 && p > 0.99 ? ">99%" : pct(p);
const money = (x) => (x < 0 ? "−" : "") + "$" + Math.abs(x).toFixed(2);

function futuresRecord(E) {
  const names = [["live", "Live"], ["ahead", "Later polls"], ["replay", "Replay"], ["replay_ahead", "Later polls, replay"]].filter(([k]) => E[k]);
  if (!names.length) return h("p", null, "No contract has been scored yet.");
  const se = (a) => a.gap_se == null || Math.abs(a.gap) < 2 * a.gap_se ? "No clear difference" : a.gap < 0 ? "Ours" : "Kalshi";
  const rows = names.flatMap(([k, name]) => [["All", { accuracy: E[k].all, bets: E[k].bets }], ...(k.endsWith("ahead") ? [] : Object.entries(E[k].by_kind))]
    .map(([kind, x]) => { const a = x.accuracy, b = x.bets; return h("tr", null,
      h("td", { class: "l" }, `${name}: ${kind === "All" ? "all" : kind}`),
      h("td", null, a ? a.contracts : 0), h("td", null, a ? a.brier.toFixed(3) : "–"),
      h("td", null, a ? a.market_brier.toFixed(3) : "–"), h("td", { class: "l" }, a ? se(a) : "–"),
      h("td", null, b ? `${b.settled} (${b.open} open)` : 0),
      h("td", null, b && b.settled ? money(b.expected_profit) : "–"),
      h("td", null, b && b.settled ? money(b.profit) : "–")); }));
  return h("div", { class: "scroll" }, h("table", { class: "futures-record" }, h("thead", null, h("tr", null,
    ["", "Contracts", "Our miss", "Kalshi's miss", "Closer", "Paper bets", "Expected profit", "Actual profit"]
      .map((c, i) => h("th", { class: i === 0 || i === 4 ? "l" : "", scope: "col" }, c)))), h("tbody", null, rows)));
}

function futuresVerdict(E) {
  const b = ["live", "replay"].map((k) => E[k] && E[k].bets).filter((x) => x && x.settled);
  if (!b.length) return "No paper bet has settled yet, so treat every value below as unproven.";
  const sum = (k) => b.reduce((t, x) => t + x[k], 0), n = sum("settled"), got = sum("profit"), want = sum("expected_profit");
  const sd = Math.sqrt(b.reduce((t, x) => t + (x.profit_se || 0) ** 2, 0));
  return `So far ${n} paper bets were expected to make ${money(want)} and made ${money(got)}. ` +
    (n >= 100 && got > 2 * sd ? "That is more than luck usually explains." : "That does not show the model can beat Kalshi's prices, so treat every value below as unproven.");
}

const pollDay = (m) => new Date(m.date + "T12:00Z").toLocaleDateString([], { month: "short", day: "numeric" });

// How long before our prices the contract last traded. Old or none: the price is only an offer.
function lastTrade(t) {
  if (!t.traded) return "Never";
  if (!t.last_at) return "–";
  const at = new Date(t.last_at), hrs = Math.max(0, (new Date(FUTURES.quoted_at) - at) / 36e5);
  const ago = hrs < 1 ? "under 1h" : hrs < 48 ? `${Math.round(hrs)}h` : `${Math.round(hrs / 24)}d`;
  return h("span", { title: at.toLocaleString([], { month: "short", day: "numeric", hour: "numeric", minute: "2-digit" }) }, `${cents(t.last_price)}, ${ago} before`);
}

function futuresTable(rows, withMarket) {
  const head = ["Team", ...(withMarket ? ["Market"] : []), "Our chance", "Range", "Yes bid / ask", "Last Yes trade", "Better side", "Value"];
  return h("div", { class: "scroll" }, h("table", { class: "futures" + (withMarket ? " all" : "") },
    h("thead", null, h("tr", null, head.map((c, i) => h("th", { class: i === 0 || (withMarket && i === 1) ? "l" : c === "Last Yes trade" ? "last" : "", scope: "col" }, c)))),
    h("tbody", null, rows.flatMap(({ t, m }) => [h("tr", { class: withMarket && t.why ? "has-why" : "" }, h("td", { class: "l" }, teamLink(t.id, t.team)),
      withMarket ? h("td", { class: "l" }, m.ahead ? `${m.label}, ${pollDay(m)}` : m.label) : "", h("td", null, h("b", null, chance(t.p))),
      h("td", { class: "muted" }, chance(t.lo) === chance(t.hi) ? chance(t.lo) : `${chance(t.lo)}–${chance(t.hi)}`),
      h("td", null, `${cents(t.bid)} / ${cents(t.ask)}`), h("td", { class: "muted last" }, lastTrade(t)),
      h("td", null, t.edge > 0 ? `${t.side} at ${cents(t.price)}` : "–", h("span", { class: "last-small" }, "Last Yes: ", lastTrade(t))),
      h("td", { class: t.value ? "up" : "muted" }, t.edge == null ? "–" : t.value ? h("b", null, signed(t.edge * 100, 1) + "¢") : signed(t.edge * 100, 1) + "¢")),
      ...(withMarket && t.why ? [h("tr", { class: "why" }, h("td", { colspan: head.length }, t.why))] : [])]))));
}

async function renderFutures() {
  if (FUTURES === undefined) FUTURES = await fetchOptional("futures.json");
  if (!FUTURES) {
    app.replaceChildren(h("h1", null, "Kalshi futures"), h("p", { class: "muted" }, "No prices stored yet. They appear after the next update."));
    return;
  }
  const F = FUTURES, M = F.markets, values = (list) => list.flatMap((m) => m.teams.filter((t) => t.value).map((t) => ({ t, m })))
    .sort((a, b) => b.t.edge - a.t.edge), best = values(M.filter((m) => !m.ahead)), far = M.filter((m) => m.ahead), farBest = values(far);
  const box = h("div");
  const show = (key) => { const m = M.find((x) => x.key === key); box.replaceChildren(futuresTable(m.teams.map((t) => ({ t, m })), false)); };
  const pick = h("select", { "aria-label": "Market", onchange: (e) => show(e.target.value) },
    M.map((m) => h("option", { value: m.key }, m.label + (m.date ? `, ${pollDay(m)} poll` : "") + (m.ahead ? " (unproven)" : ""))));
  const when = F.quoted_at && new Date(F.quoted_at).toLocaleString([], { month: "short", day: "numeric", hour: "numeric", minute: "2-digit" });
  app.replaceChildren(h("h1", null, "Kalshi futures"),
    h("p", { class: "sub" }, "Our chance next to Kalshi's price. " + (when ? `Prices from ${when}; check the current price before relying on a value. Last trade: the Yes price someone last paid, and how long before our prices that was. If it is old or never, the bid and ask are only offers.` : "No open prices stored.")),
    h("section", null, h("h2", null, "How it has done"), h("p", { class: "sub" }, futuresVerdict(F.evals)), futuresRecord(F.evals),
      F.evals.replay ? h("p", { class: "muted small" }, "Replay rows are rebuilt with the current model, which was changed on Dec 25, 2026 after seeing prices for the next poll. They are not a fair test; the live rows are.") : "",
      h("details", null, h("summary", null, "How this is scored"), h("p", { class: "muted small" },
        "Live rows use prices and chances saved before the result. Replay rows use past Kalshi prices, with our model rebuilt from data before each price. " +
        "A miss is the average squared gap between the chance and the result (Brier score; lower is better). " +
        `A paper bet buys one $1 contract the first time its value reaches ${cents(F.min_edge)}, at the asking price plus the fee.`))),
    M.length ? h("section", null, h("h2", null, "Largest values"),
      h("p", { class: "sub" }, `Expected profit per $1 contract after Kalshi's fee, if our chance is right. Listed when it is at least ${cents(F.min_edge)} and stays above zero across our whole range. Doubt the largest ones most: check for news our model does not see, such as an injury. Values in one market often win or lose together. Past counts look only at rank, results and whether a team beat a ranked one; our chance also uses votes and how strong each opponent was, so the two can differ.`),
      best.length ? futuresTable(best.slice(0, 15), true) : h("p", null, "No contract qualifies at these prices.")) : "",
    far.length ? h("section", { class: "later-polls" }, h("h2", null, "AP polls 2 to 4 weeks out (unproven)"),
      h("p", { class: "sub" }, "New on Dec 25, 2026. In five past seasons these chances were closer than going by current rank alone. Against Kalshi's past prices for six polls this season, nearly all for exact-rank contracts, they were about even. Top 5 and top 10 contracts this far out had no prices to test until mid-December, so they have not been shown to beat the market. Few of these contracts trade, so a price may be old or hard to get. Listed when both of our methods find value. The final poll in April is not priced."),
      farBest.length ? futuresTable(farBest.slice(0, 15), true) : h("p", null, "No contract qualifies at these prices.")) : "",
    M.length ? h("section", null, h("h2", null, "All markets"), h("div", { class: "filters" }, pick), box,
      h("p", { class: "muted small" }, "Range, conferences: the lowest and highest chance when team strength comes from our stats ratings, betting-line ratings, both, or CollegeBasketballData's ratings. " +
        "Range, next AP poll: where 90% of our chances fall when the model is refit 40 times on reshuffled past polls. It does not cover news or voters acting in a new way. Range, later polls: our two methods. A dash means neither side has value.")) : "");
  if (M.length) show(M[0].key);
}

// The women's page: national title and conference tournaments (women_futures.py).
function womenFuturesTable(rows, withMarket) {
  const usd = (x) => x >= 1 ? "$" + Math.round(x).toLocaleString() : x > 0 ? "<$1" : "$0";
  const cent = (x) => x == null ? "–" : `${+(x * 100).toFixed(1)}¢`;            // title prices move in tenths of a cent
  const head = [["Team", "l"], ...(withMarket ? [["Market", "l"]] : []), ["Our chance"], ["Range", "wide"], ["Yes bid / ask", "wide"],
    ["Better side"], ["For sale"], ["Traded", "wide"], ["Value"]];
  const note = (t) => [withMarket ? t.why : "", t.warn ? h("b", null, t.warn) : "",
    t.skip === "size" ? "Held back: almost nothing is for sale at this price." : t.skip === "player" ? "Held back until our ratings catch up with that." : "",
    t.rivals.length && (t.value || t.skip) ? `This also leans on a rival missing a regular: ${t.rivals.join(", ")}.` : ""].filter(Boolean);
  return h("div", { class: "scroll" }, h("table", { class: "wfutures" },
    h("thead", null, h("tr", null, head.map(([c, k]) => h("th", { class: k || "", scope: "col" }, c)))),
    h("tbody", null, rows.flatMap(({ t, m }) => { const n = note(t); return [h("tr", { class: n.length ? "has-why" : "" },
      h("td", { class: "l" }, teamLink(t.id, t.team)), withMarket ? h("td", { class: "l" }, m.label) : "",
      h("td", null, h("b", null, chance(t.p))),
      h("td", { class: "wide muted" }, chance(t.lo) === chance(t.hi) ? chance(t.lo) : `${chance(t.lo)}–${chance(t.hi)}`),
      h("td", { class: "wide" }, `${cent(t.bid)} / ${cent(t.ask)}`),
      h("td", { class: "side" }, t.edge > 0 ? `${t.side} at ${cent(t.price)}` : "–"), h("td", null, t.edge > 0 ? usd(t.size) : "–"),
      h("td", { class: "wide" }, Math.round(t.volume).toLocaleString()),
      h("td", { class: t.value ? "up" : "muted" }, t.edge == null ? "–" : h(t.value ? "b" : "span", null, signed(t.edge * 100, 1) + "¢"))),
      ...(n.length ? [h("tr", { class: "why" }, h("td", { colspan: head.length }, n.flatMap((x, i) => i ? [" ", x] : [x])))] : [])]; }))));
}

async function renderWomenFutures() {
  if (FUTURES === undefined) FUTURES = await fetchOptional("futures.json");
  if (!FUTURES) {
    app.replaceChildren(h("h1", null, "Kalshi futures"), h("p", { class: "muted" }, "No prices stored yet. They appear after the next update."));
    return;
  }
  const F = FUTURES, M = F.markets, all = M.flatMap((m) => m.teams.map((t) => ({ t, m }))).sort((a, b) => b.t.edge - a.t.edge);
  const best = all.filter((x) => x.t.value), held = all.filter((x) => x.t.skip);
  const when = new Date(F.quoted_at).toLocaleString([], { month: "short", day: "numeric", hour: "numeric", minute: "2-digit" });
  const box = h("div");
  const show = (key) => { const m = M.find((x) => x.key === key); box.replaceChildren(
    h("p", { class: "sub" }, `${m.volume.toLocaleString()} contracts traded so far.` + (m.thin ? " Thinly traded: a small order can move these prices." : "")),
    womenFuturesTable(m.teams.map((t) => ({ t, m })), false)); };
  const pick = h("select", { "aria-label": "Market", onchange: (e) => show(e.target.value) }, M.map((m) => h("option", { value: m.key }, m.label)));
  app.replaceChildren(h("h1", null, "Kalshi futures"),
    h("p", { class: "sub" }, `Our chance next to Kalshi's price. Prices from ${when}; check the current price before relying on a value.`),
    h("section", null, h("h2", null, "How it has done"), h("p", { class: "sub" }, futuresVerdict(F.evals)), futuresRecord(F.evals)),
    M.length ? h("section", null, h("h2", null, "Largest values"),
      h("p", { class: "sub" }, `Expected profit per $1 contract after Kalshi's fee, if our chance is right. Listed when it is at least ${cents(F.min_edge)}, stays above zero across our range, and at least $${F.min_size} is for sale. Values in one market often win or lose together.`),
      best.length ? womenFuturesTable(best, true) : h("p", null, "No contract qualifies at these prices.")) : "",
    held.length ? h("section", null, h("h2", null, "Held back"),
      h("p", { class: "sub" }, "The price looks good against our chance, but the note says why not to trust it."), womenFuturesTable(held, true)) : "",
    M.length ? h("section", null, h("h2", null, "All markets"), h("div", { class: "filters" }, pick), box,
      h("p", { class: "muted small" }, "For sale: what it costs to buy everything offered at that price. Traded: contracts so far. " +
        "Range: the lowest and highest chance when our ratings start from who is playing this season, from last season's team, or from nothing. " +
        `Missing players come from box scores through ${F.players_through || "no date yet"}. We do not see injury reports, or freshmen before they play.`)) : "");
  if (M.length) show(M[0].key);
}

// ---------- team ----------
async function renderTeam(id) {
  app.replaceChildren(h("p", { class: "muted" }, "Loading…"));
  const r = await fetch(`teams/${id}.json`, { cache: "no-cache" });
  if (!r.ok) { app.replaceChildren(h("p", { class: "muted" }, "Team not found.")); return; }
  const t = await r.json(), p = t.profile;
  const tile = (v, k) => h("div", { class: "tile" }, h("div", { class: "v" }, v), h("div", { class: "k" }, k));
  const rk = (x) => h("span", { class: "rk" }, x);
  const rkT = (x) => x == null ? "" : h("span", { class: "rk" }, `#${x}`);

  const trendBox = h("div", { class: "chart" });
  const bar = (x) => x ? h("td", null, h("span", { class: "pnum" }, x.pctile),
      h("span", { class: "pbar", role: "img", "aria-label": `${x.pctile}th percentile` }, h("span", { style: `width:${x.pctile}%` })))
    : h("td", null, "");
  const listBy = (items) => ["offense", "defense"].map((side) => [side, items.filter((x) => x.side === side).map((x) => x.label)])
    .filter(([, l]) => l.length).map(([side, l]) => `${side === "offense" ? "Offense" : "Defense"}: ${l.join(", ")}`).join(". ");
  const summary = h("dl", { class: "sw" },
    p.strengths.length ? [h("dt", null, "Strengths"), h("dd", null, listBy(p.strengths))] : "",
    p.weaknesses.length ? [h("dt", null, "Weaknesses"), h("dd", null, listBy(p.weaknesses))] : "");
  const rate = (x) => h("td", null, x && x.raw != null ? (x.raw * 100).toFixed(1) + "%" : "");
  const keys = [...new Set(p.stats.map((x) => x.key))];
  const find = (k, side) => p.stats.find((x) => x.key === k && x.side === side);
  const profileTable = h("table", { class: "profile" },
    h("thead", null, h("tr", null, h("th", { class: "l", scope: "col" }, "Stat"),
      h("th", { scope: "col" }, "Offense"), h("th", { class: "l", scope: "col" }, "Percentile"),
      h("th", { scope: "col" }, "Defense"), h("th", { class: "l", scope: "col" }, "Percentile"))),
    h("tbody", null, keys.map((k) => {
      const o = find(k, "offense"), d = find(k, "defense");
      return h("tr", null, h("td", { class: "l" }, (o || d).label), rate(o), bar(o), rate(d), bar(d));
    })));

  const rot = t.rotation.length ? h("table", { class: "rotation" },
    h("thead", null, h("tr", null, ["Player", "Pos", "GP", "GS", "Min", "Pts", "Min %", "Last", "Status"]
      .map((c, i) => h("th", { class: i < 2 || i === 8 ? "l" : "", scope: "col" }, c)))),
    h("tbody", null, t.rotation.map((x) => h("tr", null,
      h("td", { class: "l" }, x.name), h("td", { class: "l" }, x.pos || ""), h("td", null, `${x.gp}/${x.team_games}`),
      h("td", null, x.gs), h("td", null, x.mpg.toFixed(1)), h("td", null, x.ppg.toFixed(1)), h("td", null, pct(x.minute_share)),
      h("td", null, x.last_played.slice(5)), h("td", { class: "l" }, statusEl(x.status)))))) : h("p", { class: "muted" }, "No box scores yet.");

  const ready = (t.players || []).filter((x) => !isOut(t.rotation.find((r) => r.name === x.name) || {}));
  const watch = ready.slice(0, 3);
  const regress = ready.filter((x) => x.regression && !watch.includes(x)).sort((a, b) => b.mpg - a.mpg).slice(0, 4);
  const playerItem = (x, extra) => h("li", null,
    h("div", null, h("b", null, x.name), h("span", { class: "muted" }, x.pos ? ` ${x.pos}` : ""),
      x.status ? [" ", statusEl(x.status)] : ""),
    h("div", { class: "muted small" }, statLine(x)), extra);
  const watchBlock = watch.length ? h("section", null, h("h2", null, "Players to watch"),
    h("ul", { class: "players" }, watch.map((x) => playerItem(x, [standsOut(x)[0] ? h("div", null, standsOut(x)[0]) : "", regLine(x)])))) : "";
  const regBlock = regress.length || luckLine(t) ? h("section", null, h("h2", null, "Regression watch"),
    regress.length ? h("p", { class: "sub" }, "Three-point shooting far from last season's (60+ attempts last season). " +
      "The best guess blends both seasons with the D1 average; in tests it beat assuming either season. " +
      "Early samples are small: any one player can keep a hot start or stay cold.") : "",
    luckLine(t), regress.length ? h("ul", { class: "players" }, regress.map((x) => playerItem(x, regLine(x)))) : "") : "";

  const upcoming = t.upcoming.length ? h("table", null, h("tbody", null, t.upcoming.map((g) => {
    const home = g.home_id === t.id, p = g.projection;
    const oppId = home ? g.away_id : g.home_id, opp = home ? g.away_team : g.home_team, oppRank = home ? g.away_rank : g.home_rank;
    const win = p && (home ? p.home_win : 1 - p.home_win);
    const us = p && (home ? p.home_pts : p.away_pts), them = p && (home ? p.away_pts : p.home_pts);
    return h("tr", { title: [g.time_et, g.venue, g.neutral_site ? "neutral site" : ""].filter(Boolean).join(" · ") },
      h("td", { class: "l muted" }, g.date_et.replace(/^\w+ /, "").replace(/, \d{4}$/, "")),
      h("td", { class: "l wrap" }, g.neutral_site ? "vs " : home ? "" : "at ",
        oppRank ? rk(oppRank) : "", " ", oppRank ? teamLink(oppId, opp) : opp, g.neutral_site ? h("span", { class: "muted" }, " (N)") : ""),
      h("td", null, p ? `${us.toFixed(0)}–${them.toFixed(0)}` : ""),
      h("td", null, p ? h("b", null, pct(win)) : ""),
      h("td", { class: "muted", title: "Pinnacle spread" },
        g.odds && g.odds.spread != null ? (g.odds.spread === 0 ? "PK" : signed(home ? g.odds.spread : -g.odds.spread, Number.isInteger(g.odds.spread) ? 0 : 1)) : ""));
  }))) : h("p", { class: "muted" }, "No games scheduled.");

  const results = h("table", null, h("tbody", null, t.results.map((g) => {
    const won = g.pts > g.opp_pts;
    return h("tr", null, h("td", { class: "l muted" }, g.date.slice(5)),
      h("td", { class: "l wrap" }, g.site === "A" ? "at " : g.site === "N" ? "vs " : "", g.opp_rank ? rk(g.opp_rank) : "", " ",
        g.opp_rank ? teamLink(g.opp_id, g.opp) : g.opp),
      h("td", null, h("b", null, won ? "W" : "L"), ` `, `${g.pts}–${g.opp_pts}`),
      h("td", null, g.recap ? h("a", { href: `#/recap/${g.recap}` }, "Recap") : ""));
  })));

  app.replaceChildren(
    h("p", { class: "muted" }, h("a", { href: "#/" }, "← Ratings")),
    h("h1", null, t.team),
    h("p", { class: "sub" }, `${confName(t.conf)} · ${t.record} overall · ${p.record_vs_d1} vs D1 · ${p.vs_top50} vs top 50 · `,
      h("a", { href: `#/matchup/${t.id}` }, "Compare with another team")),
    h("div", { class: "stat-tiles" }, tile(`#${t.rank}`, "Rank"), tile(signed(t.adj_em, 1), "AdjEM"),
      tile(h("span", null, t.adj_o.toFixed(1), rkT(t.adj_o_rank)), "Offense"),
      tile(h("span", null, t.adj_d.toFixed(1), rkT(t.adj_d_rank)), "Defense"),
      tile(h("span", null, t.adj_t.toFixed(1), rkT(t.adj_t_rank)), "Tempo"),
      tile(h("span", null, t.sos == null ? "—" : signed(t.sos, 1), rkT(t.sos_rank)), "Schedule strength")),
    h("div", { class: "team-grid" },
      h("div", null,
        h("section", null, h("h2", null, "Profile"),
          h("p", { class: "sub" }, "D1 percentile, adjusted for opponents: 100 is best (for defense, best at stopping it). " +
            "The rate is the plain season number."),
          summary, h("div", { class: "scroll" }, profileTable)),
        t.style ? h("section", null, h("h2", null, "Shot profile and pace"),
          h("p", { class: "sub" }, `${t.style.games} games. ` + STYLE_NOTE), h("div", { class: "scroll" }, styleTable(t.style))) : "",
        watchBlock, regBlock,
        WOMEN() && !t.rotation.length ? "" : h("section", { class: "scroll" }, h("h2", null, "Rotation"), rot)),
      h("aside", null,
        h("section", null, h("h2", null, "Rating by week"), trendBox,
          h("details", null, h("summary", null, "Show as table"), h("table", null, h("tbody", null,
            t.history.map((x) => h("tr", null, h("td", { class: "l" }, x.as_of), h("td", null, signed(x.adj_em, 1)), h("td", null, `#${x.rank}`))))))),
        h("section", { class: "scroll" }, h("h2", null, "Next games"), upcoming),
        h("section", { class: "scroll" }, h("h2", null, "Results"), results))),
  );
  trend(trendBox, t.history);
}

function trend(box, hist) {
  if (hist.length < 2) { box.replaceChildren(h("p", { class: "muted" }, "Not enough weeks yet.")); return; }
  const W = Math.max(300, box.clientWidth || 520), H = 220, m = { l: 40, r: 14, t: 12, b: 28 };
  const ts = hist.map((x) => Date.parse(x.as_of)), ys = hist.map((x) => x.adj_em);
  const span = Math.max(...ys) - Math.min(...ys), pad = Math.max(2, span * 0.15);
  const y0 = Math.min(...ys) - pad, y1 = Math.max(...ys) + pad;
  const X = (v) => m.l + (v - ts[0]) / (ts[ts.length - 1] - ts[0]) * (W - m.l - m.r);
  const Y = (v) => m.t + (y1 - v) / (y1 - y0) * (H - m.t - m.b);
  const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "AdjEM by week; the table below lists every value." });
  for (const v of niceTicks(y0, y1, 4))
    svg.append(s("line", { class: v === 0 ? "avg" : "gridl", x1: m.l, x2: W - m.r, y1: Y(v), y2: Y(v) }),
      s("text", { x: m.l - 6, y: Y(v) + 4, "text-anchor": "end" }, v > 0 ? "+" + v : v));
  const fmt = (d) => new Date(d).toLocaleDateString([], { month: "short", day: "numeric", timeZone: "UTC" });
  svg.append(s("text", { x: X(ts[0]), y: H - 8, "text-anchor": "start" }, fmt(ts[0])),
    s("text", { x: X(ts[ts.length - 1]), y: H - 8, "text-anchor": "end" }, fmt(ts[ts.length - 1])));
  svg.append(s("path", { class: "line", d: hist.map((x, i) => `${i ? "L" : "M"}${X(ts[i])},${Y(x.adj_em)}`).join("") }));
  for (let i = 0; i < hist.length; i++) svg.append(s("circle", { class: "hi", cx: X(ts[i]), cy: Y(ys[i]), r: 4 }));
  const cross = s("line", { class: "cross", y1: m.t, y2: H - m.b, visibility: "hidden" });
  svg.append(cross);
  svg.addEventListener("pointermove", (e) => {
    const p = new DOMPoint(e.clientX, e.clientY).matrixTransform(svg.getScreenCTM().inverse());
    let i = 0;
    for (let j = 1; j < ts.length; j++) if (Math.abs(X(ts[j]) - p.x) < Math.abs(X(ts[i]) - p.x)) i = j;
    cross.setAttribute("x1", X(ts[i])); cross.setAttribute("x2", X(ts[i])); cross.setAttribute("visibility", "visible");
    showTip(e, [h("div", { class: "k" }, `Week of ${fmt(ts[i])}`),
      h("div", null, h("b", null, signed(hist[i].adj_em, 1)), h("span", { class: "k" }, " AdjEM · "), `#${hist[i].rank}`)]);
  });
  svg.addEventListener("pointerleave", () => { cross.setAttribute("visibility", "hidden"); hideTip(); });
  box.replaceChildren(svg);
}

// ---------- recaps ----------
const SIDES = ["away", "home"];          // teams[0] is the away team, teams[1] the home team
const longDay = (d) => new Date(d + "T12:00").toLocaleDateString([], { weekday: "long", month: "long", day: "numeric" });
const RECAP_MAX = 60;                    // rows shown when searching the whole season

async function renderRecaps() {
  const all = await fetchOptional("recaps.json");
  if (!location.hash.startsWith("#/recaps")) return;
  if (!all || !all.length) {
    app.replaceChildren(h("h1", null, "Past games"), gamesSwitch(true), h("p", { class: "muted" }, "No recaps yet. They appear the morning after a game."));
    return;
  }
  const days = [...new Set(all.map((g) => g.date))];
  if (!days.includes(state.rday)) state.rday = days[0];
  const list = h("div");
  const daySel = h("select", { "aria-label": "Day", onchange: (e) => { state.rday = e.target.value; draw(); } },
    days.map((d) => h("option", { value: d, selected: d === state.rday }, longDay(d))));
  const step = (by, label, text) => h("button", { type: "button", "aria-label": label, onclick: () => {
    state.rday = daySel.value = days[days.indexOf(state.rday) + by]; draw(); } }, text);
  const older = step(1, "Previous day", "←"), newer = step(-1, "Next day", "→");       // days run newest first
  const search = h("input", { type: "search", placeholder: "Find a team", "aria-label": "Find a team", value: state.rq || "",
    oninput: (e) => { state.rq = e.target.value; draw(); } });
  const chk = h("label", { class: "chk" }, h("input", { type: "checkbox", checked: state.recapPower !== false,
    onchange: (e) => { state.recapPower = e.target.checked; draw(); } }), "Power-conference teams only");
  function draw() {
    const q = (state.rq || "").trim().toLowerCase();
    daySel.disabled = !!q;                 // a search covers the whole season
    older.disabled = !!q || state.rday === days.at(-1);
    newer.disabled = !!q || state.rday === days[0];
    const exact = all.some((g) => g.teams.some((t) => t.name.toLowerCase() === q));     // "illinois" is not Northern Illinois
    const hit = (t) => exact ? t.name.toLowerCase() === q : t.name.toLowerCase().includes(q);
    const found = all.filter((g) => (q ? g.teams.some(hit) : g.date === state.rday) &&
      (q || state.recapPower === false || g.power));
    const best = (g) => Math.min(...g.teams.map((t) => t.rank || 999));
    if (!q) found.sort((a, b) => best(a) - best(b));
    const rows = found.slice(0, RECAP_MAX * (q ? 1 : 10)).map((g) => h("a", { class: "recap-row", href: `#/recap/${g.id}` },
      h("div", { class: "score" }, g.teams.map((t, i) => h("div", { class: t.pts > g.teams[1 - i].pts ? "won" : "" },
        h("span", null, t.rank ? h("span", { class: "rk", style: "margin:0 6px 0 0" }, t.rank) : "", t.name), h("span", null, t.pts)))),
      h("div", null, q ? h("div", { class: "muted small" }, longDay(g.date)) : "", g.headline, " ", h("span", { class: "more" }, "Read recap"))));
    list.replaceChildren(...(rows.length ? rows : [h("p", { class: "muted" }, q ? "No games for that team." : "No games with a power-conference team that day.")]),
      found.length > rows.length ? h("p", { class: "muted" }, `Showing the latest ${rows.length} of ${found.length} games.`) : "");
  }
  draw();
  app.replaceChildren(h("h1", null, "Past games"), gamesSwitch(true),
    h("p", { class: "sub" }, "Finished games, best-rated teams first. Open one for a written recap, shot charts and takeaways."),
    h("div", { class: "filters" }, h("div", { class: "days" }, older, daySel, newer), search, chk), list);
}

// "6:12 2nd half" for seconds since the opening tip (same rule as recap.clock).
function gameClock(reg, t) {
  const [n, len, ot] = reg, two = (x) => `${Math.floor(x / 60)}:${String(x % 60).padStart(2, "0")}`;
  if (t <= n * len) {
    const p = Math.min(t ? Math.floor((t - 1) / len) : 0, n - 1);
    return `${two((p + 1) * len - t)} ${ord(p + 1)} ${n === 2 ? "half" : "quarter"}`;
  }
  const k = Math.floor((t - n * len - 1) / ot);
  return `${two(n * len + (k + 1) * ot - t)} ${k ? k + 1 : ""}OT`;
}

async function renderRecap(id) {
  app.replaceChildren(h("p", { class: "muted" }, "Loading…"));
  const g = await fetchOptional(`recaps/${encodeURIComponent(id)}.json`);
  if (location.hash !== `#/recap/${id}`) return;
  const back = h("p", { class: "muted" }, h("a", { href: "#/recaps" }, "← Past games"));
  if (!g) { app.replaceChildren(back, h("p", null, "No recap for this game.")); return; }
  const T = g.teams, [A, H] = T;
  const name = (t) => t.id ? teamLink(t.id, t.name) : t.name;
  const dot = (i) => h("span", { class: `key ${SIDES[i]}`, "aria-hidden": "true" });
  const nReg = g.reg[0], perName = (i) => i < nReg ? ord(i + 1) : i - nReg ? `${i - nReg + 1}OT` : "OT";

  const final = h("table", { class: "final" },
    h("thead", null, h("tr", null, h("th", { class: "l" }, ""), A.by_period.map((_, i) => h("th", { scope: "col" }, perName(i))), h("th", { scope: "col" }, "Final"))),
    h("tbody", null, T.map((t, i) => h("tr", null, h("td", { class: "l" }, dot(i), t.rank ? h("span", { class: "rk", style: "margin:0 6px 0 0" }, t.rank) : "", h("b", null, name(t))),
      t.by_period.map((x) => h("td", null, x)), h("td", null, t.pts)))));
  const margin = H.pts - A.pts;
  const lineText = g.line == null ? "" : ` · Closing line: ${g.line === 0 ? "pick'em" : `${(g.line < 0 ? H : A).name} −${pts(Math.abs(g.line))}`}`;

  // Where the margin came from.
  const src = g.sources.filter((x) => x.key !== "other" || Math.abs(x.pts) >= 0.05)
    .sort((a, b) => (a.key === "other") - (b.key === "other") || Math.abs(b.pts) - Math.abs(a.pts));
  const most = Math.max(...src.map((x) => Math.abs(x.pts)), 1);
  const srcBox = h("div", { class: "src" }, src.flatMap((x) => {
    const i = x.pts > 0 ? 1 : 0;
    return [h("div", null, x.label), h("div", { class: `bar ${SIDES[i]}`, "aria-hidden": "true" }, h("span", { style: `width:${(Math.abs(x.pts) / most * 49).toFixed(1)}%` })),
      h("div", { class: "v" }, `${T[i].abbr || T[i].name} +${Math.abs(x.pts).toFixed(1)}`)];
  }));

  const F = g.flow, flowBox = h("div", { class: "chart" });
  const mmss = (x) => `${Math.floor(x / 60)}:${String(x % 60).padStart(2, "0")}`;
  const flowFacts = `Lead changes: ${F.lead_changes}. Ties: ${F.ties}. ` +
    T.map((t, i) => F.largest_lead[i] ? `${t.name} led for ${mmss(F.led_s[i])}, by as many as ${F.largest_lead[i]}` : `${t.name} never led`).join("; ") + "." +
    (margin && F.for_good ? ` ${(margin > 0 ? H : A).name} took the lead for good at ${gameClock(g.reg, F.for_good)}.` : "");

  const take = (t, i) => h("section", null, h("h2", null, dot(i), `${t.name} by the numbers`), h("ul", { class: "take" }, t.takeaways.map((x) => h("li", null,
    h("span", { class: `m ${x.kind}`, "aria-label": { good: "Good", bad: "Bad", note: "Note" }[x.kind], role: "img" }, { good: "+", bad: "−", note: "·" }[x.kind]),
    h("div", null, h("b", null, x.tag + ". "), x.text)))));

  // Shots: one half court per team, with a player filter.
  const courts = T.map((t, i) => {
    const box = h("div", { class: "chart" });
    const shots = g.shots.filter((x) => x[0] === i), by = new Map(t.players.map((p) => [p.id, p.name]));
    const takers = [...new Set(shots.map((x) => x[6]))].filter((p) => by.has(p));
    const sel = h("select", { "aria-label": `${t.name} player`, onchange: (e) => shotChart(box, g, i, by, e.target.value) },
      h("option", { value: "" }, "All players"), takers.sort((p, q) => shots.filter((x) => x[6] === q).length - shots.filter((x) => x[6] === p).length)
        .map((p) => h("option", { value: p }, by.get(p))));
    shotChart(box, g, i, by, "");
    const lost = shots.filter((x) => x[2] == null).length;
    return h("div", null, h("div", { class: "shot-head" }, h("h3", null, dot(i), t.name), sel), box,
      lost ? h("p", { class: "muted small" }, `${lost} of ${shots.length} shots have no location in ESPN's data and are not shown.`) : "");
  });
  const Z = [["rim", "At the rim"], ["short", "Short, 4–10 ft"], ["mid", "Mid-range"], ["corner3", "Corner three"], ["above3", "Other threes"]];
  const pps = (x) => x == null ? "—" : x.toFixed(2);
  const zoneTable = h("table", { class: "wraps" }, h("thead", null, h("tr", null, h("th", { class: "l", scope: "col" }, "Zone"),
    T.flatMap((t) => [h("th", { scope: "col" }, t.abbr || t.name), h("th", { scope: "col" }, "Pts/shot")]), h("th", { scope: "col" }, "D1 pts/shot"))),
    h("tbody", null, Z.map(([k, label]) => h("tr", null, h("td", { class: "l" }, label),
      T.flatMap((t) => [h("td", null, `${t.zones[k].m}–${t.zones[k].a}`), h("td", null, pps(t.zones[k].pps))]), h("td", { class: "muted" }, pps(g.zone_pps[k]))))));

  const R = [["efg", "Effective FG%"], ["tov_pct", "Turnover rate"], ["orb_pct", "Offensive rebound rate"], ["ft_rate", "Free throws per 100 shots"],
    ["fg3_pct", "3-point %"], ["fg2_pct", "2-point %"], ["fg3a_rate", "Share of shots from three"]];
  const n1 = (x) => x == null ? "—" : (100 * x).toFixed(0);
  const B = [["paint", "Points in the paint"], ["pts_off_tov", "Points off turnovers"], ["second_chance", "Second-chance points"], ["fast_break", "Fast-break points"], ["bench", "Bench points"]];
  const rateTable = h("table", { class: "wraps" }, h("thead", null, h("tr", null, h("th", { class: "l", scope: "col" }, ""),
    T.flatMap((t) => [h("th", { scope: "col" }, t.abbr || t.name), h("th", { scope: "col" }, "Expected")]))),
    h("tbody", null, R.map(([k, label]) => h("tr", null, h("td", { class: "l" }, label),
      T.flatMap((t) => [h("td", null, n1(t.rates[k].v)), h("td", { class: "muted" }, n1(t.rates[k].exp))])))));
  const pointsTable = h("table", { class: "wraps" }, h("thead", null, h("tr", null, h("th", { class: "l", scope: "col" }, ""), T.map((t) => h("th", { scope: "col" }, t.abbr || t.name)))),
    h("tbody", null, B.map(([k, label]) => h("tr", null, h("td", { class: "l" }, label), T.map((t) => h("td", null, t.box[k] ?? "—"))))));

  const boxTable = (t, i) => h("section", { class: "scroll" }, h("h2", null, dot(i), t.name), h("table", { class: "boxscore" },
    h("thead", null, h("tr", null, h("th", { class: "l", scope: "col" }, "Player"), ["Min", "Pts", "FG", "3P", "FT", "Reb", "Ast", "TO", "Stl", "Blk", "PF"].map((c) => h("th", { scope: "col" }, c)))),
    h("tbody", null, t.players.map((p) => h("tr", null, h("td", { class: "l" }, p.name, p.st ? h("span", { class: "rk" }, "starter") : ""),
      [p.min, p.pts, `${p.fgm}–${p.fga}`, `${p.fg3m}–${p.fg3a}`, `${p.ftm}–${p.fta}`, p.reb, p.ast, p.tov, p.stl, p.blk, p.pf].map((x) => h("td", null, x)))))));

  app.replaceChildren(back,
    h("h1", null, `${A.name} ${g.neutral ? "vs" : "at"} ${H.name}`),
    h("p", { class: "sub" }, [longDay(g.date), g.venue].filter(Boolean).join(" · ") + lineText),
    final, h("p", { class: "lede" }, g.headline),
    g.complete ? "" : h("p", { class: "muted small" }, "ESPN's play-by-play for this game doesn't add up to the final score, so the flow and shot charts may miss a few plays."),
    g.writeup?.length ? h("section", { class: "story" }, g.writeup.map((x) => [h("h2", null, x.title), h("p", null, x.text)]).flat(),
      h("p", { class: "muted small" }, "Written from the play-by-play and box score by fixed rules, not by a person or a language model. Expected numbers and national ranks come from opponent-adjusted season stats through today. The data shows who did not play, not why. In a typical case about a tenth of a one-game shooting swing carries into a team's next game.")) : "",
    h("section", null, h("h2", null, "Where the margin came from"), srcBox,
      h("p", { class: "muted small" }, `Points each part of the game was worth; together they add up to the final margin of ${Math.abs(margin)}. ` +
        (g.sources.some((x) => x.key === "quality")
          ? "Shot quality is what a D1-average team would score from the same spots. Shot making is what the team scored beyond that, and it changes most from night to night."
          : "Too few shots have a location in ESPN's data to separate shot quality from shot making in this game."))),
    h("section", null, h("h2", null, "Game flow"), flowBox, h("p", { class: "muted small" }, flowFacts)),
    h("div", { class: "grid2" }, T.map(take)),
    h("section", null, h("h2", null, "Shot charts"), h("div", { class: "grid2" }, courts),
      h("div", { class: "legend" }, h("span", null, "Filled: made"), h("span", null, "Hollow: missed"), h("span", null, "Overlapping shots are nudged apart.")),
      h("div", { class: "scroll", style: "margin-top:16px" }, zoneTable)),
    h("div", { class: "grid2" },
      h("section", { class: "scroll" }, h("h2", null, "Team stats"), rateTable,
        h("p", { class: "muted small" }, "Expected: this offense against this defense, from opponent-adjusted season numbers.")),
      h("section", { class: "scroll" }, h("h2", null, "How the points came"), pointsTable)),
    ...T.map(boxTable));
  flowChart(flowBox, g);
}

function flowChart(box, g) {
  const W = Math.max(300, Math.min(1072, box.clientWidth || 1000)), H = W < 600 ? 230 : 280, m = { l: 36, r: 12, t: 22, b: 26 };
  const end = g.flow.end, sc = g.score, ms = sc.map((x) => x[2] - x[1]);
  const y1 = Math.max(5, ...ms) * 1.08, y0 = Math.min(-5, ...ms) * 1.08;
  const X = (t) => m.l + t / end * (W - m.l - m.r), Y = (v) => m.t + (y1 - v) / (y1 - y0) * (H - m.t - m.b);
  const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": `Score margin over time. ${g.headline}` });
  for (const v of niceTicks(y0, y1, 5)) svg.append(s("line", { class: "gridl", x1: m.l, x2: W - m.r, y1: Y(v), y2: Y(v) }),
    s("text", { x: m.l - 6, y: Y(v) + 4, "text-anchor": "end" }, Math.abs(v)));
  // Each team's best run.
  g.flow.runs.forEach((r, i) => {
    if (!r || r.pts < 8) return;
    const w = Math.max(X(r.to) - X(r.from), 3), mid = X(r.from) + w / 2;
    svg.append(s("rect", { class: `band ${SIDES[i]}`, x: X(r.from), y: m.t, width: w, height: H - m.t - m.b }),
      s("text", { class: "lbl", x: Math.min(Math.max(mid, m.l + 40), W - m.r - 40), y: i ? m.t - 7 : H - m.b - 6, "text-anchor": "middle" },
        `${g.teams[i].abbr} ${r.pts}–0 run`));
  });
  const [n, len, ot] = g.reg, marks = [];
  for (let i = 1; i <= n; i++) marks.push([i * len, null]);
  for (let t = n * len + ot; t < end; t += ot) marks.push([t, null]);
  for (const [t] of marks) if (t < end) svg.append(s("line", { class: "avg", x1: X(t), x2: X(t), y1: m.t, y2: H - m.b }));
  for (let i = 0; i < n; i++) svg.append(s("text", { x: X((i + 0.5) * len), y: H - 8, "text-anchor": "middle" }, `${ord(i + 1)} ${n === 2 ? "half" : "quarter"}`));
  if (end > n * len) svg.append(s("text", { x: X((n * len + end) / 2), y: H - 8, "text-anchor": "middle" }, "OT"));
  // The margin is a step: it only changes when someone scores.
  const path = (clip) => { let d = `M${X(0)},${Y(0)}`, last = 0; sc.forEach((x, k) => { const v = clip(ms[k]); d += `L${X(x[0])},${Y(last)}L${X(x[0])},${Y(v)}`; last = v; }); return d + `L${X(end)},${Y(last)}`; };
  svg.append(s("path", { class: "area home", d: path((v) => Math.max(v, 0)) + `L${X(end)},${Y(0)}Z` }), s("path", { class: "area away", d: path((v) => Math.min(v, 0)) + `L${X(end)},${Y(0)}Z` }),
    s("line", { x1: m.l, x2: W - m.r, y1: Y(0), y2: Y(0), stroke: "var(--axis)" }), s("path", { class: "mline", d: path((v) => v) }));
  const cross = s("line", { class: "cross", y1: m.t, y2: H - m.b, visibility: "hidden" });
  svg.append(cross);
  svg.addEventListener("pointermove", (e) => {
    const p = new DOMPoint(e.clientX, e.clientY).matrixTransform(svg.getScreenCTM().inverse());
    const t = Math.round(Math.min(Math.max((p.x - m.l) / (W - m.l - m.r), 0), 1) * end);
    const at = sc.filter((x) => x[0] <= t).pop() || sc[0], d = at[2] - at[1];
    cross.setAttribute("x1", X(t)); cross.setAttribute("x2", X(t)); cross.setAttribute("visibility", "visible");
    showTip(e, [h("div", { class: "k" }, gameClock(g.reg, t)), h("div", null, h("b", null, `${g.teams[0].abbr} ${at[1]}, ${g.teams[1].abbr} ${at[2]}`)),
      h("div", { class: "k" }, d ? `${g.teams[d > 0 ? 1 : 0].name} by ${Math.abs(d)}` : "Tied")]);
  });
  svg.addEventListener("pointerleave", () => { cross.setAttribute("visibility", "hidden"); hideTip(); });
  box.replaceChildren(h("div", { class: "legend", style: "margin:0 0 6px" }, g.teams.map((t, i) => h("span", null, h("span", { class: `key ${SIDES[i]}` }), `${t.name} ahead`)).reverse()), svg);
}

function shotChart(box, g, i, names, player) {
  const TOP = -5, DEEP = 32;             // baseline, and where longer heaves are pinned
  const svg = s("svg", { viewBox: `-0.5 ${TOP - 0.5} 51 ${DEEP - TOP + 1.5}`, class: SIDES[i], role: "img",
    "aria-label": `${g.teams[i].name} shot chart. The zone table below lists makes and attempts.` });
  // College half court: 12-ft lane, 19 ft from the baseline to the free-throw line, 22 ft 1¾ in arc.
  const r3 = 22.146, cx = 3.35, cy = Math.sqrt(r3 * r3 - (25 - cx) ** 2);
  svg.append(s("rect", { class: "court", x: 0, y: TOP, width: 50, height: DEEP - TOP + 0.6 }), s("rect", { class: "court", x: 19, y: TOP, width: 12, height: 19 }),
    s("circle", { class: "court", cx: 25, cy: TOP + 19, r: 6 }), s("path", { class: "court", d: "M22,-1L28,-1" }), s("circle", { class: "court", cx: 25, cy: 0.25, r: 0.75 }),
    s("path", { class: "court", d: "M21,0.25A4,4 0 0 0 29,0.25" }),
    s("path", { class: "court", d: `M${cx},${TOP}L${cx},${0.25 + cy}A${r3},${r3} 0 0 0 ${50 - cx},${0.25 + cy}L${50 - cx},${TOP}` }));
  const seen = new Map();
  const shots = g.shots.filter((x) => x[0] === i && x[2] != null && (!player || x[6] === player)).sort((a, b) => a[5] - b[5]);
  for (const x of shots) {
    const key = `${x[2]},${x[3]}`, k = seen.get(key) || 0, a = k * 2.4;
    seen.set(key, k + 1);
    const c = s("circle", { class: `shot ${x[5] ? "made" : "miss"}`, r: 0.62, cx: (x[2] + Math.sqrt(k) * 0.55 * Math.cos(a)).toFixed(2),
      cy: Math.min(x[3] + Math.sqrt(k) * 0.55 * Math.sin(a), DEEP - 0.7).toFixed(2) });
    const ft = Math.round(Math.hypot(x[2] - 25, x[3] - 0.25)), before = g.score.filter((q) => q[0] <= x[1]).pop();
    c.addEventListener("pointerenter", (e) => { c.classList.add("hot"); showTip(e, [h("div", null, h("b", null, names.get(x[6]) || g.teams[i].name)),
      h("div", null, `${x[5] ? "Made" : "Missed"} ${x[4] === 3 ? "three" : "two"}, ${ft} ft`),
      h("div", { class: "k" }, `${gameClock(g.reg, x[1])} · ${g.teams[0].abbr} ${before[1]}, ${g.teams[1].abbr} ${before[2]}`)]); });
    c.addEventListener("pointerleave", () => { c.classList.remove("hot"); hideTip(); });
    svg.append(c);
  }
  box.replaceChildren(svg);
}
