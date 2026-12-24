/* MLB forecasts and results — static site (GitHub Pages).
 * Data: data/site.json, written by site_build/build.py from the saved forecasts and evaluation/results/.
 * Address: #result, #players/<batter|pitcher>?q=&team=&sort=&p=, #past, #how. */
"use strict";
const L = MLBLogic, GH = "https://github.com/yasumorishima/baseball-mlops";
let D = null, LANG = "ja", SHOWN = 30;
try { if (localStorage.getItem("mlops_lang") === "en") LANG = "en"; } catch (e) { /* storage blocked */ }
const X = () => TXT[LANG], $ = s => document.querySelector(s), ja = () => LANG === "ja", sp = () => (ja() ? "" : " ");
const esc = s => String(s == null ? "" : s).replace(/[&<>"']/g, c => `&#${c.charCodeAt(0)};`);
const link = (h, t, c) => `<a href="${esc(h)}"${c ? ` class="${c}"` : ""}>${esc(t)}</a>`;
const DIG = { batter: 3, pitcher: 2 };
const num = (role, v, d = DIG[role]) => (role === "batter" ? v.toFixed(d).replace(/^0/, "") : v.toFixed(d));
// the sign comes from the printed digits, so a rounded zero has none
const sg = (role, v, d) => { const t = num(role, Math.abs(v), d); return /[1-9]/.test(t) ? (v > 0 ? "+" : "−") + t : "±" + t; };
const pn = p => (ja() && PLAYER_JA[p.n]) || p.n;
const tn = t => (t ? TEAMS[t][ja() ? 0 : 1] : X().multi);
const pHref = (role, p) => `#players/${role}?p=${p.id}`;
const pc = c => Math.round(100 * c.share);

// ---------- charts ----------
function bars(rows, fmt) {
  const m = Math.max(...rows.map(r => r.v));
  return `<div class="bars">${rows.map(r => `<div class="${r.on ? "on" : ""}"><span>${esc(r.t)}</span><i><b style="width:${(100 * r.v / m).toFixed(1)}%"></b></i><strong>${esc(fmt(r.v))}</strong></div>`).join("")}</div>`;
}
/* Marks on one axis per row. rows: {html, note, band, marks: [[class, value]]}; flip puts low values on the right. */
function axis(rows, step, fmt, flip, cls) {
  const all = rows.flatMap(r => [...r.marks.map(m => m[1]), ...(r.band || [])]), pad = step * 0.3, a = Math.min(...all) - pad, b = Math.max(...all) + pad;
  const x = v => (100 * (flip ? b - v : v - a) / (b - a)).toFixed(2), ticks = [];
  for (let k = Math.ceil(a / step); k * step <= b; k++) ticks.push(k * step);
  return `<div class="rg ${cls || ""}">${rows.map(r => `<div class="rg-r"><div class="rg-l">${r.html || ""}</div><div class="rg-t" aria-hidden="true">${ticks.map(t => `<i class="g" style="left:${x(t)}%"></i>`).join("")}${r.band ? `<i class="b80" style="left:${Math.min(x(r.band[0]), x(r.band[1]))}%;width:${Math.abs(x(r.band[1]) - x(r.band[0])).toFixed(2)}%"></i>` : ""}${r.marks.map(m => `<i class="${m[0]}" style="left:${x(m[1])}%"></i>`).join("")}</div><div class="rg-v">${r.note || ""}</div></div>`).join("")}
    <div class="rg-r ax" aria-hidden="true"><div class="rg-l"></div><div class="rg-t">${ticks.map(t => `<span style="left:${x(t)}%">${esc(fmt(t))}</span>`).join("")}</div><div class="rg-v"></div></div></div>`;
}
/* Forecast across, result up; good is right and up for both roles. */
function scatter(role) {
  const x = X(), ps = D.players[role].filter(p => p.act != null), S = 390, M = 54, step = role === "batter" ? 0.05 : 1, v = ps.flatMap(p => [p.pred, p.act]);
  const a = Math.min(...v) - step * 0.1, b = Math.max(...v) + step * 0.1, k = n => (role === "batter" ? n - a : b - n) / (b - a) * (S - M - 10), X1 = n => M + k(n), Y1 = n => S - M - k(n);
  let g = ""; for (let i = Math.ceil(a / step); i * step <= b; i++) { const t = i * step, l = num(role, t, role === "batter" ? 3 : 1); g += `<line class="g" x1="${X1(t)}" x2="${X1(t)}" y1="10" y2="${S - M}"/><line class="g" x1="${M}" x2="${S - 10}" y1="${Y1(t)}" y2="${Y1(t)}"/><text x="${X1(t)}" y="${S - M + 16}" text-anchor="middle">${l}</text><text x="${M - 6}" y="${Y1(t) + 4}" text-anchor="end">${l}</text>`; }
  return `<svg class="sc" viewBox="0 0 ${S} ${S}" role="img" aria-label="${esc(`${x.role[role]} ${x.sc_h}`)}">${g}<line class="eq" x1="${M}" y1="${S - M}" x2="${S - 10}" y2="10"/>
    ${ps.map(p => `<a href="${pHref(role, p)}" tabindex="-1"><circle cx="${X1(p.pred).toFixed(1)}" cy="${Y1(p.act).toFixed(1)}" r="3.6"><title>${esc(`${pn(p)}  ${x.sc_x} ${num(role, p.pred)} / ${x.sc_y} ${num(role, p.act)}`)}</title></circle></a>`).join("")}
    <text x="${S - 10}" y="${S - 8}" text-anchor="end">${esc(`${x.sc_x}（${x.sc_good}）`.replace(/（(.*)）/, ja() ? "（$1）" : " ($1)"))}</text><text x="12" y="${(S - M) / 2}" transform="rotate(-90 12 ${(S - M) / 2})" text-anchor="middle">${esc(x.sc_y)}</text></svg>`;
}

// ---------- why this forecast? ----------
/* The seasons before it, the forecast and the season on one line: worse on the left, better on the right.
 * plain: for the first page, without the numbers. The dots grow with the playing time. */
function whyHtml(role, p, plain) {
  const z = X().why, W = D.why, avg = W[role].avg, flip = role === "pitcher", big = Math.max(...p.h.map(s => (s ? s[1] : 0))), pool = D.players[role];
  const rows = [...W.years.map((y, i) => ({ t: z.act(y), s: p.h[i], c: "yr1" })), { t: z.pred, s: [p.pred], c: "pr1" }, ...(p.act == null ? [] : [{ t: z.act(D.year), s: [p.act, p.den], c: "ac1" }])];
  const v = pool.map(q => q.pred).sort((a, b) => a - b), all = [...rows.filter(r => r.s).map(r => r.s[0]), v[Math.floor(v.length * 0.05)], v[Math.floor(v.length * 0.95)], avg], a = Math.min(...all), b = Math.max(...all), pad = (b - a) * 0.06;
  const at = n => (100 * (flip ? b + pad - n : n - a + pad) / (b - a + 2 * pad)).toFixed(2), size = n => Math.round(9 + 13 * Math.sqrt(n / big));
  const g = L.gain(role, { act: p.pred, pred: p.last }), step = BIN[role] * 0.8, toAvg = Math.abs(p.pred - avg) < Math.abs(p.last - avg), n = Math.round(10 * p.like[0] / W.k), side = flip ? p.last < avg : p.last > avg, few = p.h[2][1] < W[role].floor;
  const gap = Math.abs(p.last - avg) / BIN[role], size3 = gap < 2 ? 0 : gap < 5 ? 1 : 2, why = Math.abs(g) < step ? z.same : toAvg ? (side ? z.down : z.up)(size3) : z.away, against = Math.abs(g) < step ? n <= 2 || n >= 8 : g < 0 ? n <= 4 : n >= 6;
  return `<div class="why"><div class="wy" aria-hidden="true">${rows.map(r => `<div class="${r.c}"><span>${esc(r.t)}</span><i><u style="left:${at(avg)}%"></u>${r.s ? `<b style="left:${at(r.s[0])}%${r.c === "yr1" ? `;--s:${size(r.s[1])}px` : ""}"></b>` : ""}</i><small>${esc(!r.s ? z.no : [plain ? "" : num(role, r.s[0]), r.s[1] ? (plain && role === "batter" ? z.pa(r.s[1]) : X().den[role](r.s[1])) : ""].filter(Boolean).join("　"))}</small></div>`).join("")}<div class="end"><span></span><i><em>← ${esc(z.bad[role])}</em><em style="left:${at(avg)}%" class="av">${esc(z.avg)}</em><em>${esc(z.good[role])} →</em></i><small></small></div></div>
    <p>${esc(why)}${few ? `${sp()}${esc(z.few)}` : ""}</p>
    <div class="ten"><p>${esc(z.like(W.k))}</p><i aria-hidden="true">${Array.from({ length: 10 }, (_, i) => `<b class="${i < n ? "lo" : ""}">${i < n ? "↓" : "↑"}</b>`).join("")}</i><p><strong>${esc(z.like_n(n))}</strong></p></div>${against ? `<p>${esc(z.against)}</p>` : ""}${plain ? `<p class="small ink2">${esc(z.guide)}</p>` : `<p class="small ink2">${esc(z.how(W[role].floor, X().den[role](W[role].floor)))}</p>`}</div>`;
}

// ---------- the balls in 3D ----------
const BIN = { batter: 0.01, pitcher: 0.15 }, NEAR = 1, FAR = 4; // width of a pile; piles from the middle that are "about as forecast" / "far"
const QUICK = { batter: [660271, 592450, 673548, 807799, 665742], pitcher: [808967, 684007, 579328, 669373, 694973] }; let CMP = false;
const pileOf = (role, p) => Math.round((role === "batter" ? 1 : -1) * (p.act - p.pred) / BIN[role]);
const pic = s => esc(s).replace(/^(.*?(?:。|\. ))(.+)$/, "$1<span class=\"only3\">$2</span>"); // after the first sentence the words are about the 3D picture
/* One ball per scored player; without WebGL the charts below say the same: the fold that holds them is opened. */
async function balls(h, role, id) {
  const x = X(), host = h.querySelector(".stage3"), info = h.querySelector("#who"), ps = D.players[role].filter(p => p.act != null), r = D.res[role], d = DIG[role] + 1, s = role === "batter" ? 1 : -1;
  const find = i => { const k = ps.findIndex(p => String(p.id) === String(i)); return k < 0 ? null : k; }, first = find(id) ?? find(role === "batter" ? 660271 : 808967);
  const say = p => { const k = pileOf(role, p), a = Math.abs(k); return [a <= NEAR ? "mid" : k > 0 ? "up" : "dn", a <= NEAR ? 0 : (k > 0 ? 1 : 3) + (a >= FAR ? 1 : 0)]; };
  const tell = i => { info.innerHTML = i == null ? "" : `<b>${esc(pn(ps[i]))}</b> <strong class="${say(ps[i])[0]}">${esc(x.b3.word[say(ps[i])[1]])}</strong><br>${esc(x.b3.place(ps.length, L.place(role, ps, ps[i], "act").rank))} ${link(pHref(role, ps[i]), x.b3.go)}`; };
  const reason = i => { const w = h.querySelector("#why"); w.hidden = i == null; w.innerHTML = i == null ? "" : `<h2>${esc(x.why.h(pn(ps[i])))}</h2>${whyHtml(role, ps[i], true)}`; };
  const cut = h.querySelector("#b3c"); h.querySelector("#quick").append(...QUICK[role].map(find).filter(i => i != null).map(i => { const b = document.createElement("button"); b.type = "button"; b.className = "b"; b.textContent = pn(ps[i]); b.onclick = () => pick(i); return b; }));
  const input = h.querySelector("#bq"), hits = h.querySelector("#bh"); let P = null;
  let ground = null; // the home of the chosen player's club; a player without one club leaves it as it is
  const visit = async i => { const v = i == null ? null : Parks.home(ps[i].t, D.year), f = v && await Parks.get(v, D.year, false); if (f && (!P || P.picked() === i)) { ground = f; if (P) P.parks.forEach((_, k) => P.park(k, f)); } };
  const pick = i => { tell(i); reason(i); hits.replaceChildren(); input.value = ""; if (P) { P.choose(i); visit(i); } history.replaceState(null, "", `#result/${role}?p=${ps[i].id}`); };
  tell(first); reason(first);
  input.oninput = () => { const k = L.fold(input.value); hits.replaceChildren(...(k ? ps.map((p, i) => [p, i]).filter(([p]) => L.fold(p.n).includes(k) || L.fold(PLAYER_JA[p.n] || "").includes(k)).slice(0, 6) : []).map(([p, i]) => { const b = document.createElement("button"); b.type = "button"; b.className = "b"; b.textContent = pn(p); b.onclick = () => pick(i); return b; })); if (k && !hits.children.length) hits.textContent = x.none; };
  input.onkeydown = e => { if (e.key === "Enter" && hits.querySelector("button")) hits.querySelector("button").click(); };
  try {
    const [m] = await Promise.all([import("./board.js"), visit(first)]); if (!h.isConnected) return;
    const show = () => { cut.textContent = CMP ? x.b3.one : x.b3.two; cut.setAttribute("aria-pressed", CMP); h.querySelector("#b3n").hidden = !CMP; const all = [{ name: `${esc(x.cmp.model)}<small>${esc(x.b3.sum(num(role, r.mae.model, d)))}</small>`, off: ps.map(p => s * (p.act - p.pred)) }, { name: `${esc(x.cmp.marcel)}<small>${esc(x.b3.sum(num(role, r.mae.marcel, d)))}</small>`, off: ps.map(p => s * (p.act - p.mar)) }]; if (!CMP) { all.pop(); }
      P = m.board(host, all, { parks: all.map(() => ground), near: NEAR, say: x.b3.say, bin: BIN[role], deep: role === "batter" ? 4 : 3, axis: x.b3.axis.map(esc), text: x.b3.ui, sel: P ? P.picked() : first, who: (b, i) => pn(ps[i]), onPick: pick }); };
    show(); cut.hidden = false; cut.onclick = () => { CMP = !CMP; show(); host.scrollIntoView({ block: "center" }); };
  } catch (e) { host.innerHTML = `<p class="alert">${esc(x.b3.no3d)}</p>`; const page = h; if (page) { page.classList.add("no3"); page.querySelectorAll("details.deep").forEach(d => { d.open = true; }); } }
}

// ---------- the check ----------
function pageResult(h, arg, q) {
  const role0 = L.ROLES.includes(arg) ? arg : "batter";
  const x = X();
  const card = role => { const r = D.res[role], p = r.primary, d = DIG[role] + 1, f = v => num(role, v, d), s = v => sg(role, v, d);
    return `<div class="card ans"><h2>${esc(`${x.role[role]}${ja() ? "（" : " ("}${x.stat[role]}${ja() ? "）" : ")"}`)}</h2><p class="big">${esc(x.c[p.reading])}</p><p>${esc(x.c_t(f(r.mae.model), f(r.mae.marcel), p.n))}${sp()}${esc(x.c_pct[p.reading](Math.abs(Math.round(100 * p.diff / r.mae.marcel))))}</p><p class="ink2 small">${esc(x.c_ci(s(p.diff), s(p.ci975[0]), s(p.ci975[1])))}${sp()}${esc(x.c_minus)}</p></div>`; };
  const iv = r => D.res[r].interval80;
  const list = (role, key) => `<div class="card"><h3>${esc(`${x.role[role]}：${x[key]}`.replace("：", ja() ? "：" : ": "))}</h3><ul class="lst">${L.sorted(role, D.players[role], key).slice(0, 5).map(p => `<li>${link(pHref(role, p), pn(p))}<span>${esc(x.b3.nth(...["pred", "act"].map(k => L.place(role, D.players[role], p, k).rank)))}</span></li>`).join("")}</ul><p class="small">${link(`#players/${role}?sort=${key}`, x.big_all)}</p></div>`;
  h.innerHTML = `<h1>${esc(x.r_h(D.year))}</h1><p class="lead">${pic(x.b3.lead[role0](D.res[role0].primary.n))}</p>
    <div class="seg" id="b3r">${L.ROLES.map(r => `<a href="#result/${r}" class="${r === role0 ? "on" : ""}">${esc(x.role[r])}</a>`).join("")}</div>
    <div class="stage3"></div>
    <p class="tell" id="who" aria-live="polite"></p>
    <div class="find3"><span class="acts" id="quick"></span><label>${esc(x.b3.find)} <input type="search" id="bq" placeholder="${esc(x.q_ph[role0])}" autocomplete="off"></label><span id="bh" class="acts"></span></div>
    <div class="card" id="why" aria-live="polite"></div>
    <h2>${esc(x.b3.sum_h(role0))}</h2>
    <div class="three cnt">${[["dn", k => k < -NEAR], ["mid", k => Math.abs(k) <= NEAR], ["up", k => k > NEAR]].map(([c, f], i) => `<div class="card ${c}"><h3>${esc(x.b3.cnt[i])}</h3><p class="big">${esc(x.b3.men(D.players[role0].filter(p => p.act != null && f(pileOf(role0, p))).length))}</p></div>`).join("")}</div>
    <section><h2>${esc(x.big_h)}</h2><div class="two">${["up", "down"].map(k => list(role0, k)).join("")}</div></section>
    <section><h2>${esc(x.b3.vs_h)}</h2><div class="card"><p class="big">${esc(x.b3.vs[D.res.batter.primary.reading === D.res.pitcher.primary.reading ? D.res.batter.primary.reading : "mixed"])}</p><p>${esc(x.b3.vs_t(...L.ROLES.map(r => Math.round(100 * D.res[r].primary.diff / D.res[r].mae.marcel))))}</p>
      <button type="button" class="b" id="b3c" hidden></button><p class="small ink2" id="b3n" hidden>${esc(x.b3.note(num(role0, BIN[role0], role0 === "batter" ? 3 : 2)))}</p></div></section>
    <details class="deep"><summary>${esc(x.b3.deep)}</summary><p class="small ink2">${esc(x.b3.def(num(role0, BIN[role0] * 1.5, 3), num(role0, BIN[role0] * 3.5, 3), x.stat[role0]))}</p>
    <div class="three">${L.ROLES.map(card).join("")}<div class="card ans"><h2>${esc(x.rg_h)}</h2><p class="big">${esc(x.rg_big(...L.ROLES.map(r => pc(iv(r)))))}</p><p>${esc(x.rg_t)}${sp()}${L.ROLES.map(r => esc(x.rg[L.range(iv(r))](x.role[r]))).join(sp())}</p></div></div>
    <p class="ink2 small rule">${L.ROLES.map(r => esc(x.stat_is[r])).join("<br>")}</p>
    <section><h2>${esc(x.sc_h)}</h2><div class="two">${L.ROLES.map(r => `<div class="card"><h3>${esc(x.role[r])}</h3>${scatter(r)}</div>`).join("")}</div><p class="muted small">${esc(x.sc_n)}</p></section>
    <section><h2>${esc(x.cmp_h)}</h2><div class="two">${L.ROLES.map(r => `<div class="card"><h3>${esc(x.role[r])}</h3>${bars(["model", "marcel", "mean", "last"].map(k => ({ t: x.cmp[k], v: D.res[r].mae[k], on: k === "model" })), v => num(r, v))}</div>`).join("")}</div><p class="muted small">${esc(x.cmp_n)}</p></section>
    <section><h2>${esc(x.sl_h)}</h2><div class="two">${L.ROLES.map(r => `<div class="card wide"><h3>${esc(x.role[r])}</h3><table class="t sl"><thead><tr>${x.sl_c.map(c => `<th>${esc(c)}</th>`).join("")}</tr></thead><tbody>${Object.keys(x.sl).map(k => { const s = D.res[r].slices[k]; return `<tr><td>${esc(x.sl[k][r])}</td><td>${s.n}</td><td>${num(r, s.model, DIG[r] + 1)}</td><td>${num(r, s.marcel, DIG[r] + 1)}</td><td>${esc(x.sl_r[L.reading(s.ci95)])}</td></tr>`; }).join("")}</tbody></table></div>`).join("")}</div><p class="muted small">${esc(x.sl_n)}</p></section>
    <section class="ink2 small"><p>${esc(x.out(L.ROLES.reduce((n, r) => n + D.res[r].counts.players_in_file, 0), L.ROLES.map(r => x.out_t(x.role[r], x.floor[r], D.res[r].counts.did_not_play, D.res[r].counts.below_floor)).join(sp())))}${sp()}${L.ROLES.map(r => esc(x.left(D.left_out[r]))).join(sp())}</p>
      <p>${esc(x.reg)} ${link(`${GH}/blob/master/evaluation/PREREG_2026.md`, x.reg_l)}　${link(`${GH}/blob/master/evaluation/RESULTS_2026.md`, x.res_l)}</p></section></details>`;
  balls(h, role0, q.p);
}

// ---------- players ----------
const query = q => Object.keys(q).filter(k => q[k]).map(k => `${k}=${encodeURIComponent(q[k])}`).join("&");
function detail(role, p) {
  const x = X(), f = v => num(role, v), g = L.gain(role, p), rows = D.players[role], done = p.act != null, a = done && L.place(role, rows, p, "pred"), b = done && L.place(role, rows, p, "act");
  const marks = [["ls", p.last], ["mar", p.mar], ["med", p.pred], ...(done ? [["act", p.act]] : [])];
  const cells = [["act", p.act], ["pred", p.pred], ["mar", p.mar], ["last", p.last]].filter(c => c[1] != null);
  return `<div class="det"><p>${esc(!done ? x.d.none(x.floor[role]) : /[1-9]/.test(f(Math.abs(g))) ? (g > 0 ? x.d.up : x.d.down) : x.d.same)}${done ? `${sp()}${esc(L.inside(p) ? x.d.in : x.d.out)}${sp()}${esc(x.d.place(a.n, a.rank, b.rank))}` : ""}</p>
    ${axis([{ band: [p.lo, p.hi], marks }], role === "batter" ? 0.05 : 0.5, v => num(role, v, role === "batter" ? 3 : 1), role === "pitcher", "one")}
    <p class="key small">${done ? `<span><i class="k act"></i>${esc(x.key.act)}</span>` : ""}<span><i class="k med"></i>${esc(x.key.pred)}</span><span><i class="k mar"></i>${esc(x.key.mar)}</span><span><i class="k ls"></i>${esc(x.key.last)}</span><span><i class="k b80"></i>${esc(x.key.band)}</span></p>
    <h3 class="gap">${esc(x.why.h(pn(p)))}</h3>${whyHtml(role, p, false)}
    <dl class="st">${cells.map(([k, v]) => `<div><dt>${esc(x.key[k])}</dt><dd>${f(v)}</dd>${k === "act" ? `<small>${esc(x.den[role](p.den))}</small>` : ""}</div>`).join("")}<div><dt>${esc(x.key.band)}</dt><dd>${role === "batter" ? `${f(p.lo)}–${f(p.hi)}` : `${f(p.hi)}–${f(p.lo)}`}</dd></div></dl><p class="muted small">${esc(x.right)}${sp()}${esc(x.d.age(p.age))}</p>${done ? `<p>${link(`#result/${role}?p=${p.id}`, x.b3.see, "b")}</p>` : ""}</div>`;
}
function pagePlayers(h, arg, q) {
  const x = X(), role = L.ROLES.includes(arg) ? arg : "batter", all = D.players[role];
  const st = { q: q.q || "", team: TEAMS[q.team] ? q.team : "", sort: L.SORTS.includes(q.sort) ? q.sort : "pred", p: q.p || "" };
  h.innerHTML = `<h1>${esc(x.p_h)}</h1><p class="lead">${esc(x.p_lead(D.year))}${sp()}${esc(x.stat_is[role])}</p>
    <div class="seg" id="seg">${L.ROLES.map(r => `<a href="#players/${r}${st.team ? `?team=${st.team}` : ""}" class="${r === role ? "on" : ""}">${esc(x.role[r])}</a>`).join("")}</div>
    <div class="flt"><label>${esc(x.q)}<input type="search" id="q" value="${esc(st.q)}" placeholder="${esc(x.q_ph[role])}" autocomplete="off"></label>
      <label>${esc(x.team)}<select id="ft"><option value="">${esc(x.all)}</option>${Object.keys(TEAMS).map(t => `<option value="${t}"${t === st.team ? " selected" : ""}>${esc(tn(t))}</option>`).join("")}</select></label>
      <label>${esc(x.sort)}<select id="fs">${L.SORTS.map(s => `<option value="${s}"${s === st.sort ? " selected" : ""}>${esc(x.sorts[s])}</option>`).join("")}</select></label></div>
    <p class="muted small" id="pool"></p><div id="list"></div><p class="muted small">${esc(x.left(D.left_out[role]))}</p>`;
  const list = $("#list");
  const save = () => { const s = query({ q: st.q, team: st.team, sort: st.sort === "pred" ? "" : st.sort, p: st.p }); history.replaceState(null, "", `#players/${role}${s ? `?${s}` : ""}`); };
  function draw() {
    const k = L.fold(st.q), rows = L.sorted(role, all.filter(p => (!st.team || p.t === st.team) && (!k || L.fold(p.n).includes(k) || L.fold(PLAYER_JA[p.n] || "").includes(k))), st.sort);
    const sel = st.p && all.find(p => String(p.id) === st.p);
    if (sel) { const i = rows.indexOf(sel); if (i < 0) rows.unshift(sel); else if (i >= SHOWN) SHOWN = i + 1; }
    const vis = rows.slice(0, SHOWN);
    $("#pool").textContent = rows.length ? x.count(rows.length, vis.length) : "";
    list.innerHTML = !rows.length ? `<p>${esc(x.none)}</p>` : `<div class="pl hd small muted"><span></span><span></span><span>${esc(x.th.pred)}</span><span>${esc(x.th.act)}</span><span>${esc(x.th.diff)}</span><span class="x3">${esc(x.th.last)}</span></div>${vis.map((p, i) => { const on = p === sel, g = L.gain(role, p); return `<div class="${on ? "row on" : "row"}"><button type="button" class="pl" data-p="${p.id}" aria-expanded="${on}"><span class="muted">${i + 1}</span><span><b>${esc(pn(p))}</b> <small class="muted">${esc(tn(p.t))}</small></span><span>${num(role, p.pred)}</span><strong>${p.act == null ? "–" : num(role, p.act)}</strong><span class="${g == null ? "muted" : g > 0 ? "good" : "hot"}">${g == null ? "–" : sg(role, +p.act.toFixed(DIG[role]) - p.pred)}</span><span class="x3">${num(role, p.last)}</span></button>${on ? detail(role, p) : ""}</div>`; }).join("")}${rows.length > vis.length ? `<p><button type="button" class="b" id="more">${esc(x.more)}</button></p>` : ""}`;
    list.querySelectorAll("[data-p]").forEach(b => b.addEventListener("click", () => {
      st.p = st.p === b.dataset.p ? "" : b.dataset.p; save(); draw();
      const n = [...list.querySelectorAll("[data-p]")].find(e => e.dataset.p === b.dataset.p); if (n) { n.focus({ preventScroll: true }); if (n.getBoundingClientRect().top < 0) n.scrollIntoView(); }
    }));
    const m = $("#more"); if (m) m.addEventListener("click", () => { const i = SHOWN; SHOWN += 50; draw(); list.querySelectorAll("[data-p]")[i].focus(); });
  }
  const again = () => { st.p = ""; SHOWN = 30; save(); draw(); };
  SHOWN = 30; draw();
  $("#q").addEventListener("input", e => { st.q = e.target.value.trim(); again(); });
  $("#ft").addEventListener("change", e => { st.team = e.target.value; again(); document.querySelectorAll("#seg a").forEach((a, i) => { a.href = `#players/${L.ROLES[i]}${st.team ? `?team=${st.team}` : ""}`; }); });
  $("#fs").addEventListener("change", e => { st.sort = e.target.value; again(); });
  if (list.querySelector(".row.on")) list.querySelector(".row.on").scrollIntoView({ block: "center" });
}

// ---------- past years ----------
function pagePast(h) {
  const x = X(), rows = r => [...D.past[r].map(y => ({ ...y, k: y.year === 2025 ? "hold" : "cv" })), { year: D.year, ml: D.res[r].gbm, marcel: D.res[r].mae.marcel, k: "real" }], [a, b] = L.ROLES.map(r => L.wins(rows(r)));
  h.innerHTML = `<h1>${esc(x.y_h)}</h1><p class="lead">${esc(x.y_lead(a, b, rows("batter").length))}</p>
    <p class="key small"><span><i class="k act"></i>${esc(x.y_ml)}</span><span><i class="k mar"></i>${esc(x.y_mar)}</span></p>
    <div class="two">${L.ROLES.map(r => `<div class="card yr"><h3>${esc(`${x.role[r]} ${x.stat[r]}`)}</h3>${axis(rows(r).reverse().map(y => ({ html: `<b>${y.year}</b><small>${esc(x.y_kind[y.k])}</small>`, marks: [["mar", y.marcel], ["c1", y.ml]], note: `<b>${num(r, y.ml, DIG[r] + 1)}</b> <small class="muted">${num(r, y.marcel, DIG[r] + 1)}</small>` })), r === "batter" ? 0.005 : 0.05, v => num(r, v, r === "batter" ? 3 : 2), false)}</div>`).join("")}</div>
    <p class="ink2 small rule">${esc(x.y_n)}</p><p class="ink2 small">${esc(x.y_t)}</p>`;
}
function pageHow(h) {
  const x = X();
  h.innerHTML = `<h1>${esc(x.h_h)}</h1><p class="lead">${esc(x.h_lead)}</p><dl class="gl">${x.h_dl.map(([a, b]) => `<dt>${esc(a)}</dt><dd>${esc(b)}</dd>`).join("")}</dl>
    <section><h2>${esc(x.h_lim)}</h2><ul>${x.h_lims.map(s => `<li>${esc(s)}</li>`).join("")}</ul></section><p>${link(`${GH}#readme`, x.code)}</p>`;
}

// ---------- shell ----------
const PAGES = { result: pageResult, players: pagePlayers, past: pagePast, how: pageHow };
// addresses of the site before December 2026
const OLD = { batter: "players/batter", pitcher: "players/pitcher", backtest: "past", about: "how", spring: "result" };
const dec = s => { try { return decodeURIComponent(s); } catch (e) { return ""; } };
function parse() {
  const [raw, qs] = location.hash.replace(/^#/, "").split("?"), q = {}, first = raw.split("/")[0], path = Object.hasOwn(OLD, first) ? OLD[first] : raw;
  for (const kv of (qs || "").split("&")) { const i = kv.indexOf("="); if (i > 0) q[dec(kv.slice(0, i))] = dec(kv.slice(i + 1)); }
  const [page, arg] = path.split("/");
  return { page: Object.hasOwn(PAGES, page) ? page : "result", arg: dec(arg || ""), q };
}
let last = "";
function render() {
  const x = X(), { page, arg, q } = parse(); last = page;
  document.documentElement.lang = LANG; document.title = x.title; $("#title").textContent = x.title;
  document.querySelectorAll(".lang button").forEach(b => { b.classList.toggle("on", b.dataset.lang === LANG); b.setAttribute("aria-pressed", b.dataset.lang === LANG); });
  $("#nav").innerHTML = Object.keys(PAGES).map(p => `<a href="#${p}"${p === page ? ' class="on" aria-current="page"' : ""}>${esc(x.nav[p])}</a>`).join("");
  $("#footer").innerHTML = `<p>${esc(x.src)}</p><p>${link(GH, x.code)}</p>`;
  const h = document.createElement("article"); $("#app").replaceChildren(h); PAGES[page](h, arg, q);
}
document.querySelectorAll(".lang button").forEach(b => b.addEventListener("click", () => {
  LANG = b.dataset.lang; try { localStorage.setItem("mlops_lang", LANG); } catch (e) { /* storage blocked */ }
  if (D) render(); else load();
}));
window.addEventListener("hashchange", () => { if (D) { if (!(parse().page === "result" && last === "result")) window.scrollTo(0, 0); render(); } });
async function load() {
  try {
    const r = await fetch("data/site.json"); if (!r.ok) throw new Error(`HTTP ${r.status}`);
    D = await r.json();
  } catch (e) {
    $("#app").innerHTML = `<div class="alert">${esc(X().err)} <button type="button" class="b" id="retry">${esc(X().retry)}</button></div>`; $("#retry").addEventListener("click", load); return;
  }
  render();
}
load();
