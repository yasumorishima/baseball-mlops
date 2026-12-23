// The ballparks of site/parks/ and what the play does with them (site/play.js), without a browser: node tests/site_park_check.js
// The same file in mlb-win-probability (all ballparks) and wbc-scouting (four of them): change both together.
"use strict";
const fs = require("fs"), path = require("path"), assert = require("assert"), root = path.join(__dirname, "..", "site"), P = require(path.join(root, "play.js")), Parks = require(path.join(root, "parks.js"));
const RAD = Math.PI / 180, dir = path.join(root, "parks"), ids = fs.readdirSync(dir).map(f => parseInt(f, 10)).sort((a, b) => a - b), raw = Object.fromEntries(ids.map(i => [i, JSON.parse(fs.readFileSync(path.join(dir, `${i}.json`), "utf8"))]));
const near = (a, b, d, m) => assert(Math.abs(a - b) <= d, `${m}: ${a}, expected ${b}`), F = (p, a) => P.fence(p, a * RAD), H = (p, a) => P.wall(p, a * RAD);
const every = (fn) => ids.forEach(i => { for (const s of raw[i].old ? [raw[i].old.to, 2026] : [2026]) fn(Parks.of(raw[i], s, false), `${raw[i].n} ${s}`); });

// the figures on the walls: left-field pole, right-field pole
const POLES = { 1: [330, 330], 3: [310, 302], 17: [355, 353], 3313: [318, 314], 2395: [339, 309], 2392: [315, 326], 14: [328, 328], 2602: [328, 325], 31: [325, 320], 2397: [329, 329], 2535: [325, 325], 4169: [344, 335] };
for (const [i, [l, r]] of Object.entries(POLES)) if (raw[i]) { const p = Parks.of(raw[i], 2026); near(F(p, -45), l, 4, `${p.n} left`); near(F(p, 45), r, 5, `${p.n} right`); }
// the walls people know, and ballparks that were rebuilt
const at = (i, s) => Parks.of(raw[i], s);
if (raw[3]) {
  near(H(at(3, 2026), -30), 37, 1, "Green Monster"); assert(H(at(3, 2026), 35) < 6, "Fenway right field"); near(H(at(2395, 2026), 40), 24, 2, "Oracle Park right field"); near(H(at(31, 2026), 35), 21, 2, "PNC Park right field");
  near(F(at(2, 2024), -27), 384, 4, "Camden Yards left-centre 2024"); assert(F(at(2, 2024), -30) > F(at(2, 2025), -30) + 5, "Camden Yards left field came in after 2024"); near(H(at(2, 2024), -30), 13.3, 0.1, "Camden Yards wall 2024");
  near(F(at(7, 2025), -45), 330, 7, "Kauffman 2025"); assert(F(at(7, 2025), -18) > F(at(7, 2026), -18) + 5, "Kauffman gaps came in after 2025"); assert(at(7, 2025).key !== at(7, 2026).key);
}
// landmarks: every name in the files is one park.js can draw
const src = fs.readFileSync(path.join(root, "park.js"), "utf8"), kinds = new Set([...src.slice(src.indexOf("const KIND = {")).matchAll(/(?:^|[,{]\s)\s*([a-z]+): \(/gm)].map(m => m[1]));
for (const i of ids) for (const [k] of raw[i].look.props || []) assert(kinds.has(k), `${raw[i].n}: ${k}`);

every((p, n) => {
  assert(p.d.length === 361 && p.g.length === 361 && p.o.length === 361 && p.h.length === 91 && p.n && p.ja, n);
  for (let a = -180; a < 180; a++) {
    const d = F(p, a), out = Math.abs(a) <= 45; assert(Number.isFinite(d) && d > (out ? 290 : 38) && d < 445, `${n} fence ${a}: ${d}`); if (out) assert(H(p, a) >= 3 && H(p, a) <= 40, `${n} wall ${a}`);
    // rows of seats go up and away from the field; a deck is above the one in front
    let z = 0; for (const [d0, z0, d1, z1] of P.decks(p, a * RAD)) { assert(d1 > d0 && z1 > z0 && z0 >= z, `${n} deck ${a}`); z = z1; }
    assert(P.top(p, a * RAD, 60) >= 0);
  }
  // a home run in every direction, a low and a high one: over the wall, then down on the seats or the ground behind it
  for (let a = -43; a <= 43; a += 2) for (const [mph, up, feet] of [[100, 22, 0], [108, 28, 420], [96, 38, 0]]) {
    const w = F(p, a), pl = { e: "home_run", h: [mph, up, feet || null, 125.42 + 100 * Math.sin(a * RAD), 198.27 - 100 * Math.cos(a * RAD), "fly_ball", 8], ps: [], r: [] }, b = P.ball(pl, p), k = b.pts.findIndex(q => Math.hypot(q[1], q[2]) >= w), e = b.pts[b.pts.length - 1], r = Math.hypot(e[1], e[2]);
    assert(k > 0 && b.pts[k][3] > H(p, a), `${n} ${a}: the home run goes through the wall (${b.pts[k] && b.pts[k][3]} of ${H(p, a)})`); assert(r > w, `${n} ${a} stays in`); const seats = P.decks(p, a * RAD).filter(([d0, , d1]) => r - w >= d0 && r - w <= d1).map(([d0, z0, d1, z1]) => z0 + (z1 - z0) * (r - w - d0) / (d1 - d0)); assert([0, ...seats].some(z => Math.abs(e[3] - 0.5 - z) < 1), `${n} ${a} lands on nothing`);
    assert(b.pts.every((q, j) => !j || q[3] - b.pts[j - 1][3] < 7), `${n} ${a} jumps`);
    // the same ball as a double off the wall stays below its top
    const off = P.ball({ ...pl, e: "double", h: [mph, up, Math.round(w + 25), ...pl.h.slice(3)] }, p); for (const q of off.pts) if (Math.hypot(q[1], q[2]) > w - 3) assert(q[3] <= H(p, a), `${n} ${a}: a double over the wall`); assert(off.pts.every(q => Math.hypot(q[1], q[2]) < w), n);
  }
});
// inside the park: the ball stays in and the batter runs
const ins = P.ball({ e: "home_run", ip: 1, h: [98, 20, 390, 125.42, 98.27, "line_drive", 8], ps: [], r: [] }, Parks.of(raw[ids[0]], 2026)); assert(ins.how === "field" && Math.hypot(...ins.pts[ins.pts.length - 1].slice(1, 3)) < ins.wall);
// without a file: five distances as before
near(P.fence([330, 375, 400, 375, 330], 0), 400, 0.01, "usual"); assert(P.decks([330, 375, 400, 375, 330], 0).length > 0 && P.wall([330, 375, 400, 375, 330], 0) === 9);
console.log(`parks: ok (${ids.length})`);
