// Prints what site/logic.js concludes from site.json and from made-up players; tests/test_site_front.py checks it.
const L = require("../site/logic.js"), D = JSON.parse(require("fs").readFileSync(process.argv[2], "utf8")), out = { order: {}, place: {}, range: {}, wins: {} };
for (const r of L.ROLES) {
  for (const k of L.SORTS) out.order[`${r}.${k}`] = L.sorted(r, D.players[r], k).map(p => p.id);
  out.place[r] = D.players[r].filter(p => p.act != null).map(p => [p.id, L.place(r, D.players[r], p, "pred").rank, L.place(r, D.players[r], p, "act").rank, L.inside(p)]);
  out.range[r] = L.range(D.res[r].interval80); out.wins[r] = L.wins(D.past[r]); out.n = D.players[r].length;
}
const P = (id, pred, act) => ({ id, pred, act, lo: 1, hi: 3 });
out.gain = [L.gain("batter", P(1, 2, 3)), L.gain("pitcher", P(1, 2, 3)), L.gain("batter", P(1, 2, null))];
out.edge = [1, 3, 3.01, 0.99].map(a => L.inside(P(1, 2, a)));
out.made = [[0.7, 0.79], [0.7, 0.8], [0.8, 0.9], [0.81, 0.9]].map(c => L.range({ ci95: c }));
out.read = [[-2, -1], [-1, 0], [0, 1], [1, 2]].map(L.reading);
out.none = L.place("batter", [P(1, 2, null)], P(1, 2, null), "act");
out.fold = ["José Ramírez", "J.T. Realmuto", "Pete Crow-Armstrong"].map(L.fold);
console.log(JSON.stringify(out));
