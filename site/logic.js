/* What the pages conclude from the data (no DOM; also run in Node by tests/test_site_front.py). */
"use strict";
const MLBLogic = (() => {
  const ROLES = ["batter", "pitcher"];
  // how much better than predicted a player was: wOBA up is good, xFIP down is good
  const gain = (role, p) => (p.act == null ? null : role === "batter" ? p.act - p.pred : p.pred - p.act);
  const better = (role, a, b) => (role === "batter" ? b - a : a - b);      // < 0: a comes first
  const inside = p => p.act >= p.lo && p.act <= p.hi;
  /* An 80% range: its hit rate can be told from 80% only when the interval leaves 80% out. */
  const range = c => (c.ci95[1] < 0.8 ? "narrow" : c.ci95[0] > 0.8 ? "wide" : "ok");
  const reading = ci => (ci[1] < 0 ? "better" : ci[0] > 0 ? "worse" : "indistinguishable");   // miss minus the standard method's miss
  const SORTS = ["pred", "act", "up", "down", "near"];
  function sorted(role, rows, key) {
    const r = key === "pred" ? rows.slice() : rows.filter(p => p.act != null), g = p => gain(role, p);
    const f = { pred: (a, b) => better(role, a.pred, b.pred), act: (a, b) => better(role, a.act, b.act), up: (a, b) => g(b) - g(a), down: (a, b) => g(a) - g(b),
      near: (a, b) => Math.abs(g(a)) - Math.abs(g(b)) }[key];
    return r.sort((a, b) => f(a, b) || a.id - b.id);
  }
  // place among the scored players; equal values share a place
  function place(role, rows, p, key) {
    const pool = rows.filter(q => q.act != null);
    return p.act == null ? null : { rank: 1 + pool.filter(q => better(role, q[key], p[key]) < 0).length, n: pool.length };
  }
  const fold = s => String(s).normalize("NFKD").replace(/[\u0300-\u036f]/g, "").replace(/[\s.'\u30fb-]/g, "").toLowerCase();
  const wins = years => years.filter(y => y.ml < y.marcel).length;
  return { ROLES, SORTS, gain, inside, range, reading, sorted, place, fold, wins };
})();
if (typeof module !== "undefined") module.exports = MLBLogic;
