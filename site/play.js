/* One plate appearance as motion and as a plain sentence, without the page and without 3D (tested by tests/site_play_check.js).
 * Feet; x to the right as the catcher sees it, y from home plate to center field, z up. Times in seconds from the release (pitch) or the contact (ball). */
"use strict";
var Play = (() => {
  const G = 32.174, MPH = 1.46667, PLATE = 17 / 12, RAD = Math.PI / 180;
  // columns of a pitch in data/g/<pk>.json
  const P = { type: 0, mph: 1, x0: 2, z0: 3, vx: 4, vy: 5, vz: 6, ax: 7, ay: 8, az: 9, top: 10, bot: 11, ext: 12, call: 13, b: 14, s: 15 };
  /* Path of a tracked pitch: constant acceleration from the point 50 ft away, back to the hand and on to the plate. */
  function pitch(p) {
    const at = y => { const c = 50 - y, d = p[P.vy] * p[P.vy] - 2 * p[P.ay] * c; return (-p[P.vy] - Math.sqrt(d)) / p[P.ay]; };
    const t0 = at(60.5 - p[P.ext]), t1 = at(PLATE);
    const pos = t => { const u = Math.min(t, t1 - t0) + t0; return [p[P.x0] + p[P.vx] * u + p[P.ax] * u * u / 2, 50 + p[P.vy] * u + p[P.ay] * u * u / 2, p[P.z0] + p[P.vz] * u + p[P.az] * u * u / 2]; };
    return { T: t1 - t0, pos };
  }
  pitch.MPH = MPH;
  const SWING = "SWTFLXDEMO", swung = p => SWING.includes(p[P.call].replace(/\*/g, ""));

  /* A ballpark: an object of parks/<venue>.json (parks.js), or five distances from line to line when there is no such file.
   * Angles in radians, 0 = centre field, minus = left field; distances in feet from the plate. */
  const norm = d => ((d + 540) % 360) - 180, at = (l, i) => { const k = Math.max(0, Math.min(l.length - 1, i)), j = Math.floor(k); return l[j] + ((l[j + 1] ?? l[j]) - l[j]) * (k - j); };
  function fence(f, a) {
    const d = norm(a / RAD), k = Math.abs(d); if (f.d) return at(f.d, d + 180);
    if (k <= 45) { const i = Math.min(3, Math.floor((d + 45) / 22.5)), u = (d + 45) / 22.5 - i, s = (1 - Math.cos(Math.PI * u)) / 2; return f[i] + (f[i + 1] - f[i]) * s; }
    const e = d < 0 ? f[0] : f[4], o = (k - 45) * RAD;
    return k < 135 ? Math.min(e, 52 / Math.sin(o)) : 52 + 8 * (k - 135) / 45;
  }
  /* Height of the wall: as measured from line to line, a low one along foul ground. */
  const wall = (f, a) => { const d = norm(a / RAD); return Math.abs(d) > 45.5 ? 3.6 : f.h ? Math.max(3, f.h[Math.max(0, Math.min(90, Math.round(d + 45)))]) : 9; };
  /* The decks behind the wall at this angle, [feet beyond the wall, height] of the first and the last row. */
  const USUAL = [[-180, 180, [105, 35, 90], 0], [-50, 50, [75], 0]];
  function decks(f, a) {
    const d = norm(a / RAD), h = wall(f, a), l = f.look || {}; let q = null;
    for (const e of l.decks || USUAL) if (d >= e[0] && d <= e[1]) q = e;
    if (!q || !q[2][0]) return [];
    let [x, y, z] = q[2]; y = y || 0; z = z || 0; const need = x * 0.8 + y * 0.75 + z, room = f.o ? at(f.o, d + 180) - fence(f, a) - 8 : need;
    if (room > 14 && room < need) { const k = Math.max(0.4, room / need); x *= k; y *= k; z *= k; }
    const out = [[2, h, x, h + x * 0.4]]; let e = x, t = h + x * 0.4;
    if (y) { const s = e * 0.8, b = t + 9; out.push([s, b, s + y, b + y * 0.5]); e = s + y; t = b + y * 0.5; }
    if (z) { const s = e * (y ? 0.86 : 0.74), b = t + 11; out.push([s, b, s + z, b + z * 0.6]); }
    return out;
  }
  /* Highest seat (or the ground) this far beyond the wall. */
  const top = (f, a, x) => { let z = 0; for (const [d0, z0, d1, z1] of decks(f, a)) if (x >= d0 - 2 && x <= d1 + 10) z = Math.max(z, z0 + (z1 - z0) * Math.min(1, (x - d0) / (d1 - d0))); return z; };
  /* Where a ball that flies from (x0, z0) to (x1, z1) beyond the wall comes down: height of the seat or 0, or null while it is in the air. */
  function lands(f, a, x0, z0, x1, z1) {
    let r = null; for (const [d0, b, d1, t] of decks(f, a)) { const s = x => b + (t - b) * (x - d0) / (d1 - d0); if (x1 >= d0 && x1 <= d1 && z1 <= s(x1) && (x0 > d0 ? z0 >= s(x0) - 1.5 : z1 >= b - 5)) r = Math.max(r ?? 0, s(x1)); }
    return r != null ? r : z1 <= 0 ? 0 : null;
  }

  const GUESS = { ground_ball: [85, -6], bunt_grounder: [35, -25], line_drive: [92, 14], fly_ball: [90, 36], popup: [78, 60] };
  const AIR = new Set(["fly_ball", "line_drive", "popup"]);
  const HOLD = new Set(["field_out", "sac_fly", "double_play", "sac_fly_double_play"]);
  /* In the air from the measured speed, angle and distance: drag is chosen so that the ball comes down at the measured distance. */
  function arc(v, la, feet, z0) {
    const run = k => {
      const c = la > 8 ? 0.55 * k : 0, pts = [[0, 0, z0]]; let x = 0, z = z0, vx = v * MPH * Math.cos(la * RAD), vz = v * MPH * Math.sin(la * RAD), t = 0; const h = 0.02;
      while (z > 0 && t < 12) { const s = Math.hypot(vx, vz), ax = -k * s * vx - c * s * vz, az = -G - k * s * vz + c * s * vx; x += vx * h + ax * h * h / 2; z += vz * h + az * h * h / 2; vx += ax * h; vz += az * h; t += h; pts.push([t, x, z]); }
      const a = pts[pts.length - 2], b = pts[pts.length - 1], u = a[2] / (a[2] - b[2] || 1); pts[pts.length - 1] = [a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u, 0]; pts.vx = vx; return pts;
    };
    const end = q => q[q.length - 1][1];
    if (!feet) return run(0.0018);
    // three balls of the tournament cannot get that far at the rounded angle: the nearest angle that can
    for (let i = 0; i < 80 && end(run(0)) < feet; i++) la += la > 45 ? -0.25 : 0.25;
    let lo = 0, hi = 0.02; for (let i = 0; i < 40; i++) { const m = (lo + hi) / 2; if (end(run(m)) > feet) lo = m; else hi = m; }
    const q = run((lo + hi) / 2), s = feet / (end(q) || 1); q.forEach(p => { p[1] *= s; }); q.scale = s; return q;
  }
  /* A home run that never left the field: the batter ran all the way. */
  const inside = pl => !!pl.ip || !!(pl.h && pl.h[5] === "ground_ball" && pl.e === "home_run");
  /* The whole way of a batted ball: points [t, x, y, z], how it ended ("hr", "catch", "field") and whether speed and angle were measured. */
  function ball(pl, f) {
    const [mph, angle, feet, cx, cy, kind] = pl.h, g = GUESS[kind] || GUESS.line_drive, seen = mph != null && angle != null, hr = pl.e === "home_run" && !inside(pl);
    let a = Math.atan2(cx - 125.42, 198.27 - cy); const far = 2.5 * Math.hypot(cx - 125.42, 198.27 - cy), last = pl.ps[pl.ps.length - 1];
    if (hr) a = Math.max(-44, Math.min(44, a / RAD)) * RAD;
    const w = fence(f, a), z0 = last ? Math.max(0.8, Math.min(4.5, pitch(last).pos(9)[2])) : 2.5, sx = Math.sin(a), sy = Math.cos(a), out = [];
    const top0 = wall(f, a), v0 = seen ? mph : g[0]; let la = seen ? angle : g[1], to = (hr ? Math.max(feet || 0, w + 8) : feet) || (AIR.has(kind) ? Math.min(far, w - 4) || null : null), q = arc(v0, la, to, z0);
    // a home run goes over the real wall: a little farther (then higher) when the rounded numbers would put it into the wall
    if (hr) for (let i = 0; i < 60; i++) { const k = q.findIndex(p => p[1] >= w); if (k > 0 && q[k][2] > top0 + 1.5) break; if (i % 2) la += 0.7; else to += 4; q = arc(v0, la, to, z0); }
    const held = !hr && AIR.has(kind) && HOLD.has(pl.e);
    let how = "field", peak = 0;
    for (const [t, r, z] of q) {
      peak = Math.max(peak, z);
      if (hr && r > w && out.length) { const q = out[out.length - 1], s = lands(f, a, q[1] - w, q[2], r - w, z); if (s != null) { out.push([t, r, s + 0.5]); how = "hr"; break; } }
      if (!hr && r >= w - 1.5) { out.push([t, w - 1.5, z]); break; }
      out.push([t, r, z]);
      if (held && t > 0.25 && z <= 5 && out.length > 1 && z < out[out.length - 2][2]) { how = "catch"; break; }
    }
    // a ball that stays in comes down in front of the wall, or hits it below its top
    if (!hr && Math.abs(a) < 45.5 * RAD) { const e = out[out.length - 1]; const z = Math.max(0, ...out.filter(p => p[1] > w - 4).map(p => p[2])); if (e[1] >= w - 2 && z > top0 - 0.8) { const k = (top0 - 0.8) / z; for (const p of out) p[2] *= 1 - (1 - k) * Math.min(1, p[1] / (w - 4)) ** 3; } }
    if (hr) how = "hr"; else if (held) how = "catch";
    if (how === "field") {
      let [t, r, z] = out[out.length - 1];
      if (r >= w - 2 && z > 0.5) { const d = Math.sqrt(2 * z / G); for (let i = 1; i <= 12; i++) out.push([t + d * i / 12, r - 10 * i / 12, Math.max(0, z - G * (d * i / 12) ** 2 / 2)]); [t, r, z] = out[out.length - 1]; }
      const goal = Math.min(far, w - 6), v = Math.max(28, (seen ? mph : g[0]) * MPH * 0.72 * Math.cos((seen ? angle : g[1]) * RAD));
      if (goal > r + 1) { const d = goal - r, dur = Math.min(4.5, d / (v * 0.62)); for (let i = 1; i <= 40; i++) { const u = i / 40, s = u * (1.45 - 0.45 * u), hop = Math.abs(Math.sin(u * Math.PI * 3.5)) * Math.min(4, d / 25) * (1 - u) ** 1.5; out.push([t + dur * u, r + d * s, hop]); } }
    }
    const pts = out.map(([t, r, z]) => [t, r * sx, r * sy, z]);
    return { pts, T: pts[pts.length - 1][0], how, seen, peak, a, wall: w, pos: t => { const n = pts.length; if (t <= 0) return pts[0].slice(1); if (t >= pts[n - 1][0]) return pts[n - 1].slice(1); let l = 0, h = n - 1; while (h - l > 1) { const m = (l + h) >> 1; if (pts[m][0] <= t) l = m; else h = m; } const u = (t - pts[l][0]) / (pts[h][0] - pts[l][0] || 1); return [1, 2, 3].map(i => pts[l][i] + (pts[h][i] - pts[l][i]) * u); } };
  }

  const BASES = [[0, 0], [63.64, 63.64], [0, 127.28], [-63.64, 63.64], [0, 0]];
  const SPOT = { 1: [0, 60.5], 2: [0, -5], 3: [60, 92], 4: [36, 142], 5: [-60, 92], 6: [-38, 145], 7: [-135, 250], 8: [0, 312], 9: [135, 250] };
  const COVER = { 1: [3, 1, 4], 2: [6, 4], 3: [5, 6, 1], 4: [2, 1] };
  /* A runner's place at base position b (0 = home, 1.5 = between first and second, 4 = home again). */
  const along = b => { const i = Math.min(3, Math.floor(b)), u = b - i, p = BASES[i], q = BASES[i + 1]; return [p[0] + (q[0] - p[0]) * u, p[1] + (q[1] - p[1]) * u]; };
  /* What everybody does after the last pitch: who fields the ball, the throws, and when each runner leaves and arrives. */
  function field(pl, f) {
    const walk = !pl.h, b = pl.h ? ball(pl, f) : null, who = b ? Number(String(pl.h[6] || 8)[0]) : 0, throws = [], runs = [], outs = {};
    let t = b ? b.T : 0, from = b ? b.pts[b.pts.length - 1].slice(1) : null;
    if (b && b.how === "field") {
      const q = pl.r.filter(r => r[2] === 0 && r[3]).sort((x, y) => y[3] - x[3] || y[1] - x[1]); let has = who;
      for (const r of q) {
        const c = COVER[r[3]].find(k => k !== has) || has, to = [...BASES[r[3]], 4.5], start = Math.max(t + (throws.length ? 0.35 : 0.55), r[1] === 0 && r[3] === 1 ? 0 : 0), d = Math.hypot(to[0] - from[0], to[1] - from[1]), dur = Math.max(0.25, d / 105);
        throws.push({ t: start, T: dur, from: [from[0], from[1], 5], to, by: has, at: c, hop: Math.min(9, d / 18) }); t = start + dur; from = to; has = c; outs[r[0]] = t;
      }
    }
    for (const r of pl.r) {
      const batter = r[1] === 0, caught = b && b.how === "catch", stay = r[2] === r[1] && !batter;
      if (stay) { runs.push({ id: r[0], from: r[1], to: r[1], t: 0, T: 0.01, out: false }); continue; }
      const out = r[2] === 0, to = out ? r[3] || r[1] + 1 : r[2], n = Math.max(0.3, to - r[1]);
      if (!b && out && batter) continue;                          // strikeout: the batter does not run
      if (!b && out) { const s = 0.05, T = n * 3.6, to3 = [...BASES[r[3] || Math.min(3, r[1] + 1)], 3]; throws.push({ t: 0.75, T: s + T - 0.85, from: [0, -4, 5], to: to3, by: 2, at: COVER[r[3]] ? COVER[r[3]][0] : 6, hop: 7 }); runs.push({ id: r[0], from: r[1], to, t: s, T, out, stop: s + T }); continue; }   // a runner caught: the catcher throws
      let s = walk ? 0.8 : batter ? 0.35 : 0.1, T = n * (walk ? 5 : b.how === "hr" ? 4.3 : 3.45);
      if (caught && batter) { runs.push({ id: r[0], from: 0, to: 0.9, t: s, T: 4.2, out: true, stop: b.T }); continue; }
      if (caught && !batter) { s = b.T + 0.15; T = n * 3.5; }
      if (outs[r[0]]) T = Math.max(1.2, outs[r[0]] + 0.22 - s);
      runs.push({ id: r[0], from: r[1], to, t: s, T, out, stop: outs[r[0]] ? s + T : null });
    }
    const last = Math.max(b ? b.T : 0, t, ...runs.filter(r => !walk && !(b && b.how === "hr")).map(r => (r.stop || r.t + r.T)));
    return { ball: b, who, throws, runs, T: walk ? (throws.length ? last + 0.6 : runs.some(r => r.from !== r.to) ? 3 : 1.4) : b.how === "hr" ? b.T + 3 : last + 0.4 };
  }

  // ---------- words ----------
  const own = (pl, s) => [s[pl.b], s[1 - pl.b]], runsIn = pl => pl.s[0] + pl.s[1] - pl.s0[0] - pl.s0[1];
  /* What the runs of this plate appearance changed: first, tie, ahead, turn, closer, more; null without a run. */
  function change(pl) {
    if (!runsIn(pl)) return null;
    const a = own(pl, pl.s0), z = own(pl, pl.s), d0 = a[0] - a[1], d1 = z[0] - z[1];
    return !a[0] && !a[1] ? "first" : d1 === 0 ? "tie" : d0 < 0 && d1 > 0 ? "turn" : d0 === 0 ? "ahead" : d1 < 0 ? "closer" : "more";
  }
  const before = pl => pl.r.map(r => r[1]).filter(Boolean).sort();
  /* Runs that came in earlier during the same plate appearance (steal of home, wild pitch): not shown by the last pitch. */
  const early = pl => runsIn(pl) - pl.r.filter(r => r[2] === 4).length;
  const last = (plays, i) => i === plays.length - 1;
  return { P, pitch, swung, fence, wall, decks, top, lands, inside, arc, ball, field, along, BASES, SPOT, change, before, early, runsIn, own, last };
})();
if (typeof module !== "undefined") module.exports = Play;
