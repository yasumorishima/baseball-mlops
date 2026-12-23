/* A real ballpark (park.js, parks/) around the picture of a forecast or a swing. No ballpark: the usual one of the page stays.
 * The same file in npb-prediction, baseball-mlops and mlb-bat-tracking-dashboard: change all copies together.
 * clear: the picture has plates of its own; the ballpark's plate is left out and its foul lines start that many feet away.
 * unit: feet per unit of the picture; at: the point of the field (feet from the plate: right, to centre field) where the picture stands. */
import * as T from "./vendor/three.module.min.js";
import { build } from "./park.js";
const Q = window.Play, KEEP = 3;
export function backdrop(scene, unit, at, usual, clear = 0) {
  const made = new Map(); let now = null, d = false;
  const paint = b => { for (const [m, a, z, k] of b.tint) { if (k === "glow") { m.visible = !d; continue; } m.color.set(d ? z : a); if (k === "lit") m.emissiveIntensity = d ? 0 : 0.85; } };
  const drop = b => { b.g.traverse(o => { if (o.geometry) o.geometry.dispose(); if (o.material) o.material.dispose(); }); (b.g.userData.own || []).forEach(t => t.dispose()); scene.remove(b.g); };
  return {
    show(f) {
      if (f && !made.has(f.key)) {
        const g = new T.Group(), b = { ...build(g, f), g, f }; if (clear) g.traverse(o => { if (o.name === "plate") o.visible = false; if (o.name === "line") { const l = o.geometry.parameters.height, k = (l - clear) / l; o.scale.y = k; o.position.x *= (l + clear) / l; o.position.z *= (l + clear) / l; } });
        g.scale.setScalar(1 / unit); g.position.set(-at[0] / unit, -0.02, at[1] / unit); scene.add(g); made.set(f.key, b); paint(b);
        for (const [k, o] of made) if (made.size > KEEP && o !== b && o !== now) { drop(o); made.delete(k); }
      }
      now = f ? made.get(f.key) : null; for (const b of made.values()) b.g.visible = b === now; usual.visible = !now;
    },
    light(day) { d = day; for (const b of made.values()) paint(b); },
    /* The eye stays above the seats it passes over, and looks in from above when it is over a roof. */
    eye(p) {
      if (!now) return; const x = p.x * unit + at[0], y = at[1] - p.z * unit, a = Math.atan2(x, y), r = Math.hypot(x, y), w = Q.fence(now.f, a);
      if (r > w - 2) p.y = Math.max(p.y, (Math.max(Q.wall(now.f, a) + 6, Q.top(now.f, a, r - w) + 9)) / unit); if (now.ceiling) now.ceiling.visible = p.y * unit < now.ceiling.userData.h;
    },
    get park() { return now && now.f; },
  };
}
