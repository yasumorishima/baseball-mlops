/* Every scored player as a ball: it lands to the right when the season was better than the forecast, to the left
 * when it was worse. Yellow = within `near` piles of the middle. One board, or two (this forecast and the standard method) with the same players. */
import { open } from "./stand.js";
const R = 0.2, G = 0.42; // ball radius, distance between balls
/* off: how far each player ended from the forecast (right = better), bin: width of a pile. -> pile number and place in it */
export function piles(off, bin) { const n = new Map(); return off.map(v => { const k = Math.round(v / bin), i = n.get(k) || 0; n.set(k, i + 1); return { k, i }; }); }
export function board(host, sets, o) {
  const DEEP = o.deep, slim = host.clientWidth < 520, all = sets.map(s => piles(s.off, o.bin)), K = Math.max(...all.flat().map(q => Math.abs(q.k))), top = Math.ceil(Math.max(...all.flat().map(q => q.i + 1)) / DEEP) * G, n = sets[0].off.length, FALL = 0.75, POUR = 4.6, dur = POUR + FALL + 0.3, wide = (2 * K + 1) * G + 0.9;
  const order = Array.from({ length: n }, (_, i) => i).sort((a, b) => ((a * 7919) % n) - ((b * 7919) % n) || a - b), start = []; order.forEach((p, i) => { start[p] = i / n * POUR; });
  // the balls of one pile land from the bottom up
  const slot = all.map(set => { const by = new Map(), at = []; order.forEach(p => { const k = set[p].k, i = by.get(k) || 0; by.set(k, i + 1); at[p] = [k * G, 0.18 + R + Math.floor(i / DEEP) * G, ((i % DEEP) - (DEEP - 1) / 2) * G]; }); return at; });
  let sel = o.sel;
  const P = open(host, {
    dur, text: o.text, parks: o.parks, names: sets.length > 1 ? sets.map(s => s.name) : [], across: slim ? 1 : sets.length, aspect: slim ? (sets.length > 1 ? 0.62 : 1.02) : Math.max(2.1, host.clientWidth / 480), say: t => (t < dur - 0.05 ? o.say : ""), cam: { look: [0, top * 0.5 + (slim ? 0.1 : 0.4), 0], a: 0, up: 0.16, wide, tall: top + 2.4, sway: 0.12 },
    build(T, { lam, flat, clamp }) {
      const m4 = new T.Matrix4(), geo = new T.SphereGeometry(R, 14, 10), meshes = [], tags = [], C = { mid: new T.Color("#ffc857"), up: new T.Color("#4fa3f0"), dn: new T.Color("#e07a4a"), sel: new T.Color("#ffffff") };
      const rows = sets.map((s, b) => {
        const g = new T.Group(), base = new T.Mesh(new T.BoxGeometry(wide - 0.3, 0.16, DEEP * G + 0.5), lam("#a9683f")); base.position.y = 0.08; g.add(base);
        const zero = new T.Mesh(new T.BoxGeometry(G * (2 * o.near + 1), 0.03, DEEP * G + 1.3), flat("#ffc857")); zero.position.set(0, 0.17, 0); g.add(zero);
        const mesh = new T.InstancedMesh(geo, new T.MeshLambertMaterial(), n); mesh.frustumCulled = false; s.off.forEach((_, i) => mesh.setColorAt(i, Math.abs(all[b][i].k) <= o.near ? C.mid : all[b][i].k > 0 ? C.up : C.dn)); g.add(mesh); meshes.push(mesh);
        const mark = new T.Mesh(new T.SphereGeometry(R * 1.35, 20, 14), flat("#ffffff")); mark.material.depthTest = false; mark.renderOrder = 9; // seen through the balls in front of it
        g.add(mark); mesh.userData.mark = mark;
        const ax = (x, h, c) => tags.push({ row: b, below: true, cls: `ax ${c || ""}`, html: h, at: () => [x, 0, DEEP * G / 2 + 0.5] }); ax(-K * G * 0.62, o.axis[0], "dn"); ax(0, o.axis[1], "mid"); ax(K * G * 0.62, o.axis[2], "up");
        tags.push({ row: b, cls: "who", html: "<b></b>", at: t => (sel == null || t < start[sel] + FALL ? null : [slot[b][sel][0], slot[b][sel][1] + 0.5, slot[b][sel][2]]), text: () => (sel == null ? "" : o.who(b, sel)) });
        return g;
      });
      const at = t => meshes.forEach((mesh, b) => { for (let i = 0; i < n; i++) { const [x, y, z] = slot[b][i], u = clamp((t - start[i]) / FALL, 0, 1), h = t < start[i] ? -50 : y + (top + 5 - y) * (1 - u * u); m4.makeTranslation(x, h, z); mesh.setMatrixAt(i, m4); if (i === sel) mesh.userData.mark.position.set(x, h, z); } mesh.instanceMatrix.needsUpdate = true; mesh.userData.mark.visible = sel != null && t >= start[sel]; });
      return { rows, tags, at, slot, all, top, start, pick: (ray, b) => { meshes[b].computeBoundingSphere(); const q = ray.intersectObject(meshes[b])[0]; if (q) { sel = q.instanceId; at(P.t); o.onPick(sel); } } };
    },
  });
  P.choose = i => { sel = i; P.B.at(P.t); P.redraw(); }; P.picked = () => sel; return P;
}
