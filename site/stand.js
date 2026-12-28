/* The 3D stand of the forecast sites: ballpark, camera, tags, play bar. three.js r170 (MIT) is in vendor/.
 * The same file in npb-prediction and baseball-mlops: change both copies together.
 * open(host, {build(T, tools) -> {rows: [Group], at(t), tags, ...}, dur, across, aspect, cam, text}): a picture that plays once.
 * parks: the real ballpark of each picture (Parks.get), or nothing; P.park(i, f) changes it. UNIT feet of the ballpark = 1 here.
 * fit: a class for the picture where two stand side by side in little room: "pair" (smaller labels) or "duo" (a phone: smaller still, the ballpark at the bottom).
 * Every group of `rows` is a picture of its own; `across` of them stand side by side. */
import * as T from "./vendor/three.module.min.js";
import { backdrop } from "./backdrop.js";
const clamp = (v, a, b) => Math.max(a, Math.min(b, v)), rnd = (n => () => (n = (n * 16807) % 2147483647) / 2147483647)(20260401);
const lam = (color, o) => new T.MeshLambertMaterial({ color, ...o }), flat = (color, o) => new T.MeshBasicMaterial({ color, ...o });
const ease = u => { u = clamp(u, 0, 1); return u * u * (3 - 2 * u); };
export const tools = { clamp, ease, lam, flat, rnd };
function canvas(w, h, draw) { const c = document.createElement("canvas"); c.width = w; c.height = h; draw(c.getContext("2d"), w, h); const t = new T.CanvasTexture(c); t.colorSpace = T.SRGBColorSpace; t.anisotropy = 8; return t; }
const sky = (a, b, c0, m) => canvas(4, 256, (c, w, h) => { const g = c.createLinearGradient(0, 0, 0, h); g.addColorStop(0, a); g.addColorStop(m, b); g.addColorStop(1, c0); c.fillStyle = g; c.fillRect(0, 0, w, h); });
// the ballpark follows the page: night game on the dark page, day game on the light one
const day = () => document.documentElement.dataset.theme === "light";
const UNIT = 5; let R = null, now = null;
function light() { const d = day(), { s, sun, up, tint } = R; s.background = d ? R.noon : R.dusk; R.real.light(d); up.intensity = d ? 2.6 : 2; sun.intensity = d ? 2.6 : 2; tint.forEach(([m, a, b, x, y]) => { m.color.set(d ? b : a); if (x) m.map = d ? x : y; }); if (now && now.redraw) now.redraw(); }
addEventListener("themechange", () => { if (R) light(); });
function world() {
  if (R) return R;
  const r = new T.WebGLRenderer({ antialias: true, powerPreference: "high-performance" }), s = new T.Scene(); r.setPixelRatio(Math.min(devicePixelRatio || 1, 2));
  s.fog = new T.Fog("#1b3a34", 70, 200); const usual = new T.Group(); s.add(usual);
  const up = new T.HemisphereLight("#e8efff", "#58634c", 2); s.add(up); const a = new T.DirectionalLight("#fff3d8", 2); a.position.set(-18, 40, 34); s.add(a); const b = new T.DirectionalLight("#8fb4ff", 1); b.position.set(24, 20, -30); s.add(b);
  const grass = canvas(512, 512, (c, w, h) => { c.fillStyle = "#2f7a3b"; c.fillRect(0, 0, w, h); c.fillStyle = "#2a6f36"; c.fillRect(0, 0, w / 2, h); for (let i = 0; i < 9000; i++) { c.fillStyle = i % 2 ? "rgba(255,255,255,.03)" : "rgba(0,0,0,.05)"; c.fillRect(rnd() * w, rnd() * h, 1, 2); } }); grass.wrapS = grass.wrapT = T.RepeatWrapping; grass.repeat.set(16, 16);
  const f = new T.Mesh(new T.CircleGeometry(130, 48), lam("#fff", { map: grass })); f.rotation.x = -Math.PI / 2; f.position.y = -0.03; usual.add(f);
  const stands = base => { const x = canvas(1024, 256, (c, w, h) => { c.fillStyle = base; c.fillRect(0, 0, w, h); const k = ["#e9e4da", "#c9d3e6", "#d4574c", "#3f6fc4", "#f0c14b", "#8d99b3", "#5b6780"]; for (let y = 6; y < h; y += 13) for (let x = 3; x < w; x += 8) { if (rnd() < 0.15 || x % 256 < 12) continue; c.fillStyle = "#b98f70"; c.fillRect(x + 2, y - 1, 3, 3); c.fillStyle = k[Math.floor(rnd() * k.length)]; c.fillRect(x, y + 2, 7, 7); } }); x.wrapS = T.RepeatWrapping; x.repeat.set(9, 1); return x; }, crowd = stands("#141c30"), noonCrowd = stands("#8b97ad");
  const tint = [], ring = (r0, r1, z0, z1, m, d) => { if (d) tint.push([m, `#${m.color.getHexString()}`, d, m.map && noonCrowd, m.map]); const q = new T.Mesh(new T.CylinderGeometry(r1, r0, z1 - z0, 72, 1, true), m); q.position.y = (z0 + z1) / 2; usual.add(q); }, B = { side: T.BackSide, fog: false };
  ring(118, 118, 0, 9, flat("#17406b", B), "#1f5f9e"); ring(118.1, 118.6, 9, 9.7, flat("#ffd23f", B)); ring(119, 152, 9.6, 40, flat("#666f86", { ...B, map: crowd }), "#e6e9f0"); ring(152, 152, 40, 45, flat("#1f3157", B), "#5b7fb0"); ring(152, 185, 45, 72, flat("#454e65", { ...B, map: crowd }), "#c9d0dd");
  R = { r, s, up, sun: a, tint, dusk: sky("#0a1022", "#1a2c55", "#101a33", 0.55), noon: sky("#3585d6", "#79b6ec", "#bfdff5", 0.55), cam: new T.PerspectiveCamera(32, 1.6, 0.3, 2400), el: r.domElement, real: backdrop(s, UNIT, [0, 105], usual) }; light(); return R;
}
// fog and sky go with the ballpark that is shown
function ground(f) { const d = day(), g = R.s.fog; R.real.show(f || null); g.near = f ? 1400 / UNIT : 70; g.far = f ? 9000 / UNIT : 200; g.color.set(f ? (d ? "#b9dcf4" : "#24406c") : d ? "#8fc4a0" : "#1b3a34"); }
export function close() { if (now) { now.over = true; now = null; } }
export function open(host, o) {
  close(); const { r, s, cam, el } = world(), P = now = { over: false, t: 0, on: true, yaw: 0, up: 0 }, live = new T.Group(), x = o.text; if (P.live !== live) s.children.filter(c => c.userData.live).forEach(c => { c.traverse(m => { if (m.geometry) m.geometry.dispose(); if (m.material) [].concat(m.material).forEach(q => { if (q.map) q.map.dispose(); q.dispose(); }); }); s.remove(c); });
  live.userData.live = true; s.add(live);
  host.innerHTML = `<div class="view3${o.fit ? ` ${o.fit}` : ""}" style="aspect-ratio:${o.aspect}"><div class="tags3" aria-hidden="true"></div><p class="cap3" hidden></p>${(o.names || []).map((n, i) => `<b class="lg3" data-i="${i}">${n}</b>`).join("")}${o.parks ? o.parks.map((_, i) => `<span class="pk3" data-i="${i}" hidden></span>`).join("") : ""}</div><div class="ctl3"><button type="button" data-c="play"></button><input type="range" min="0" max="1000" value="0" data-c="seek"></div>`;
  const view = host.firstChild, box = view.querySelector(".tags3"), cap = view.querySelector(".cap3"), pp = host.querySelector("[data-c=play]"), sk = host.querySelector("[data-c=seek]"); sk.setAttribute("aria-label", x.seek); view.prepend(el);
  const slim = () => view.clientWidth < 520, B = o.build(T, tools, slim()), rows = B.rows; rows.forEach(g => live.add(g)); const nx = Math.min(o.across || 1, rows.length), duo = view.classList.contains("duo"), ny = Math.ceil(rows.length / nx), W = () => view.clientWidth / nx, Hh = () => view.clientHeight / ny;
  const tags = B.tags.map(q => { const e = document.createElement(q.href ? "a" : "span"); if (q.href) { e.href = q.href; e.tabIndex = -1; } if (q.tap) e.onclick = v => { v.preventDefault(); q.tap(); }; e.className = q.cls || ""; e.innerHTML = q.html; box.append(e); return e; });
  const size = () => { view.querySelectorAll(".lg3").forEach((e, i) => { e.style.transform = `translate(${(i % nx + 1) * W() - e.offsetWidth - (duo ? 6 : 12)}px,${Math.floor(i / nx) * Hh() + (duo ? 28 : 12)}px)`; }); const w = view.clientWidth, h = view.clientHeight; r.setSize(w, h, false); cam.aspect = W() / Hh(); cam.updateProjectionMatrix(); };
  const spot = (p, i) => { const v = new T.Vector3(...p).project(cam), h = Hh(), w = W(); return [((v.x + 1) / 2 + i % nx) * w, ((1 - v.y) / 2 + Math.floor(i / nx)) * h]; };
  const draw = () => {
    const c = o.cam, H = Math.tan(cam.fov * Math.PI / 360), d = Math.max(c.wide / 2 / (H * cam.aspect), c.tall / 2 / H) * 1.03, a = c.a + P.yaw + (c.sway || 0) * Math.sin(P.t / o.dur * Math.PI), u = clamp(c.up + P.up, 0.02, 1.4), L = c.look; cam.position.set(L[0] + d * Math.sin(a) * Math.cos(u), L[1] + d * Math.sin(u), L[2] + d * Math.cos(a) * Math.cos(u)); const eye = cam.position.clone();
    const w = W(), h = Hh(); r.setScissorTest(rows.length > 1); rows.forEach((g, i) => { rows.forEach(q => { q.visible = q === g; }); ground(P.parks && P.parks[i]); cam.position.copy(eye); R.real.eye(cam.position); cam.lookAt(...L); cam.updateMatrixWorld(); const cx = i % nx, cy = Math.floor(i / nx), y = (ny - 1 - cy) * h, gx = cx ? 3 : 0; r.setViewport(cx * w, y, w, h); r.setScissor(cx * w + gx, y, w - gx, h - (cy ? 3 : 0)); r.render(s, cam); });
    B.tags.forEach((q, i) => { const e = tags[i], z = q.at(P.t); e.classList.toggle("end", P.t >= o.dur - 0.05); if (q.on) e.classList.toggle("on", q.on()); if (q.text) { const n = q.text(P.t); if (e.dataset.n !== n) { e.dataset.n = n; e.lastChild.textContent = n; } } e.hidden = !z; if (!z) return; const [X, Y] = spot(z, q.row || 0), k = e.offsetWidth; e.style.transform = `translate(${clamp(X - k / 2, (q.row || 0) % nx * w + 3, ((q.row || 0) % nx + 1) * w - k - 3)}px,${q.below ? Y + (q.low || 0) : Y - e.offsetHeight}px)`; });
    const c1 = o.say ? o.say(P.t) : ""; cap.hidden = !c1; cap.textContent = c1;
  };
  const icon = () => { const end = P.t >= o.dur; const say = P.on && !end ? x.pause : end ? x.again : x.play; if (pp.dataset.say !== say) { pp.dataset.say = say; pp.innerHTML = `<span aria-hidden="true">${P.on && !end ? "⏸" : end ? "↻" : "▶"}</span><span>${say}</span>`; } };
  const put = t => { P.t = clamp(t, 0, o.dur); B.at(P.t); sk.value = Math.round(P.t / o.dur * 1000); draw(); icon(); };
  pp.onclick = () => { if (P.t >= o.dur) { P.t = 0; P.on = true; } else P.on = !P.on; icon(); }; sk.oninput = () => { P.on = false; put(sk.value / 1000 * o.dur); };
  let g = null; el.style.touchAction = "pan-y"; el.onpointerdown = e => { g = [e.clientX, e.clientY, 0]; el.setPointerCapture(e.pointerId); }; el.onpointercancel = () => { g = null; };
  el.onpointermove = e => { if (!g) return; const dx = e.clientX - g[0], dy = e.clientY - g[1]; g = [e.clientX, e.clientY, g[2] + Math.abs(dx) + Math.abs(dy)]; P.yaw = clamp(P.yaw - dx * 0.006, -1.3, 1.3); if (e.pointerType === "mouse") P.up = clamp(P.up + dy * 0.004, -0.3, 0.9); draw(); };
  el.onpointerup = e => { const tap = g && g[2] < 6; g = null; if (tap && B.pick) { const q = view.getBoundingClientRect(), h = Hh(), w = W(), cy = clamp(Math.floor((e.clientY - q.top) / h), 0, ny - 1), cx = clamp(Math.floor((e.clientX - q.left) / w), 0, nx - 1), i = cy * nx + cx, ray = new T.Raycaster(); ray.setFromCamera(new T.Vector2((e.clientX - q.left - cx * w) / w * 2 - 1, 1 - (e.clientY - q.top - cy * h) / h * 2), cam); if (i < rows.length) { B.pick(ray, i); draw(); } } };
  const ro = new ResizeObserver(() => { if (!P.over) { size(); if (P.sign) P.sign(); draw(); } }); ro.observe(view); size();
  let seen = true, was = performance.now(); const io = new IntersectionObserver(e => { seen = e[0].isIntersecting; }); io.observe(view);
  if (matchMedia("(prefers-reduced-motion: reduce)").matches) put(o.dur); else put(0);
  const step = n => { if (P.over || !view.isConnected) { ro.disconnect(); io.disconnect(); return; } const dt = Math.min(0.05, (n - was) / 1000); was = n; if (seen && P.on && P.t < o.dur) put(P.t + dt); requestAnimationFrame(step); }; requestAnimationFrame(step);
  const parks = P.parks = (o.parks || []).slice(), sign = () => view.querySelectorAll(".pk3").forEach((e, i) => { const f = parks[i]; e.hidden = !f; e.textContent = f ? `📍 ${document.documentElement.lang === "ja" ? f.ja : f.n}` : ""; const lg = (o.names || []).length, left = lg && slim() && !duo; e.style.transform = duo ? `translate(${i % nx * W() + 6}px,${(Math.floor(i / nx) + 1) * Hh() - e.offsetHeight - 3}px)` : `translate(${left ? 10 : (i % nx + 1) * W() - e.offsetWidth - 12}px,${Math.floor(i / nx) * Hh() + (left ? 14 : lg || slim() ? 42 : 12)}px)`; });
  P.park = (i, f) => { parks[i] = f; sign(); draw(); }; P.sign = sign; sign(); draw(); view.dataset.ready = "1"; P.B = B; P.dur = o.dur; P.redraw = draw; P.seek = z => { P.on = false; put(z * o.dur); }; globalThis.show3d = () => (now === P ? P : null); return P;
}
