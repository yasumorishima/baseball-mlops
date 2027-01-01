// Light and dark mode: every text of every page can be read in both (contrast 4.5, large text 3), the button, the memory
// and the device setting work, the ballpark turns to day / night. The same file in the five site repositories: change all together.
// NODE_PATH=$(npm root -g) node tests/site_theme_check.js [url | local]   (local = the files of site/ on top of the published data)
const { chromium } = require('playwright'), fs = require('fs'), path = require('path');
const SITES = {
  'npb-prediction': ['', '#team/阪神', '#players/bat?p=近藤健介.ソフトバンク', '#players/pit', '#players/new', '#past/2023', '#how'],
  'baseball-mlops': ['', '#result/pitcher', '#players/batter?p=660271', '#players/pitcher', '#past', '#how'],
  'mlb-bat-tracking-dashboard': ['', '#compare?v3=angle', '#compare?k=pit', '#rank', '#rank?k=pit', '#team', '#team?v=build', '#wbc'],
  'mlb-win-probability': ['#home', '#review', '#review/776147', '#review/776147/30', '#calc'],
  'wbc-scouting': ['', '#players',  '#teams', '#team/JPN', '#player/660271', '#game/788097', '#how'],
};
const site = path.join(__dirname, '..', 'site'), name = Object.keys(SITES).find(k => fs.readFileSync(path.join(__dirname, '..', 'README.md'), 'utf8').includes(`yasumorishima.github.io/${k}/`) && __dirname.includes(k)), LIVE = `https://yasumorishima.github.io/${name}/`, arg = process.argv[2], U = arg && arg !== 'local' ? arg : LIVE, SHOTS = process.argv[3];
let n = 0, bad = 0; const ok = (c, m) => { n++; if (!c) { bad++; console.log('NG', m); } };
const read = () => { // in the page: text whose contrast is too low
  const cv = document.createElement('canvas').getContext('2d', { willReadFrequently: true }), rgba = c => { cv.clearRect(0, 0, 1, 1); cv.fillStyle = c; cv.fillRect(0, 0, 1, 1); const d = cv.getImageData(0, 0, 1, 1).data; return [d[0], d[1], d[2], d[3] / 255]; };
  const over = (a, b) => [0, 1, 2].map(i => a[i] * a[3] + b[i] * (1 - a[3])).concat(1), lum = c => { const f = c.slice(0, 3).map(v => (v /= 255) <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4); return 0.2126 * f[0] + 0.7152 * f[1] + 0.0722 * f[2]; };
  const out = new Map(), w = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT); let seen = 0;
  while (w.nextNode()) {
    const t = w.currentNode.data.trim(), e = w.currentNode.parentElement; if (!t || /^[☀️🌙▶⏸↻\s]+$/u.test(t) || e.closest('script,style,option,[hidden]') || !e.checkVisibility({ opacityProperty: true, visibilityProperty: true }) || e.closest('button:disabled')) continue;
    const s = getComputedStyle(e), svg = e.namespaceURI.includes('svg'), st = []; let pic = false;
    for (let p = e; p; p = p.parentElement) { const c = getComputedStyle(p), b = rgba(c.backgroundColor); if (p.matches('.view, .view3') || (svg && p.matches('.mini, .fld')) || c.backgroundImage !== 'none') { pic = true; if (b[3] === 0 || !st.length) break; } if (b[3]) st.push(b); if (b[3] === 1) break; }
    if (pic && !st.some(b => b[3] > 0.55)) continue; // written on the picture itself: looked at by eye
    if (svg && (e.closest('.mk') || s.paintOrder.startsWith('stroke'))) continue;
    let bg = pic ? [60, 110, 70, 1] : [255, 255, 255, 1]; for (const b of st.reverse()) bg = over(b, bg);
    let op = 1; for (let p = e; p; p = p.parentElement) op *= +getComputedStyle(p).opacity; const f0 = rgba(svg ? s.fill : s.color); f0[3] *= op; const f = over(f0, bg), a = lum(f), b = lum(bg), k = (Math.max(a, b) + 0.05) / (Math.min(a, b) + 0.05), px = parseFloat(s.fontSize), big = px >= 24 || (px >= 18.6 && +s.fontWeight >= 700); seen++;
    if (k < (big ? 3 : 4.5)) out.set(`${e.tagName.toLowerCase()}.${e.getAttribute('class') || ''} < ${e.parentElement.tagName.toLowerCase()}.${e.parentElement.getAttribute('class') || ''}`, `${k.toFixed(2)} "${t.slice(0, 18)}" ${svg ? s.fill : s.color} on ${bg.slice(0, 3).map(Math.round)}`);
  }
  return { seen, low: [...out] };
};
(async () => {
  const b = await chromium.launch(), make = async o => { const c = await b.newContext(o); if (arg === 'local') await c.route(LIVE + '**', r => { const f = path.join(site, decodeURIComponent(new URL(r.request().url()).pathname.replace(`/${name}/`, '')) || 'index.html'); return fs.existsSync(f) && fs.statSync(f).isFile() ? r.fulfill({ path: f }) : r.continue(); }); const p = await c.newPage(); p.on('pageerror', e => ok(false, 'error ' + e.message)); return p; };
  const theme = p => p.evaluate(() => document.documentElement.dataset.theme), bg = p => p.evaluate(() => getComputedStyle(document.body).backgroundColor);
  await Promise.all(['light', 'dark'].map(async t => {
    for (const [w, h] of [[1280, 900], [390, 844]]) {
      const p = await make({ viewport: { width: w, height: h }, colorScheme: t }); let i = 0;
      for (const u of SITES[name]) {
        await p.goto(U + u); await p.reload(); await p.waitForSelector('main h1, main h2', { timeout: 30000 }); await p.waitForLoadState('networkidle').catch(() => {}); await p.waitForTimeout(700);
        await p.evaluate(() => document.querySelectorAll('details').forEach(d => { d.open = true; })); await p.waitForTimeout(150);
        const r = await p.evaluate(read); ok(r.seen > 8 && !r.low.length, `${t} ${w} ${u || 'first'} (${r.seen}) ${r.low.map(q => q.join(' : ')).join('\n     ')}`); ok(await theme(p) === t, 'follows the device ' + t);
        ok(await p.evaluate(() => { const r = document.querySelector('#theme').getBoundingClientRect(), l = document.querySelector('.lang').getBoundingClientRect(); return document.documentElement.scrollWidth <= innerWidth && r.width >= 34 && r.height >= 30 && r.right <= l.left && Math.abs(r.top + r.height / 2 - l.top - l.height / 2) < 8; }), `button in the head, no sideways scroll ${t} ${w} ${u}`);
        if (SHOTS) await p.screenshot({ path: `${SHOTS}/${t}_${w}_${i++}.png` });
      }
      await p.context().close();
    }
  }));
  // the button: changes at once, is kept, wins over the device; without a pick the page follows the device while open
  const p = await make({ viewport: { width: 1280, height: 900 }, colorScheme: 'dark' }); await p.goto(U); await p.waitForSelector('#theme'); const d = await bg(p); await p.emulateMedia({ colorScheme: 'light' }); await p.waitForTimeout(200); ok(await theme(p) === 'light', 'device changes while open'); await p.emulateMedia({ colorScheme: 'dark' }); await p.waitForFunction(() => document.documentElement.dataset.theme === 'dark');
  ok((await p.getAttribute('#theme', 'aria-label')) === 'ライトモードにする', 'label'); await p.click('#theme'); const l = await bg(p); ok(await theme(p) === 'light' && l !== d && (await p.getAttribute('#theme', 'aria-label')) === 'ダークモードにする', 'button');
  await p.reload(); await p.waitForSelector('#theme'); ok(await theme(p) === 'light' && await bg(p) === l, 'kept'); await p.click('.lang button >> nth=1'); ok((await p.getAttribute('#theme', 'aria-label')) === 'Switch to dark mode', 'label en');
  // the sky over the ballpark: brighter by day, without loading the page again
  const sky = async () => { await p.waitForSelector('.view canvas, .view3 canvas', { timeout: 30000 }); await p.waitForTimeout(1500); const im = await p.locator('.view, .view3').first().screenshot(), s = await p.evaluate(async u => { const i = new Image(); i.src = u; await i.decode(); const c = document.createElement('canvas'); c.width = c.height = 32; const x = c.getContext('2d'); x.drawImage(i, 0, 0, 32, 32); const d = x.getImageData(0, 0, 32, 14).data; let s = 0; for (let k = 0; k < d.length; k += 4) s += d[k] + d[k + 1] + d[k + 2]; return s / d.length * 4 / 3; }, 'data:image/png;base64,' + im.toString('base64')); return s; };
  if (name === 'mlb-win-probability' || name === 'wbc-scouting') { await p.goto(U + SITES[name].find(u => /#(review|game)\/\d/.test(u))); await p.reload(); }
  const noon = await sky(); await p.click('#theme'); const night = await sky(); ok(noon > night * 1.15, `day ${Math.round(noon)} night ${Math.round(night)}`);
  { const c = await b.newContext({ colorScheme: 'light' }); await c.addInitScript(() => { Object.defineProperty(window, 'localStorage', { get() { throw new Error('blocked'); } }); }); if (arg === 'local') await c.route(LIVE + '**', r => { const f = path.join(site, new URL(r.request().url()).pathname.replace(`/${name}/`, '') || 'index.html'); return fs.existsSync(f) && fs.statSync(f).isFile() ? r.fulfill({ path: f }) : r.continue(); }); const q = await c.newPage(); await q.goto(U); await q.waitForSelector('#theme'); await q.click('#theme'); ok(await theme(q) === 'dark', 'works when storage is blocked'); }
  console.log(name, n, 'checks,', bad, 'bad'); process.exitCode = bad ? 1 : 0; await b.close();
})().catch(e => { console.log('STOP', e.message.slice(0, 500)); process.exit(1); });
