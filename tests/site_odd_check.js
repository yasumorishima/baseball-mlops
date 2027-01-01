// Addresses nobody should type, and what a failed download leaves on the page. NODE_PATH=$(npm root -g) node tests/site_odd_check.js [url]
const { chromium } = require('playwright'); const U = process.argv[2] || 'https://yasumorishima.github.io/baseball-mlops/';
let n = 0, bad = 0; const ok = (c, m) => { n++; if (!c) { bad++; console.log('NG', m); } };
(async () => {
  const b = await chromium.launch(), page = async () => { const p = await (await b.newContext({ viewport: { width: 1280, height: 800 }, locale: 'ja-JP' })).newPage(); p.errs = []; p.on('pageerror', e => p.errs.push(e.message)); return p; };
  const text = p => p.evaluate(s => document.querySelector(s).innerText.trim(), '#app'), odd = async h => { const p = await page(); await p.goto(U + h); await p.waitForTimeout(1500); const t = await text(p); ok(!p.errs.length && t.length > 30 && !/undefined|NaN|\[object|native code|読み込/.test(t), `${h} ${p.errs} ${t.slice(0, 60)}`); await p.context().close(); };
  for (const h of ['#constructor', '#result/constructor', '#players/batter?team=constructor']) await odd(h);
  const p = await page(); await p.goto(`${U}#players/batter?team=constructor`); await p.waitForSelector('#list .pl'); ok(await p.locator('#list .row').count() > 5, 'an unknown club is no filter');
  // Enter that only confirms the Japanese conversion does not choose a player; the next one does
  await p.goto(U); await p.waitForSelector('#bq'); const who = () => p.innerText('#who'), a = await who(), enter = c => p.evaluate(isComposing => document.querySelector('#bq').dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', isComposing, bubbles: true })), c);
  await p.fill('#bq', '鈴'); await enter(true); ok(await who() === a, 'Enter while converting'); await enter(false); ok((await who()).startsWith('鈴木'), 'Enter');
  await b.close(); console.log(bad ? `${bad} of ${n} NG` : `${n} ok`); process.exit(bad ? 1 : 0);
})();
