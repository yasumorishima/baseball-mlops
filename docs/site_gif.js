// Shots of the site for the README: NODE_PATH=$(npm root -g) node docs/site_gif.js <dir> [url]
// The balls in 3D frame by frame, then one player and the past years.
const { chromium } = require('playwright'), dir = process.argv[2], U = process.argv[3] || 'https://yasumorishima.github.io/baseball-mlops/';
(async () => {
  const b = await chromium.launch(), p = await (await b.newContext({ viewport: { width: 960, height: 720 }, colorScheme: 'dark' })).newPage(); let i = 0;
  const shot = hold => p.screenshot({ path: `${dir}/f${String(i++).padStart(2, '0')}_${hold}.png` });
  for (const [h, n] of [['#result/batter', 20], ['#result/pitcher', 1], ['#players/pitcher?q=%E5%B1%B1%E6%9C%AC&p=808967', 0], ['#past', 0]]) {
    await p.goto(U + h); await p.reload(); await p.waitForSelector('h1'); if (!n) { await shot(3000); continue; }
    await p.waitForFunction(() => window.show3d && show3d());
    for (let k = 0; k < n; k++) { await p.evaluate(z => show3d().seek(z), n > 1 ? k / (n - 1) : 1); await shot(k === n - 1 ? 3200 : 150); }
  }
  await b.close();
})();
