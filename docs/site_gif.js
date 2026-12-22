// Shots of the site for the README: NODE_PATH=$(npm root -g) node docs/site_gif.js <dir> [url]
const { chromium } = require('playwright'), dir = process.argv[2], U = process.argv[3] || 'https://yasumorishima.github.io/baseball-mlops/';
(async () => {
  const b = await chromium.launch(), p = await (await b.newContext({ viewport: { width: 960, height: 720 } })).newPage(); let i = 0;
  for (const [h, s, y] of [['#result', '.ans', 0], ['#result', '.sc', 460], ['#players/batter?sort=up', '.row', 0], ['#players/pitcher?q=%E5%B1%B1%E6%9C%AC&p=808967', '.det', 0], ['#past', '.yr', 0]]) {
    await p.goto(U + h); await p.reload(); await p.waitForSelector(s); await p.evaluate(y => scrollTo(0, y), y); await p.screenshot({ path: `${dir}/f${i++}.png` });
  }
  await b.close();
})();
