/* The real ballparks: parks/<venue id of the MLB Stats API>.json. No DOM.
 * Parks.get(id, season, closed) -> the ballpark as it was in that season (fence of older seasons where it was moved), or null when there is no file. */
"use strict";
var Parks = (() => {
  const all = new Map();
  function of(raw, season, closed) {
    const p = { ...raw, closed: !!closed, key: `${raw.id}/${raw.old && season <= raw.old.to ? raw.old.to : 0}/${closed ? 1 : 0}` };
    if (raw.old && season <= raw.old.to) { p.d = raw.d.slice(); raw.old.d.forEach((v, i) => { p.d[135 + i] = v; }); p.h = raw.old.h; }
    return p;
  }
  const load = id => { if (!all.has(id)) { const q = fetch(`parks/${id}.json`).then(r => (r.ok ? r.json() : null)); all.set(id, q); q.catch(() => all.delete(id)); } return all.get(id); };
  /* A ballpark that cannot be read is not a reason to stop: the game is then played in a usual one with this game's distances. */
  async function get(id, season, closed) { try { const r = await load(id); return r && of(r, season, closed); } catch (e) { console.warn("ballpark", id, e); return null; } }
  /* The home ballpark of an MLB club (any of the usual abbreviations) in a season. */
  const HOME = { LAA: 1, BAL: 2, BOS: 3, CWS: 4, CHW: 4, CLE: 5, KC: 7, KCR: 7, OAK: 10, ATH: 10, TB: 12, TBR: 12, TOR: 14, AZ: 15, ARI: 15, CHC: 17, COL: 19, LAD: 22, PIT: 31, MIL: 32, SEA: 680, HOU: 2392, DET: 2394, SF: 2395, SFG: 2395, CIN: 2602, SD: 2680, SDP: 2680, PHI: 2681, STL: 2889, NYM: 3289, WSH: 3309, WSN: 3309, MIN: 3312, NYY: 3313, MIA: 4169, ATL: 4705, TEX: 5325 };
  const home = (team, season) => ((team === "ATH" || team === "OAK") && season >= 2025 ? 2529 : /^TBR?$/.test(team) && season === 2025 ? 2523 : HOME[team] || null);
  return { get, of, home };
})();
if (typeof module !== "undefined") module.exports = Parks;
