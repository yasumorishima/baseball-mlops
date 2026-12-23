/* Light or dark: follows the device until the reader picks one; the pick is kept in the browser.
 * The same file in npb-prediction, baseball-mlops, mlb-bat-tracking-dashboard, mlb-win-probability and wbc-scouting:
 * change all copies together. The sites share one address, so one pick is good for all of them (key "site_theme").
 * Loaded in <head> without defer, so the page is never drawn in the wrong colours first. */
"use strict";
(() => {
  const root = document.documentElement, sys = matchMedia("(prefers-color-scheme: light)"), KEY = "site_theme", ok = v => v === "light" || v === "dark";
  let pick = null; try { pick = localStorage.getItem(KEY); } catch (e) { /* storage blocked */ }
  let btn = null;
  const label = () => { if (!btn) return; const day = root.dataset.theme === "light", en = root.lang === "en", t = en ? (day ? "Switch to dark mode" : "Switch to light mode") : day ? "ダークモードにする" : "ライトモードにする"; btn.textContent = day ? "🌙" : "☀️"; btn.setAttribute("aria-label", t); btn.title = t; };
  const put = () => { const v = ok(pick) ? pick : sys.matches ? "light" : "dark", was = root.dataset.theme; root.dataset.theme = v; label(); if (was && was !== v) dispatchEvent(new Event("themechange")); };
  put(); sys.addEventListener("change", put);
  addEventListener("storage", e => { if (e.key === KEY) { pick = e.newValue; put(); } });
  addEventListener("DOMContentLoaded", () => {
    btn = document.createElement("button"); btn.type = "button"; btn.id = "theme";
    btn.onclick = () => { pick = root.dataset.theme === "light" ? "dark" : "light"; try { localStorage.setItem(KEY, pick); } catch (e) { /* storage blocked */ } put(); };
    document.querySelector(".lang").before(btn); label(); new MutationObserver(label).observe(root, { attributes: true, attributeFilter: ["lang"] });
  });
})();
