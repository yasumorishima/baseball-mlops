/* baseball-mlops — static site (GitHub Pages).
 * Every number comes from data/site.json, built by site_build/build.py with the
 * same functions as the Streamlit app (streamlit/app_views.py; checked by
 * tests/test_site_data.py). This file only looks values up and draws them. */
"use strict";

const RDYLGN = [[0.0, "rgb(165,0,38)"], [0.1, "rgb(215,48,39)"], [0.2, "rgb(244,109,67)"], [0.3, "rgb(253,174,97)"],
  [0.4, "rgb(254,224,139)"], [0.5, "rgb(255,255,191)"], [0.6, "rgb(217,239,139)"], [0.7, "rgb(166,217,106)"],
  [0.8, "rgb(102,189,99)"], [0.9, "rgb(26,152,80)"], [1.0, "rgb(0,104,55)"]];
const RDYLGN_R = RDYLGN.map(([p], i) => [p, RDYLGN[RDYLGN.length - 1 - i][1]]);
const PAGES = ["batter", "pitcher", "spring", "backtest", "about"];
const CONFIG = { responsive: true, displaylogo: false };
let DATA = null;

const $ = (sel, el = document) => el.querySelector(sel);
const esc = s => String(s).replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const fmt = v => v === null || v === undefined ? "" : (typeof v === "boolean" ? (v ? "☑" : "☐") : String(v));
const f4 = v => v.toFixed(4);
const sgn1 = v => (v >= 0 ? "+" : "") + v.toFixed(1);

function route() {
  const [page, opt] = (location.hash.replace(/^#/, "") || "batter").split("/");
  return { page: PAGES.includes(page) ? page : "batter", opt: opt ? decodeURIComponent(opt) : null };
}

function setHash(page, opt) {
  const h = "#" + page + (opt ? "/" + encodeURIComponent(opt) : "");
  if (location.hash !== h) history.replaceState(null, "", h);
}

/* Table like st.dataframe: index column, click a header to sort (again = reverse). */
function tableEl(t, { index = true, auto = false } = {}) {
  const wrap = document.createElement("div");
  wrap.className = "tscroll" + (auto ? " auto" : "");
  let order = t.rows.map((_, i) => i), sortCol = -1, asc = true;
  const isNum = j => t.rows.some(r => typeof r[j] === "number" || typeof r[j] === "boolean");
  const draw = () => {
    const head = (index ? "<th class='idx'></th>" : "") + t.columns.map((c, j) =>
      `<th data-j="${j}" class="${isNum(j) ? "num " : ""}${j === sortCol ? "sorted" + (asc ? " asc" : "") : ""}">${esc(c)}</th>`).join("");
    const body = order.map(i => "<tr>" + (index ? `<td class="idx">${i}</td>` : "") + t.rows[i].map(v =>
      `<td class="${typeof v === "number" || typeof v === "boolean" ? "num" : ""}">${esc(fmt(v))}</td>`).join("") + "</tr>").join("");
    wrap.innerHTML = `<table class="df"><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table>`;
    wrap.querySelectorAll("th[data-j]").forEach(th => th.addEventListener("click", () => {
      const j = +th.dataset.j;
      asc = j === sortCol ? !asc : true; sortCol = j;
      order = t.rows.map((_, i) => i).sort((a, b) => {
        const x = t.rows[a][j], y = t.rows[b][j];
        if (x === y) return a - b;
        if (x === null) return 1; if (y === null) return -1;
        return (x < y ? -1 : 1) * (asc ? 1 : -1);
      });
      draw();
    }));
  };
  draw();
  return wrap;
}

function plot(el, data, layout) {
  const narrow = window.innerWidth < 600;
  Plotly.newPlot(el, data, Object.assign({
    margin: { l: narrow ? 50 : 70, r: 20, t: 30, b: 60 }, font: { family: "system-ui, sans-serif" },
    paper_bgcolor: "#ffffff", plot_bgcolor: "#ffffff",
  }, layout), CONFIG);
}

function div(cls, html) { const d = document.createElement("div"); if (cls) d.className = cls; if (html) d.innerHTML = html; return d; }
function h(tag, text) { const e = document.createElement(tag); e.textContent = text; return e; }
function alertEl(kind, text) { return div("alert " + kind, esc(text)); }
function metricEl(label, value, delta) {
  const d = delta ? `<div class="md ${delta.startsWith("-") ? "down" : "up"}">${delta.startsWith("-") ? "↓" : "↑"} ${esc(delta)}</div>` : "";
  return div("metric", `<div class="ml">${esc(label)}</div><div class="mv">${esc(value)}</div>${d}`);
}

/* ---------- 打者 / 投手 ---------- */
function pagePredictions(main, kind, opt) {
  const K = DATA.kinds[kind], m = K.metric, f = kind === "batter" ? ".3f" : ".2f";
  const col = K.sort_options.some(o => o.col === opt) ? opt : K.sort_options[0].col;
  setHash(kind, col === K.sort_options[0].col ? null : col);
  const V = K.views[col];
  main.appendChild(h("h2", K.header));
  main.appendChild(div("label", "並び替え"));
  const seg = div("seg");
  K.sort_options.forEach(o => {
    const b = h("button", o.label); b.type = "button";
    if (o.col === col) b.className = "on";
    b.addEventListener("click", () => { setHash(kind, o.col === K.sort_options[0].col ? null : o.col); render(); });
    seg.appendChild(b);
  });
  main.appendChild(seg);
  main.appendChild(div("cap", `${K.season_last.join(", ")} 年までのデータで ${K.pred_year.join(", ")} 年を予測（全 ${K.n_players} 人のうち、選んだ予測の上位 50 人）。見出しを押すと並べ替えます。`));
  main.appendChild(tableEl(V.table));

  if (K.has_bayes) {
    main.appendChild(h("h3", K.ci_title));
    if (V.ci.player.length) {
      const c = div("chart"); main.appendChild(c);
      plot(c, [{ type: "bar", x: V.ci.player, y: V.ci.value, name: `Bayes ${m}`,
        error_y: { type: "data", symmetric: false, array: V.ci.err_hi, arrayminus: V.ci.err_lo },
        hovertemplate: `<b>%{x}</b><br>Bayes: %{y:${f}}<extra></extra>`, marker: { color: "#636efa" } }],
      { xaxis: { tickangle: -45, automargin: true }, yaxis: { title: { text: `予測 ${m}` } }, height: 450 });
    }
  }

  if (K.coef.length) {
    const det = document.createElement("details");
    det.appendChild(h("summary", "Bayes Ridge β係数（Statcast特徴量の寄与）"));
    const c = div("chart"); det.appendChild(c);
    main.appendChild(det);
    const [pos, neg] = kind === "batter" ? ["#1a73e8", "#d93025"] : ["#d93025", "#1a73e8"];
    const draw = () => {
      if (c.dataset.drawn) return; c.dataset.drawn = "1";
      plot(c, [{ type: "bar", orientation: "h", x: K.coef.map(r => r[1]), y: K.coef.map(r => r[0]),
        marker: { color: K.coef.map(r => r[1] >= 0 ? pos : neg) }, hovertemplate: "%{y}: %{x:.4f}<extra></extra>" }],
      { xaxis: { title: { text: "β係数（z-score スケール）" } }, yaxis: { automargin: true },
        height: Math.max(250, K.coef.length * 35) });
    };
    det.addEventListener("toggle", () => { if (det.open) draw(); });
  }

  main.appendChild(h("h3", "Marcel vs ML — 乖離が大きい選手をハイライト"));
  const S = V.scatter, c = div("chart"); main.appendChild(c);
  plot(c, [{ type: "scatter", mode: "markers+text", x: S.x, y: S.y, text: S.label, textposition: "top center",
    customdata: S.player, hovertemplate: `<b>%{customdata}</b><br>Marcel: %{x:${f}}<br>ML: %{y:${f}}<extra></extra>`,
    marker: { size: 9, color: S.diff, colorscale: kind === "batter" ? RDYLGN : RDYLGN_R, showscale: true,
      colorbar: { title: { text: "|ML - Marcel|" } } } }],
  { xaxis: { title: { text: `Marcel 予測 ${m}` } }, yaxis: { title: { text: `ML 予測 ${m}` } }, height: 500,
    shapes: [{ type: "line", x0: S.lo, y0: S.lo, x1: S.hi, y1: S.hi, line: { dash: "dash", color: "gray" } }] });
}

/* ---------- Spring ---------- */
function tabs(main, names, fill, key) {
  const bar = div("tabs"), body = div("");
  main.appendChild(bar); main.appendChild(body);
  let cur = 0;
  try { cur = Math.min(+(sessionStorage.getItem(key) || 0), names.length - 1); } catch (e) { /* storage blocked */ }
  const show = i => {
    cur = i; try { sessionStorage.setItem(key, String(i)); } catch (e) { /* storage blocked */ }
    [...bar.children].forEach((b, j) => b.className = j === i ? "on" : "");
    body.innerHTML = ""; fill(body, i);
  };
  names.forEach((n, i) => { const b = h("button", n); b.type = "button"; b.addEventListener("click", () => show(i)); bar.appendChild(b); });
  show(cur);
}

function pageSpring(main) {
  setHash("spring");
  main.appendChild(h("h2", "🌸 Spring Training 2026 検証"));
  main.appendChild(div("cap", "オープン戦実績 vs モデル予測の比較（develop 環境のみ）"));
  tabs(main, ["打者", "投手"], body => body.appendChild(alertEl("info", DATA.spring_none)), "spring-tab");
}

/* ---------- Backtest ---------- */
function pageBacktest(main) {
  setHash("backtest");
  main.appendChild(h("h2", "Backtest: Year-by-Year Stability"));
  tabs(main, ["打者 wOBA", "投手 xFIP"], (body, i) => {
    const kind = i === 0 ? "batter" : "pitcher", metric = i === 0 ? "wOBA" : "xFIP", B = DATA.backtest[kind];
    body.appendChild(B.wins_all ? alertEl("ok", `ML は全 ${B.total_years} 年度で Marcel に勝利`)
      : alertEl("warn", `ML は ${B.win_years}/${B.total_years} 年度で Marcel に勝利`));
    body.appendChild(h("h3", `年度別 MAE 比較 (${metric})`));
    const c = div("chart"); body.appendChild(c);
    plot(c, [{ type: "bar", x: B.chart.year, y: B.chart.marcel_mae, name: "Marcel", marker: { color: "#9e9e9e" } },
      { type: "bar", x: B.chart.year, y: B.chart.ml_mae, name: "ML (LightGBM)", marker: { color: "#1a73e8" } }],
    { barmode: "group", xaxis: { title: { text: "Year" }, dtick: 1 }, yaxis: { title: { text: "MAE" } }, height: 400,
      legend: { orientation: "h", y: 1.12 } });
    body.appendChild(tableEl(B.table, { index: false, auto: true }));

    const era = Object.entries(B.era);
    if (era.length) {
      body.appendChild(h("h3", "2023年ルール変更 前後比較"));
      const g = div("metrics"); body.appendChild(g);
      era.forEach(([label, info]) => {
        const p = label.includes("pre") ? "~2022" : "2023~", col = div("");
        col.appendChild(metricEl(`${p} ML MAE`, f4(info.ml_mae_weighted)));
        col.appendChild(metricEl(`${p} Marcel MAE`, f4(info.marcel_mae_weighted), sgn1(info.improvement_pct) + "%"));
        col.appendChild(div("cap", esc(`${info.n_players_total}選手, [${info.years.join(", ")}]`)));
        g.appendChild(col);
      });
    }
    const ho = B.holdout;
    if (ho && Object.keys(ho).length) {
      body.appendChild(h("h3", `${ho.year} True Holdout`));
      body.appendChild(div("cap", "Optuna + CV では一切使用していない完全未知データでの評価"));
      const g = div("metrics"); body.appendChild(g);
      g.appendChild(metricEl(`ML MAE (${metric})`, f4(ho.ml_mae)));
      g.appendChild(metricEl(`Marcel MAE (${metric})`, f4(ho.marcel_mae), sgn1(ho.improvement_pct) + "%"));
      g.appendChild(metricEl("選手数", String(ho.n_players)));
      body.appendChild(ho.ml_wins ? alertEl("ok", `ML は 2025 holdout でも Marcel に勝利（${ho.improvement_pct.toFixed(1)}% 改善）`)
        : alertEl("warn", "Marcel が 2025 holdout で ML に勝利"));
    }
    if (B.outliers) {
      body.appendChild(h("h3", "大外れ選手 TOP 20"));
      body.appendChild(tableEl(B.outliers, { index: false, auto: true }));
      body.appendChild(div("cap", "ケガ・急激な覚醒・移籍など、データに含まれない要因で予測が外れた可能性あり"));
    }
  }, "backtest-tab");
}

function pageAbout(main) {
  setHash("about");
  main.appendChild(h("h2", "このプロジェクトについて"));
  main.appendChild(div("about", DATA.about_html));
}

function render() {
  const { page, opt } = route(), main = $("#app");
  document.querySelectorAll("#nav a").forEach(a => a.classList.toggle("on", a.getAttribute("href") === "#" + page));
  main.innerHTML = "";
  if (page === "batter" || page === "pitcher") pagePredictions(main, page, opt);
  else if (page === "spring") pageSpring(main);
  else if (page === "backtest") pageBacktest(main);
  else pageAbout(main);
}

fetch("data/site.json").then(r => { if (!r.ok) throw new Error(r.status); return r.json(); }).then(d => {
  DATA = d;
  window.addEventListener("hashchange", render);
  render();
}).catch(e => { $("#app").innerHTML = `<div class="alert warn">データを読み込めませんでした（${esc(e.message)}）。</div>`; });
