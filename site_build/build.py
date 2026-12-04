"""Build the data of the static site (GitHub Pages) from the same functions as the app.

    python -m site_build.build --out _site/data

Writes ``site.json``: every view of ``streamlit/app.py`` precomputed — for each role
and each sort option the top-50 table, the Bayes interval chart and the Marcel-vs-ML
scatter; the beta coefficients; the backtest page; the about text. The browser only
looks values up (``site/app.js``). Inputs are the committed files in ``predictions/``
(read only; never written). Fails on anything it cannot show (no silent empty data).
"""

import argparse
import hashlib
import html
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "streamlit"))

import app_views as V  # noqa: E402


def _clean(v):
    """JSON-safe scalar (numpy -> python; NaN -> None)."""
    if hasattr(v, "item"):
        v = v.item()
    if isinstance(v, float) and math.isnan(v):
        return None
    return v


def table_json(df) -> dict:
    return dict(columns=[str(c) for c in df.columns],
                rows=[[_clean(v) for v in row] for row in df.itertuples(index=False)])


def md_to_html(md: str) -> str:
    """The small Markdown subset used by ``ABOUT_MD`` (### headings, paragraphs, pipe
    tables, **bold**, `code`). Stops on any other construct, so the about page cannot
    lose a line silently."""
    def inline(t):
        t = html.escape(t, quote=False)
        t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
        return re.sub(r"`(.+?)`", r"<code>\1</code>", t)

    out, para, rows = [], [], []

    def flush():
        if para:
            out.append("<p>" + " ".join(inline(x) for x in para) + "</p>")
            para.clear()
        if rows:
            head, body = rows[0], rows[2:]
            if not re.fullmatch(r"\|(\s*-+\s*\|)+", rows[1].replace(" ", "")):
                raise ValueError(f"table without a separator row: {rows[1]!r}")
            cells = lambda r: [c.strip() for c in r.strip().strip("|").split("|")]  # noqa: E731
            out.append("<table class='md'><thead><tr>" + "".join(f"<th>{inline(c)}</th>" for c in cells(head))
                       + "</tr></thead><tbody>" + "".join(
                           "<tr>" + "".join(f"<td>{inline(c)}</td>" for c in cells(r)) + "</tr>" for r in body)
                       + "</tbody></table>")
            rows.clear()

    for raw in md.strip("\n").splitlines():
        line = raw.strip()
        if not line:
            flush()
        elif line.startswith("### "):
            flush()
            out.append(f"<h3>{inline(line[4:])}</h3>")
        elif line.startswith("|"):
            if para:
                flush()
            rows.append(line)
        elif line[0] in "#-*>0123456789" and not line.startswith("**"):
            raise ValueError(f"unsupported Markdown line: {line!r}")
        else:
            if rows:
                flush()
            para.append(line)
    flush()
    return "\n".join(out)


def build() -> dict:
    coef = V.load_bayes_coef()
    if not coef:
        raise SystemExit("predictions/bayes_coef.json missing or unreadable")
    kinds = {}
    for kind, k in V.KINDS.items():
        df = V.load_predictions(kind)
        if df.empty:
            raise SystemExit(f"no prediction file for {kind}")
        opts = V.sort_options(df, kind)
        views = {}
        for label, col in opts:
            show = V.top50(df, kind, col)
            views[col] = dict(table=table_json(V.display_table(show, kind)),
                              ci={c: [_clean(v) for v in s] for c, s in V.ci_rows(show, kind).items()},
                              scatter={c: ([_clean(v) for v in s] if isinstance(s, list) else _clean(s))
                                       for c, s in V.scatter_data(show, kind).items()})
        kinds[kind] = dict(header=k["header"], metric=k["metric"], ci_title=k["ci_title"],
                           has_bayes=f"bayes_{k['stat']}" in df.columns,
                           sort_options=[dict(label=lb, col=c) for lb, c in opts], views=views,
                           coef=[[n, _clean(v)] for n, v in V.coef_items(coef, kind)],
                           n_players=int(len(df)), pred_year=sorted({int(x) for x in df["pred_year"]}),
                           season_last=sorted({int(x) for x in df["season_last"]}))

    summary = V.load_backtest_summary()
    if summary is None:
        raise SystemExit("predictions/backtest/backtest_summary.json missing")
    backtest = {}
    for kind in V.KINDS:
        v = V.backtest_view(summary, kind)
        out = table_json(V.outliers_table(kind)) if V.outliers_table(kind) is not None else None
        backtest[kind] = dict(wins_all=v["wins_all"], total_years=v["total_years"], win_years=v["win_years"],
                              chart={c: [_clean(x) for x in v["yearly"][c]] for c in ("year", "marcel_mae", "ml_mae")},
                              table=table_json(v["table"]), era=v["era"], holdout=v["holdout"], outliers=out)

    for kind, p in V.SPRING_PATHS.items():
        if p.exists():  # the site has no spring table; do not hide data that exists
            raise SystemExit(f"{p} exists: port the spring-training table to the site first")

    inputs = sorted(p for p in (ROOT / "predictions").rglob("*") if p.is_file())
    return dict(
        kinds=kinds, backtest=backtest, spring_none=V.SPRING_NONE,
        about_html=md_to_html(V.ABOUT_MD),
        inputs={str(p.relative_to(ROOT)): hashlib.md5(p.read_bytes()).hexdigest() for p in inputs},
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    data = build()
    text = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    (out / "site.json").write_text(text, encoding="utf-8")
    print(f"site.json {len(text):,} bytes; "
          + ", ".join(f"{k}: {len(v['views'])} sort options" for k, v in data["kinds"].items()))


if __name__ == "__main__":
    main()
