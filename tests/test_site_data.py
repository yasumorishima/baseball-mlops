"""The static site's data (site_build/build.py) equals what the Streamlit app shows.

The app is run with Streamlit's AppTest for every page and every sort option, and
each table, chart, metric and message is compared with site.json. Run:

    python -m pytest -q tests
"""

import base64
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
APP = str(ROOT / "streamlit" / "app.py")

from site_build import build as B  # noqa: E402

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest


def _dec(o):
    """Plotly specs carry arrays as {dtype, bdata}; decode them to lists."""
    if isinstance(o, dict):
        if {"dtype", "bdata"} <= set(o):
            return np.frombuffer(base64.b64decode(o["bdata"]), dtype=np.dtype(o["dtype"])).tolist()
        return {k: _dec(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_dec(x) for x in o]
    return o


def _same(a, b):
    a, b = list(a), list(b)
    assert len(a) == len(b)
    for x, y in zip(a, b):
        if isinstance(x, float) or isinstance(y, float):
            assert x is not None and y is not None and math.isclose(x, y, rel_tol=0, abs_tol=1e-12), (x, y)
        else:
            assert x == y, (x, y)


@pytest.fixture(scope="module")
def site():
    return json.loads(json.dumps(B.build(), allow_nan=False))


def _run(page, sort=None):
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.radio[0].set_value(page).run()
    if sort is not None:
        at.radio[1].set_value(sort).run()
    assert not at.exception, [e.message for e in at.exception]
    return at


def _charts(at):
    return [_dec(json.loads(c.proto.spec)) for c in at.get("plotly_chart")]


def _table_eq(tbl, df):
    assert tbl["columns"] == [str(c) for c in df.columns]
    assert len(tbl["rows"]) == len(df)
    for row, ref in zip(tbl["rows"], df.itertuples(index=False)):
        _same(row, [None if isinstance(v, float) and math.isnan(v) else (v.item() if hasattr(v, "item") else v)
                    for v in ref])


@pytest.mark.parametrize("kind,page", [("batter", "打者 wOBA 予測"), ("pitcher", "投手 xFIP 予測")])
def test_prediction_pages(site, kind, page):
    K = site["kinds"][kind]
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.radio[0].set_value(page).run()
    assert [o["label"] for o in K["sort_options"]] == list(at.radio[1].options)
    for opt in K["sort_options"]:
        at = _run(page, opt["label"])
        V = K["views"][opt["col"]]
        _table_eq(V["table"], at.dataframe[0].value)
        ci, coef, sc = _charts(at)
        d = ci["data"][0]
        assert d["x"] == V["ci"]["player"]
        _same(d["y"], V["ci"]["value"])
        _same(d["error_y"]["array"], V["ci"]["err_hi"])
        _same(d["error_y"]["arrayminus"], V["ci"]["err_lo"])
        d = coef["data"][0]
        assert d["y"] == [n for n, _ in K["coef"]]
        _same(d["x"], [v for _, v in K["coef"]])
        d = sc["data"][0]
        S = V["scatter"]
        _same(d["x"], S["x"])
        _same(d["y"], S["y"])
        assert d["customdata"] == S["player"] and d["text"] == S["label"]
        _same(d["marker"]["color"], S["diff"])
        shape = sc["layout"]["shapes"][0]
        _same([shape["x0"], shape["x1"]], [S["lo"], S["hi"]])
        assert sum(1 for x in S["label"] if x) == 10
        assert [s.value for s in at.subheader][0] == K["ci_title"]


def test_backtest_page(site):
    at = _run("Backtest")
    # tab order in the app: 打者 then 投手; elements appear in that order
    frames = [d.value for d in at.dataframe]
    charts = _charts(at)
    metrics = [(m.label, m.value, m.delta) for m in at.metric]
    caps = [c.value for c in at.caption]
    exp_metrics = []
    for i, kind in enumerate(["batter", "pitcher"]):
        bt = site["backtest"][kind]
        _table_eq(bt["table"], frames[2 * i])
        _table_eq(bt["outliers"], frames[2 * i + 1])
        bars = charts[i]["data"]
        _same(bars[0]["x"], bt["chart"]["year"])
        _same(bars[0]["y"], bt["chart"]["marcel_mae"])
        _same(bars[1]["y"], bt["chart"]["ml_mae"])
        tab = at.tabs[i]
        if bt["wins_all"]:
            assert tab.success[0].value == f"ML は全 {bt['total_years']} 年度で Marcel に勝利"
        else:
            assert tab.warning[0].value == f"ML は {bt['win_years']}/{bt['total_years']} 年度で Marcel に勝利"
        assert len(tab.success) + len(tab.warning) == 2  # headline + holdout line
        metric = "wOBA" if kind == "batter" else "xFIP"
        for label, info in bt["era"].items():
            p = "~2022" if "pre" in label else "2023~"
            exp_metrics += [(f"{p} ML MAE", f"{info['ml_mae_weighted']:.4f}", ""),
                            (f"{p} Marcel MAE", f"{info['marcel_mae_weighted']:.4f}", f"{info['improvement_pct']:+.1f}%")]
            assert f"{info['n_players_total']}選手, {info['years']}" in caps
        ho = bt["holdout"]
        exp_metrics += [(f"ML MAE ({metric})", f"{ho['ml_mae']:.4f}", ""),
                        (f"Marcel MAE ({metric})", f"{ho['marcel_mae']:.4f}", f"{ho['improvement_pct']:+.1f}%"),
                        ("選手数", str(ho["n_players"]), "")]
    assert sorted(metrics) == sorted(exp_metrics)


def test_spring_and_about(site):
    at = _run("🌸 Spring Training 検証")
    assert [i.value for i in at.info] == [site["spring_none"]] * 2
    at = _run("About")
    md = at.markdown[-1].value
    # every text cell of the about page reaches the site's HTML
    for line in md.strip().splitlines():
        line = line.strip()
        if line.startswith("|") and "---" not in line:
            for cell in line.strip("|").split("|"):
                assert cell.strip().replace("&", "&amp;") in site["about_html"], cell


def test_markdown_converter_refuses_unknown_lines():
    with pytest.raises(ValueError):
        B.md_to_html("### a\n- a list item\n")


def test_build_never_writes_predictions(tmp_path):
    before = {p: p.read_bytes() for p in (ROOT / "predictions").rglob("*") if p.is_file()}
    sys.argv = ["build", "--out", str(tmp_path)]
    B.main()
    assert (tmp_path / "site.json").exists()
    after = {p: p.read_bytes() for p in (ROOT / "predictions").rglob("*") if p.is_file()}
    assert before == after
