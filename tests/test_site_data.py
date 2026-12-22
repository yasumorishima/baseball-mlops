"""The site's data equals the saved predictions and the one scoring; the local app still runs on every page."""
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "evaluation")]

import report_2026  # noqa: E402
import score_2026  # noqa: E402
from site_build import build as B  # noqa: E402


@pytest.fixture(scope="module")
def site():
    return B.build()


def test_frozen_files_are_unchanged():
    lines = [x.split("  ") for x in (ROOT / "evaluation/MD5SUMS_prereg.txt").read_text().splitlines()]
    assert {n for _, n in lines} == score_2026.FROZEN
    for want, name in lines:
        if not name.startswith("hf/"):
            assert hashlib.md5((ROOT / name).read_bytes()).hexdigest() == want, name


@pytest.mark.parametrize("role,s,last,floor", [("batter", "woba", "wOBA_last", 100), ("pitcher", "xfip", "xFIP_last", 90)])
def test_players(site, role, s, last, floor):
    pred = pd.read_csv(ROOT / f"predictions/{role}_predictions.csv").drop_duplicates(["player", "Team"]).set_index(["player", "Team"])
    scored = pd.read_csv(ROOT / f"evaluation/results/scored_{role}.csv").set_index("player_id")
    rows, res = site["players"][role], json.loads((ROOT / "evaluation/results/results_2026.json").read_text())[role]
    assert len(rows) == res["counts"]["players_in_file"] - res["counts"]["shared_name"] and len({p["id"] for p in rows}) == len(rows)
    for p in rows:
        f = pred.loc[(p["n"], p["t"] or "- - -")]
        assert [p["pred"], p["mar"], p["last"], p["lo"], p["hi"], p["age"]] == [f[f"ensemble_{s}"], f[f"marcel_{s}"], f[last], f["ci_lo80"], f["ci_hi80"], f["Age"] + 1]
        assert (p["act"] is not None) == (p["id"] in scored.index)
        if p["act"] is not None:
            assert p["act"] == pytest.approx(scored.loc[p["id"], "actual"], abs=5.1e-5) and p["den"] == scored.loc[p["id"], "den"] >= floor
    r = site["res"][role]
    done = scored
    for k, c in (("model", f"ensemble_{s}"), ("marcel", f"marcel_{s}"), ("last", last)):
        assert r["mae"][k] == pytest.approx((done[c] - done["actual"]).abs().mean())
    assert r["gbm"] == pytest.approx((done[f"pred_{s}"] - done["actual"]).abs().mean())
    assert r["primary"]["diff"] == pytest.approx(r["mae"]["model"] - r["mae"]["marcel"])
    hi = r["primary"]["ci975"][1]
    assert r["primary"]["reading"] == "better" and hi < 0        # the registered reading of 2026
    assert r["interval80"]["k"] == int(done["actual"].between(done["ci_lo80"], done["ci_hi80"]).sum())


def test_past_years(site):
    s = json.loads((ROOT / "predictions/backtest/backtest_summary.json").read_text())
    for role in B.ROLES:
        assert [y["year"] for y in site["past"][role]] == list(range(2020, 2026))
        assert site["past"][role][-1]["ml"] == s[role]["holdout"]["ml_mae"] and site["past"][role][0]["marcel"] == s[role]["cv_yearly"][0]["marcel_mae"]


def test_report_is_generated():
    assert (ROOT / "evaluation/RESULTS_2026.md").read_text(encoding="utf-8") == report_2026.make()


def test_build_stops_on_a_table_that_does_not_fit():
    res = json.loads((ROOT / "evaluation/results/results_2026.json").read_text())["batter"]
    res["sets"]["A"]["models"]["ensemble_woba"]["mae"] += 1e-4
    with pytest.raises(SystemExit):
        B.players("batter", res)


def test_local_app_runs():
    AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
    app = str(ROOT / "streamlit/app.py")
    pages = AppTest.from_file(app, default_timeout=60).run().radio[0].options
    assert len(pages) >= 5
    for page in pages:
        at = AppTest.from_file(app, default_timeout=60).run()
        at.radio[0].set_value(page).run()
        assert not at.exception, page
        if "予測" in page:
            assert "Max Muncy" not in set(at.dataframe[0].value["選手名"])
