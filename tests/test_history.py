"""site_build/history.json: only seasons before the forecast, and the values the forecast really used."""
import json
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
H = json.loads((ROOT / "site_build/history.json").read_text())


@pytest.mark.parametrize("role,last,tol", [("batter", "wOBA_last", 0.0063), ("pitcher", "xFIP_last", 0.0105)])
def test_last_season_is_the_one_the_forecast_used(role, last, tol):
    ids = pd.read_csv(ROOT / f"evaluation/idmap_{role}.csv").query("status == 'ok'")
    p = pd.read_csv(ROOT / f"predictions/{role}_predictions.csv").merge(ids, on=["player", "Team"])
    assert len(p) == len(H[role]["hist"])
    for r in p.to_dict("records"):
        assert abs(H[role]["hist"][str(int(r["player_id"]))][2][0] - r[last]) <= tol, r["player"]


def test_no_result_of_the_forecast_season():
    assert H["years"] == [2023, 2024, 2025] and all(len(v) == 3 for r in ("batter", "pitcher") for v in H[r]["hist"].values())


def test_good_seasons_are_followed_by_worse_ones():
    for role, best in (("batter", max), ("pitcher", min)):
        ks = sorted(H[role]["hist"], key=lambda i: H[role]["hist"][i][2][0], reverse=best is max)
        up, down = [H[role]["like"][i][0] for i in ks[:50]], [H[role]["like"][i][0] for i in ks[-50:]]
        assert min(up) > 30 and max(down) < 20 and all(0 <= v[0] <= H["k"] for v in H[role]["like"].values())
