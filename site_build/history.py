"""Seasons before the forecast, for "why this forecast?" on the site. Writes site_build/history.json.

    python -m site_build.history <dir with statsapi_batting.parquet and statsapi_pitching.parquet> <HF revision>

Source: Hugging Face yasumorishima/mlb-stats at that revision (MLB Stats API). Only seasons up to 2025 are read:
nothing here is a result of the season that was forecast, and no forecast or score is changed.
`hist`: per player, [value, PA or outs] for 2023, 2024, 2025 (null = did not play).
`like`: the 50 player seasons of 2015-2024 with the closest value (both seasons with at least `floor` PA /
outs): how many were worse the year after, and the median of the year after."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
YEARS, K = (2023, 2024, 2025), 50
ROLES = {"batter": ("batting", "woba", "plateAppearances", 1, 200, 3, "wOBA_last"), "pitcher": ("pitching", "xfip", "outs", -1, 160, 2, "xFIP_last")}


def role(name: str, src: Path) -> dict:
    table, v, n, sign, floor, digits, last = ROLES[name]
    d = pd.read_parquet(src / f"statsapi_{table}.parquet", columns=["player_id", "season", v, n])
    d = d[(d.season <= YEARS[-1]) & (d.season >= 2015)].dropna().astype({v: float})
    a = d[(d.season < YEARS[-1]) & (d[n] >= floor)]
    b = d[d[n] >= floor].assign(season=lambda x: x.season - 1)
    pairs = a.merge(b, on=["player_id", "season"], suffixes=("", "_next"))
    now = d.set_index(["player_id", "season"])
    ids = pd.read_csv(ROOT / "evaluation" / f"idmap_{name}.csv").query("status == 'ok'")
    pred = pd.read_csv(ROOT / "predictions" / f"{name}_predictions.csv").merge(ids, on=["player", "Team"])
    hist, like = {}, {}
    for r in pred.to_dict("records"):
        i = int(r["player_id"])
        h = [[round(float(now.loc[(i, y), v]), digits), int(now.loc[(i, y), n])] if (i, y) in now.index else None for y in YEARS]
        if h[-1] is None or abs(h[-1][0] - r[last]) > 0.0105 * (1 if name == "pitcher" else 0.6):
            raise SystemExit(f"{r['player']}: 2025 here is {h[-1]}, the forecast used {r[last]}")
        near = pairs.iloc[np.argsort((pairs[v] - h[-1][0]).abs().to_numpy(), kind="stable")[:K]]
        hist[i] = h
        like[i] = [int((sign * (near[f"{v}_next"] - near[v]) < 0).sum()), round(float(near[f"{v}_next"].median()), digits)]
    y = d[d.season == YEARS[-1]]
    return {"floor": floor, "pairs": len(pairs), "avg": round(float((y[v] * y[n]).sum() / y[n].sum()), digits), "hist": hist, "like": like}


if __name__ == "__main__":
    out = {"source": "https://huggingface.co/datasets/yasumorishima/mlb-stats", "revision": sys.argv[2], "years": YEARS, "k": K, **{r: role(r, Path(sys.argv[1])) for r in ROLES}}
    (ROOT / "site_build/history.json").write_text(json.dumps(out, separators=(",", ":")) + "\n")
    for r in ROLES:
        print(r, out[r]["pairs"], "pairs, average", out[r]["avg"], {k: out[r]["like"][k] for k in list(out[r]["like"])[:3]})
