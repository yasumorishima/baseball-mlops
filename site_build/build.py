"""Build the data of the public site (GitHub Pages) from the committed files; nothing is written back.

    python -m site_build.build --out _site/data

``site.json``: the published 2026 predictions with the 2026 result of every scored player
(``evaluation/results/``, scored once by the rules in ``evaluation/PREREG_2026.md``), the scoring itself,
and the yearly backtest. Stops on anything missing or on files that disagree with each other.
"""
import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
ROLES = {"batter": ("woba", "wOBA_last"), "pitcher": ("xfip", "xFIP_last")}


def players(role: str, res: dict) -> tuple:
    """(one record per player, names left out). `act` / `den` are None below the playing-time floor."""
    s, last = ROLES[role]
    pred = pd.read_csv(ROOT / "predictions" / f"{role}_predictions.csv")
    ids = pd.read_csv(ROOT / "evaluation" / f"idmap_{role}.csv")
    scored = pd.read_csv(ROOT / "evaluation" / "results" / f"scored_{role}.csv")
    x = pred.merge(ids, on=["player", "Team"], how="left", validate="many_to_one")
    out = sorted(set(x.loc[x["status"] != "ok", "player"]))
    x = x[x["status"] == "ok"].merge(scored[["player_id", f"ensemble_{s}", "actual", "den"]], on="player_id", how="left",
                                     validate="one_to_one", suffixes=("", "_scored"))
    done = x["actual"].notna()
    if done.sum() != len(scored) or len(scored) != res["counts"]["scored"] or x["player_id"].duplicated().any():
        raise SystemExit(f"{role}: the scored table does not fit the predictions")
    if not (x.loc[done, f"ensemble_{s}"] == x.loc[done, f"ensemble_{s}_scored"]).all():
        raise SystemExit(f"{role}: the scored table holds other predictions")
    mae = (x[f"ensemble_{s}"] - x["actual"]).abs().mean()
    if abs(mae - res["sets"]["A"]["models"][f"ensemble_{s}"]["mae"]) > 1e-9:
        raise SystemExit(f"{role}: the scored table gives another average error than the result file")
    rows = [dict(id=int(r["player_id"]), n=r["player"], t=None if r["Team"] == "- - -" else r["Team"], age=int(r["Age"]) + 1,
                 pred=r[f"ensemble_{s}"], mar=r[f"marcel_{s}"], last=r[last], lo=r["ci_lo80"], hi=r["ci_hi80"],
                 act=None if pd.isna(r["actual"]) else round(float(r["actual"]), 4), den=None if pd.isna(r["den"]) else int(r["den"]))
            for r in x.to_dict("records")]
    return rows, out


def summary(role: str, r: dict) -> dict:
    s, last = ROLES[role]
    m = r["sets"]["A"]["models"]
    return dict(counts=r["counts"], primary=r["primary"], interval80=r["sets"]["A"]["interval80"],
                mae={"model": m[f"ensemble_{s}"]["mae"], "marcel": m[f"marcel_{s}"]["mae"], "last": m[last]["mae"], "mean": m["mean"]["mae"]},
                gbm=m[f"pred_{s}"]["mae"], bias={"model": m[f"ensemble_{s}"]["bias"], "marcel": m[f"marcel_{s}"]["bias"]},
                slices={k: dict(n=v["paired"]["n"], model=v["ensemble"]["mae"], marcel=v["marcel"]["mae"], ci95=v["paired"]["ci95"])
                        for k, v in r["slices"].items()})


def past(role: str) -> list:
    s = json.loads((ROOT / "predictions/backtest/backtest_summary.json").read_text())[role]
    return [dict(year=r["year"], n=r["n_players"], ml=r["ml_mae"], marcel=r["marcel_mae"]) for r in [*s["cv_yearly"], s["holdout"]]]


def build() -> dict:
    res = json.loads((ROOT / "evaluation/results/results_2026.json").read_text())
    out = dict(year=res["outcome_season"], res={}, players={}, left_out={}, past={})
    for role in ROLES:
        out["players"][role], out["left_out"][role] = players(role, res[role])
        out["res"][role], out["past"][role] = summary(role, res[role]), past(role)
    # Why this forecast: the seasons before it (site_build/history.py). The values must be the ones the forecast used.
    h = json.loads((ROOT / "site_build/history.json").read_text())
    out["why"] = {"years": h["years"], "k": h["k"], "source": h["source"], "revision": h["revision"]}
    for role in ROLES:
        out["why"][role] = {k: h[role][k] for k in ("floor", "pairs", "avg")}
        if {str(p["id"]) for p in out["players"][role]} != set(h[role]["hist"]):
            raise SystemExit(f"{role}: history.json is for other players")
        for p in out["players"][role]:
            p["h"], p["like"] = h[role]["hist"][str(p["id"])], h[role]["like"][str(p["id"])]
    files = [*(ROOT / "predictions").rglob("*.csv"), *(ROOT / "evaluation/results").iterdir()]
    out["inputs"] = {str(p.relative_to(ROOT)): hashlib.md5(p.read_bytes()).hexdigest() for p in sorted(files)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    out = Path(ap.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)
    data = build()
    text = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    (out / "site.json").write_text(text, encoding="utf-8")
    print(f"site.json {len(text):,} bytes; " + ", ".join(f"{k}: {len(v)} players" for k, v in data["players"].items()))


if __name__ == "__main__":
    main()
