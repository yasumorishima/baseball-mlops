"""Score the frozen 2026 predictions once (rules: evaluation/PREREG_2026.md).

    python evaluation/score_2026.py <dir with the pinned HF parquet files> --rehearse   # outcome = 2025, prints only
    python evaluation/score_2026.py <dir> --score                                       # the one run, writes evaluation/results/
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "results"
SEED, N_BOOT = 20261222, 10_000
ROLES = {
    "batter": dict(src="statsapi_batting", out="woba", last="wOBA_last", den="plateAppearances", floor=100, cut=300, sfx="woba"),
    "pitcher": dict(src="statsapi_pitching", out="xfip", last="xFIP_last", den="outs", floor=90, cut=300, sfx="xfip"),
}


FROZEN = {"evaluation/PREREG_2026.md", "evaluation/prepare_2026.py", "evaluation/score_2026.py",
          *(f"{d}/{r}_predictions.csv" for d in ("predictions", "evaluation/inputs/setB") for r in ROLES),
          *(f"evaluation/idmap_{r}.csv" for r in ROLES), *(f"hf/{v['src']}.parquet" for v in ROLES.values())}


def check_md5(data_dir):
    """Every frozen file and both input tables must be listed and unchanged."""
    lines = [x.split("  ") for x in (HERE / "MD5SUMS_prereg.txt").read_text().splitlines()]
    if {n for _, n in lines} != FROZEN or len(lines) != len(FROZEN):
        raise SystemExit("MD5SUMS_prereg.txt does not list the frozen files")
    for want, name in lines:
        path = Path(data_dir) / name[3:] if name.startswith("hf/") else ROOT / name
        got = hashlib.md5(path.read_bytes()).hexdigest()
        if got != want:
            raise SystemExit(f"{name}: md5 {got}, registered {want}")


def outcome(data_dir, r, year):
    x = pd.read_parquet(Path(data_dir) / f"{r['src']}.parquet",
                        columns=["season", "player_id", r["out"], r["den"], "is_partial", "fetched_at"],
                        filters=[("season", "==", year)])
    assert len(x) and set(x["season"]) == {year} and not x["player_id"].duplicated().any()
    assert not x["is_partial"].any() and (pd.to_datetime(x["fetched_at"], utc=True) > pd.Timestamp("2026-09-28", tz="UTC")).all()
    return x[["player_id", r["out"], r["den"]]].rename(columns={r["out"]: "actual", r["den"]: "den"})


def population(data_dir, role, path, year):
    """One row per scored player, and the count of players lost at each step."""
    r = ROLES[role]
    p, m = pd.read_csv(path), pd.read_csv(HERE / f"idmap_{role}.csv")
    x = p.merge(m, on=["player", "Team"], how="left", validate="many_to_one")
    assert len(x) == len(p) and x["status"].notna().all()
    n = {"players_in_file": int(len(m)), "shared_name": int((m["status"] == "shared_name").sum()),
         "no_id": int((m["status"] == "no_id").sum())}
    x = x[x["status"] == "ok"]
    assert not x["player_id"].duplicated().any()
    x = x.merge(outcome(data_dir, r, year), on="player_id", how="left", validate="one_to_one")
    n["did_not_play"] = int(x["den"].isna().sum())
    n["below_floor"] = int((x["den"] < r["floor"]).sum())
    x = x[x["den"] >= r["floor"]]
    n["no_value"] = int(x["actual"].isna().sum())
    x = x[x["actual"].notna()]
    n["scored"] = int(len(x))
    return x.sort_values("player_id").reset_index(drop=True), n


def reading(lo, hi):
    return "better" if hi < 0 else "worse" if lo > 0 else "indistinguishable"


def paired(x, a, b):
    """MAE(a) - MAE(b) on the same players; bootstrap over players."""
    d = ((x[a] - x["actual"]).abs() - (x[b] - x["actual"]).abs()).to_numpy()
    i = np.random.default_rng(SEED).integers(0, len(d), (N_BOOT, len(d)))
    q = np.percentile(d[i].mean(axis=1), [1.25, 2.5, 97.5, 98.75])
    return dict(n=len(d), diff=float(d.mean()), ci95=[float(q[1]), float(q[2])], ci975=[float(q[0]), float(q[3])],
                share_closer=float((d < 0).mean()), share_tied=float((d == 0).mean()))


def errors(x, col):
    e = x[col] - x["actual"]
    return dict(mae=float(e.abs().mean()), rmse=float(np.sqrt((e ** 2).mean())), bias=float(e.mean()))


def wilson(k, n, z=1.959964):
    p, c = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / c, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / c
    return [float(mid - half), float(mid + half)]


def coverage(x, sfx):
    inside = (x["actual"] >= x["ci_lo80"]) & (x["actual"] <= x["ci_hi80"])
    k, n = int(inside.sum()), len(x)
    return dict(k=k, n=n, share=k / n, ci95=wilson(k, n), below=int((x["actual"] < x["ci_lo80"]).sum()),
                above=int((x["actual"] > x["ci_hi80"]).sum()))


def score_role(data_dir, role, year):
    r, s = ROLES[role], ROLES[role]["sfx"]
    a, n = population(data_dir, role, ROOT / "predictions" / f"{role}_predictions.csv", year)
    b, nb = population(data_dir, role, HERE / "inputs" / "setB" / f"{role}_predictions.csv", year)
    assert nb == n and (a["player_id"] == b["player_id"]).all() and (a["actual"] == b["actual"]).all()
    ens, mar = f"ensemble_{s}", f"marcel_{s}"
    main = paired(a, ens, mar)
    out = dict(counts=n, primary=dict(**main, reading=reading(*main["ci975"])), sets={})
    for label, x, extra in (("A", a, []), ("B", b, [f"cat_{s}"])):
        x["mean"] = x["actual"].mean()
        cols = [ens, f"pred_{s}", f"bayes_{s}", *extra, mar, r["last"], "mean"]
        assert x[cols].notna().all().all()
        out["sets"][label] = dict(models={c: dict(**errors(x, c), vs_marcel=None if c == mar else paired(x, c, mar)) for c in cols},
                                  interval80=coverage(x, s))
    heavy, old = a["den"] >= r["cut"], a["Age"] >= 30
    out["slices"] = {k: dict(ensemble=errors(a[m], ens), marcel=errors(a[m], mar), paired=paired(a[m], ens, mar), interval80=coverage(a[m], s))
                     for k, m in (("less_playing_time", ~heavy), ("more_playing_time", heavy), ("age_under_30", ~old), ("age_30_plus", old))}
    keep = ["player_id", "player", "Team", "Age", r["last"], mar, f"pred_{s}", f"bayes_{s}", ens, "ci_lo80", "ci_hi80", "actual", "den"]
    return out, a[keep]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--rehearse", action="store_true")
    g.add_argument("--score", action="store_true")
    args = ap.parse_args()
    if args.score:
        check_md5(args.data_dir)
        if OUT.exists():
            raise SystemExit("evaluation/results exists: the 2026 predictions are scored once")
    year = 2026 if args.score else 2025
    res, tables = {"outcome_season": year, "seed": SEED, "n_boot": N_BOOT}, {}
    for role in ROLES:
        res[role], tables[role] = score_role(args.data_dir, role, year)
    text = json.dumps(res, indent=1, ensure_ascii=False, allow_nan=False)
    if args.score:
        OUT.mkdir()
        (OUT / "results_2026.json").write_text(text + "\n")
        for role, t in tables.items():
            t.to_csv(OUT / f"scored_{role}.csv", index=False)
    print(text)


if __name__ == "__main__":
    main()
