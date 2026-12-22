"""Everything the pre-registration needs, from seasons <= 2025 only (no 2026 outcome is read).

    python evaluation/prepare_2026.py <dir with the pinned HF parquet files>

Writes evaluation/idmap_{batter,pitcher}.csv and prints the scale check, the exclusions and the expected resolution.
"""
import re
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROLES = {
    "batter": dict(src="statsapi_batting", out="woba", last="wOBA_last", den="plateAppearances", floor=100, sfx="woba", mae=0.0291),
    "pitcher": dict(src="statsapi_pitching", out="xfip", last="xFIP_last", den="outs", floor=90, sfx="xfip", mae=0.4837),
}
# FanGraphs name -> MLB Stats API name; accepted only if the 2025 value agrees too
ALIAS = {"louievarland": "louisvarland", "cameronschlittler": "camschlittler", "luislortiz": "luisortiz", "jacksonperkins": "jackperkins"}
TOL = 0.006      # rounding (0.0005 / 0.005) plus the largest 2025 difference between the two sources


def norm(s):
    s = "".join(c for c in unicodedata.normalize("NFKD", str(s)) if not unicodedata.combining(c)).lower()
    return re.sub(r"\b(jr|sr|ii|iii|iv)\b", "", re.sub(r"[^a-z ]", "", s)).replace(" ", "")


def read(d, r, years):
    x = pd.read_parquet(Path(d) / f"{r['src']}.parquet", columns=["season", "player_id", "name", r["out"], r["den"]],
                        filters=[("season", "in", years)])
    assert set(x["season"]) == set(years) and max(years) <= 2025
    return x.assign(key=x["name"].map(norm))


def id_map(d, role):
    r = ROLES[role]
    p = pd.read_csv(HERE.parent / "predictions" / f"{role}_predictions.csv")
    s = read(d, r, [2025])
    rows = []
    # names shared by two players who both played in this role in 2022-2025: the name-based joins may have mixed them
    h = read(d, r, [2022, 2023, 2024, 2025])
    h = h[h[r["den"]] > 0].drop_duplicates(["key", "player_id"])
    shared = set(h.loc[h["key"].duplicated(keep=False), "key"])
    for (name, team), g in p.groupby(["player", "Team"], sort=False):
        k = norm(name)
        hit = s[(s["key"] == ALIAS.get(k, k)) & ((s[r["out"]] - g[r["last"]].iloc[0]).abs() <= TOL)]
        rows.append(dict(player=name, Team=team, player_id=int(hit["player_id"].iloc[0]) if len(hit) == 1 else -1,
                         status="no_id" if len(hit) != 1 else "shared_name" if k in shared else "ok"))
    m = pd.DataFrame(rows)
    ids = m.loc[m["player_id"] > 0, "player_id"]
    assert not ids.duplicated().any()
    return m, s, p


def main(d):
    for role, r in ROLES.items():
        m, s, p = id_map(d, role)
        m.to_csv(HERE / f"idmap_{role}.csv", index=False)
        print(role, m["status"].value_counts().to_dict(), m[m["status"] != "ok"].values.tolist())
        x = p.drop_duplicates(["player", "Team"]).merge(m, on=["player", "Team"]).merge(s, on="player_id")
        e = x[r["out"]] - x[r["last"]]
        print(f"  scale 2025: n {len(x)}, bias {e.mean():+.5f}, sd {e.std():.5f}, max |d| {e.abs().max():.4f}, r {x[r['out']].corr(x[r['last']]):.6f}")
        # share of the 2024 players (same entry rule as the file: smallest 2025 playing time in it) reaching the floor a year later
        lo = int(x[r["den"]].min())
        a, b = read(d, r, [2024]), read(d, r, [2025])
        a = a[a[r["den"]] >= lo]
        share = a["player_id"].isin(b.loc[b[r["den"]] >= r["floor"], "player_id"]).mean()
        ok = x[x["status"] == "ok"]
        n = int(round(len(ok) * share))
        ens, mar = ok[f"ensemble_{r['sfx']}"].to_numpy(), ok[f"marcel_{r['sfx']}"].to_numpy()
        z = 2.241403     # 97.5% interval
        rng, sd = np.random.default_rng(1), r["mae"] * np.sqrt(np.pi / 2)
        for label, mid in (("ensemble right", ens), ("Marcel right", mar)):
            hw, mean = [], []
            for _ in range(400):
                i = rng.choice(len(ok), n, replace=False)
                y = mid[i] + rng.normal(0, sd, n)
                q = np.abs(ens[i] - y) - np.abs(mar[i] - y)
                hw.append(z * q.std(ddof=1) / np.sqrt(n)); mean.append(q.mean())
            print(f"  resolution, {label}: n {n} (entry >= {lo}, share {share:.3f}), 97.5% half-width {np.mean(hw):.5f}, expected difference {np.mean(mean):+.5f}")
        print(f"  mean |ensemble - Marcel| {np.abs(ens - mar).mean():.4f}")


if __name__ == "__main__":
    main(sys.argv[1])
