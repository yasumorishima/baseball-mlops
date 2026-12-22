"""What the page says (site/logic.js, run in Node) equals a recomputation in pandas; every text exists in both languages."""
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="needs node")

from site_build import build as B  # noqa: E402


@pytest.fixture(scope="module")
def site():
    return B.build()


@pytest.fixture(scope="module")
def got(site, tmp_path_factory):
    f = tmp_path_factory.mktemp("front") / "site.json"
    f.write_text(json.dumps(site, ensure_ascii=False), encoding="utf-8")
    return json.loads(subprocess.run(["node", str(ROOT / "tests/site_front_check.js"), str(f)], capture_output=True, text=True, check=True).stdout)


@pytest.mark.parametrize("role,sign", [("batter", 1), ("pitcher", -1)])
def test_orders_and_places(site, got, role, sign):
    d = pd.DataFrame(site["players"][role]).sort_values("id")
    d["g"] = sign * (d["act"] - d["pred"])
    s = d.dropna(subset=["act"])
    want = {"pred": d.assign(k=-sign * d["pred"]), "act": s.assign(k=-sign * s["act"]), "up": s.assign(k=-s["g"]),
            "down": s.assign(k=s["g"]), "near": s.assign(k=s["g"].abs())}
    for key, x in want.items():
        k = dict(zip(x["id"], x["k"]))
        order = got["order"][f"{role}.{key}"]
        assert sorted(order) == sorted(k) and all(k[a] <= k[b] + 1e-12 for a, b in zip(order, order[1:])), key
    rank = {c: dict(zip(s["id"], (-sign * s[c]).rank(method="min").astype(int))) for c in ("pred", "act")}
    inside = dict(zip(s["id"], s["act"].between(s["lo"], s["hi"])))
    assert got["place"][role] == [[i, rank["pred"][i], rank["act"][i], bool(inside[i])] for i, *_ in got["place"][role]]


def test_rules(got):
    assert got["gain"] == [1, -1, None] and got["none"] is None
    assert got["edge"] == [True, True, False, False]
    assert got["made"] == ["narrow", "ok", "ok", "wide"]
    assert got["read"] == ["better", "indistinguishable", "indistinguishable", "worse"]
    assert got["range"] == {"batter": "wide", "pitcher": "ok"} and got["wins"] == {"batter": 6, "pitcher": 5}
    assert got["fold"] == ["joseramirez", "jtrealmuto", "petecrowarmstrong"]


def texts(expr):
    code = f"const m={{}};new Function('m',require('fs').readFileSync('site/text.js','utf8')+';m.T=TXT;m.J=PLAYER_JA;m.N=TEAMS')(m);console.log(JSON.stringify({expr}))"
    return json.loads(subprocess.run(["node", "-e", code], cwd=ROOT, capture_output=True, text=True, check=True).stdout)


def test_texts_exist_in_both_languages():
    ja, en = texts("(k=>[k(m.T.ja,''),k(m.T.en,'')])(function k(o,p){return typeof o==='object'?Object.entries(o).flatMap(([a,b])=>k(b,p+'.'+a)):[p+':'+typeof o]})")
    assert sorted(ja) == sorted(en)
    used = set(re.findall(r"\b(?:x|X\(\))\.([a-z_0-9]+)", (ROOT / "site/app.js").read_text(encoding="utf-8")))
    used |= {"up", "down"}     # x[key] in the two lists of the first page
    top = {k.split(".")[1].split(":")[0] for k in ja}
    assert used == top, (used - top, top - used)


def test_names(site):
    names, teams = texts("[Object.keys(m.J),Object.keys(m.N)]")
    every = [p for r in B.ROLES for p in site["players"][r]]
    assert set(names) <= {p["n"] for p in every} and {p["t"] for p in every} - {None} == set(teams) and len(teams) == 30
