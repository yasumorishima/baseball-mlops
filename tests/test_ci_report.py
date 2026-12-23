"""ci_report: a failure is called temporary only on evidence, and reporting never
changes a run's result. The log excerpts are lines from real failed runs."""
import importlib.util
import json
import pathlib
import subprocess
import sys

import pytest

SRC = pathlib.Path(__file__).resolve().parents[1] / ".github" / "scripts" / "ci_report.py"
spec = importlib.util.spec_from_file_location("ci_report", SRC)
C = importlib.util.module_from_spec(spec)
spec.loader.exec_module(C)

T = "2026-12-07T20:12:47.2123404Z "
PAGES = "\n".join(T + l for l in [                      # bat-tracking run 47908349950
    "Artifact github-pages has been successfully uploaded!",
    "##[group]Run actions/deploy-pages@v4",
    'Fetching artifact metadata for "github-pages" in this workflow run',
    "Found 0 artifact(s)",
    "##[error]Fetching artifact metadata failed. Is githubstatus.com reporting issues with API requests, Pages, or Actions?",
    '##[error]Error: No artifacts named "github-pages" were found for this workflow run.',
])
ABORT = "\n".join(T + l for l in [                      # mlb-data-pipeline run 47789254308
    "Every expected table was produced.",
    "terminate called without an active exception",
    "##[error]Process completed with exit code 134.",
])
PYTEST = "\n".join(T + l for l in [                     # npb-prediction run 46983056529
    "WARNING: Retrying after connection broken by 'ReadTimeoutError': /simple/pandas/",
    "=========================== short test summary info ============================",
    "ERROR tests/test_first_rows.py",
    "!!!!!!!!!!!!!!!!!!!! Interrupted: 1 error during collection !!!!!!!!!!!!!!!!!!!!",
    "##[error]Process completed with exit code 2.",
])
PIP = "\n".join(T + l for l in [                        # mlb-data-pipeline run 42581472508
    "urllib.error.HTTPError: HTTP Error 504: Gateway Time-out",
    "error: metadata-generation-failed",
    "##[error]Process completed with exit code 1.",
])


@pytest.mark.parametrize("log,kind", [(PAGES, "github"), (ABORT, "unknown"),
                                      (PYTEST, "tests"), (PIP, "network")])
def test_real_failures_are_sorted_as_they_were(log, kind):
    assert C.classify(log)[0] == kind


def test_a_temporary_word_far_from_the_error_or_outside_error_lines_proves_nothing():
    far = "\n".join(["HTTP Error 504: Gateway Time-out"] + ["ok"] * (C.WINDOW + 5)
                    + ["##[error]Process completed with exit code 1."])
    assert C.classify(far)[0] == "unknown"
    printed = "\n".join(["see githubstatus.com", "lost communication with the server",
                         "##[error]Process completed with exit code 1."])
    assert C.classify(printed)[0] == "unknown"       # GitHub patterns: error lines only
    assert C.classify("")[0] == "unknown"


def test_the_worst_job_decides():
    assert C.worst(["github", "tests", "network"]) == "tests"
    assert C.worst(["github", "unknown"]) == "unknown"
    assert C.worst(["github", "network"]) == "network"
    assert C.worst([]) == "unknown"


def test_verdicts():
    v = lambda *a: C.verdict(*a)[0]
    assert v("github", "schedule", "", False) == "放置でよい"
    assert v("network", "push", "毎週月曜の定期実行", False) == "放置でよい"
    assert v("github", "push", "", False) == "再実行だけ必要"
    assert v("github", "schedule", "", True) == "対応が必要"      # it came back
    for kind in ("tests", "unknown"):
        for event in ("schedule", "push"):
            assert v(kind, event, "毎週", False) == "対応が必要"


def test_the_issue_title_starts_with_the_prefix_that_finds_it_again():
    jobs = [{"name": "deploy", "step": "Run actions/deploy-pages@v4", "kind": "github",
             "errors": ["Fetching artifact metadata failed ```"], "tail": ["Found 0 artifact(s)"]}]
    title, body = C.build_issue("Pages", "schedule", "https://x/1", jobs, "", False)
    assert title == "[自動] Pages: 放置でよい（GitHub 側の一時的な失敗）"
    assert title.startswith(C.title_prefix("Pages"))
    assert body.startswith("🟢") and "https://x/1" in body and "Found 0 artifact(s)" in body
    assert body.count("```") == 4                    # a quoted line cannot open a block
    other = C.build_issue("Pages (pre-rendered)", "push", "u", jobs, "", False)[0]
    assert not other.startswith(C.title_prefix("Pages"))       # another workflow's issue


def test_what_the_job_results_mean():
    d = lambda **k: C.decide({n: {"result": r} for n, r in k.items()})
    assert d(build="success", deploy="failure") == "fail"
    assert d(build="success", deploy="success") == "ok"
    assert d(plan="success", games="skipped", deploy="success") == "ok"
    assert d(build="cancelled", deploy="skipped") == "cancelled"
    assert d(build="skipped", deploy="skipped") == "none"    # nothing ran: not a recovery
    assert C.decide({}) == "none"


def _run(tmp_path, monkeypatch, gh_script, *args):
    """Run the real entry point with a fake `gh` on PATH; return (rc, stdout, calls)."""
    fake = tmp_path / "gh"
    fake.write_text("#!/usr/bin/env python3\nimport sys, json, os\n"
                    "open(os.environ['CALLS'], 'a').write(json.dumps(sys.argv[1:]) + '\\n')\n"
                    + gh_script)
    fake.chmod(0o755)
    calls = tmp_path / "calls"
    calls.write_text("")
    env = {"PATH": f"{tmp_path}:/usr/bin:/bin", "CALLS": str(calls)}
    p = subprocess.run([sys.executable, str(SRC), "--repo", "o/r", "--run-id", "7",
                        "--workflow", "Pages", "--event", "schedule", *args],
                       capture_output=True, text=True, env=env)
    return p.returncode, p.stdout, [json.loads(l) for l in calls.read_text().splitlines()]


JOBS = json.dumps({"jobs": [{"id": 5, "name": "deploy", "conclusion": "failure",
                             "steps": [{"name": "Run actions/deploy-pages@v4", "conclusion": "failure"}]}]})
GH = f"""
a = sys.argv[2:]
url = next(x for x in a if x.startswith('repos/'))
if url.endswith('/logs'): print({PAGES!r})
elif '/jobs' in url: print({JOBS!r})
elif '-X' in a: open(os.environ['CALLS'] + '.data', 'a').write(sys.stdin.read() + chr(10)); print('{{"number": 3}}')
else: print(os.environ.get('ISSUES', '[]'))
"""


def test_a_failure_opens_one_issue_and_a_success_closes_it(tmp_path, monkeypatch):
    rc, out, calls = _run(tmp_path, monkeypatch, GH, "--mode", "fail")
    assert rc == 0 and "opened #3" in out
    posts = [c for c in calls if "-X" in c]
    assert posts == [["api", "-X", "POST", "repos/o/r/issues", "--input", "-"]]

    open_issue = ("os.environ['ISSUES'] = json.dumps([{'number': 9, 'title': 'x'}, "
                  "{'number': 4, 'title': '[自動] Pages: 放置でよい（…）'}])\n")
    rc, out, calls = _run(tmp_path, monkeypatch, open_issue + GH, "--mode", "fail")
    assert "commented on #4" in out and "対応が必要" in out      # second failure in a row
    rc, out, calls = _run(tmp_path, monkeypatch, open_issue + GH, "--mode", "ok")
    assert rc == 0 and "closed #4" in out
    assert [c[2:4] for c in calls if "-X" in c] == [["POST", "repos/o/r/issues/4/comments"],
                                                    ["PATCH", "repos/o/r/issues/4"]]
    sent = [json.loads(l) for l in (tmp_path / "calls.data").read_text().splitlines()]
    assert sent[-1]["state"] == "closed" and "回復" in sent[-2]["body"]
    rc, out, calls = _run(tmp_path, monkeypatch, GH, "--mode", "ok")
    assert "no open issue" in out and not [c for c in calls if "-X" in c]


def test_reporting_never_turns_a_run_red_and_a_missing_log_is_not_temporary(tmp_path, monkeypatch):
    down = "sys.stderr.write('gh: Server Error (HTTP 502)'); sys.exit(1)\n"
    src = SRC.read_text().replace("SLEEP = 10", "SLEEP = 0")
    fast = tmp_path / "ci_report_fast.py"
    fast.write_text(src)
    env = {"PATH": f"{tmp_path}:/usr/bin:/bin", "CALLS": str(tmp_path / "c")}
    (tmp_path / "gh").write_text("#!/usr/bin/env python3\nimport sys, os\n"
                                 "open(os.environ['CALLS'], 'a').write('x\\n')\n" + down)
    (tmp_path / "gh").chmod(0o755)
    p = subprocess.run([sys.executable, str(fast), "--repo", "o/r", "--run-id", "7", "--workflow",
                        "Pages", "--event", "push", "--mode", "ok"], capture_output=True, text=True, env=env)
    assert p.returncode == 0 and "::warning::" in p.stdout
    assert (tmp_path / "c").read_text().count("x") == C.TRIES    # asked again, then gave up

    nolog = GH.replace("print(" + repr(PAGES) + ")", "sys.stderr.write('HTTP 404'); sys.exit(1)")
    rc, out, _ = _run(tmp_path, monkeypatch, nolog, "--mode", "fail", "--dry-run")
    assert rc == 0 and "対応が必要" in out and "ログを取得できませんでした" in out


DBT = "\n".join(T + l for l in [                        # mlb-data-pipeline run 49321042142
    "\x1b[0m15:24:22  75 of 91 FAIL 3 assert_fip_matches_statsapi ......... [\x1b[31mFAIL 3\x1b[0m in 0.02s]",
    "\x1b[0m15:24:23  81 of 91 PASS assert_scouting_reliability_recomputed .. [\x1b[32mPASS\x1b[0m in 0.04s]",
    "\x1b[0m15:24:23  Done. PASS=79 WARN=1 ERROR=1 SKIP=10 NO-OP=0 REUSED=0 TOTAL=91",
    "##[error]Process completed with exit code 1.",
])


def test_a_dbt_data_test_failure_is_a_test_failure_and_is_named():
    lines = DBT.splitlines()
    long = "\n".join(lines[:1] + [T + "15:24:23  more output"] * 10 + lines[1:])   # as in the real log
    kind, _, tail = C.classify(long)
    assert kind == "tests"
    assert any("assert_fip_matches_statsapi" in l for l in tail)
    assert not any("\x1b" in l for l in tail)                     # colour codes removed
    passing = DBT.replace("FAIL 3 assert_fip", "PASS assert_fip")
    assert C.classify(passing)[0] == "unknown"                    # a PASS line is not a failure


def test_a_coloured_log_that_gh_refuses_is_fetched_with_the_flag(tmp_path, monkeypatch):
    # gh >= 2.9x refuses to print escape sequences unless --allow-escape-sequences is given.
    refuse = GH.replace(
        "if url.endswith('/logs'): print(" + repr(PAGES) + ")",
        "if url.endswith('/logs') and '--allow-escape-sequences' not in a:\n"
        "    sys.stderr.write('the response contains terminal escape sequences; "
        "pass --allow-escape-sequences to output it anyway'); sys.exit(1)\n"
        "elif url.endswith('/logs'): print(" + repr(DBT) + ")")
    rc, out, calls = _run(tmp_path, monkeypatch, refuse, "--mode", "fail", "--dry-run")
    assert rc == 0 and "テストの失敗" in out and "ログを取得できませんでした" not in out
    logs = [c for c in calls if c[-1].endswith("/logs")]
    assert len(logs) == 2 and "--allow-escape-sequences" in logs[1]


CANCELLED = json.dumps({"jobs": [{"id": 8, "name": "build", "conclusion": "cancelled",
                                  "steps": [{"name": "Set up job", "conclusion": "success"},
                                            {"name": "Open every page", "conclusion": "cancelled"}]}]})
NEEDS = '{"build": {"result": "cancelled"}, "deploy": {"result": "skipped"}}'


@pytest.mark.parametrize("notes,said", [                # wbc-scouting run 51242865123
    ("print(json.dumps([{'message': 'The job has exceeded the maximum execution time of 20m0s'}]))", "時間切れ"),
    ("print(json.dumps([{'message': 'The run was canceled by @someone.'}]))", None),
    ("sys.stderr.write('HTTP 403'); sys.exit(1)", "原因を自動で判定できない失敗"),
])
def test_a_job_that_ran_out_of_time_is_reported_and_one_stopped_by_hand_is_not(tmp_path, monkeypatch, notes, said):
    script = GH.replace(repr(JOBS), repr(CANCELLED)).replace(
        "if url.endswith('/logs')", "if url.endswith('/check-runs/8/annotations'):\n    " + notes
        + "\nelif url.endswith('/logs')")
    rc, out, calls = _run(tmp_path, monkeypatch, script, "--needs", NEEDS)
    assert rc == 0
    if said:
        assert "opened #3" in out and f"対応が必要（{said}）" in out and "Open every page" in out
    else:
        assert "stopped by hand" in out and not [c for c in calls if "-X" in c]
