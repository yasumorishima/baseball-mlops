#!/usr/bin/env python3
"""Tell the owner whether a failed workflow run needs them.

Called by the last job of a workflow (``if: always()``) with the results of the
jobs before it. On a failure it reads the failed jobs' logs, sorts the failure
into one of five kinds and opens one issue per workflow whose title starts with
the verdict:

    放置でよい      a temporary failure on GitHub's side or a network error,
                    and a later scheduled run does the work again
    再実行だけ必要  the same, but nothing runs this workflow again by itself
    対応が必要      a failed test, an unknown error, or a temporary-looking
                    failure that came back while the issue was still open

When a later run of the same workflow succeeds, the issue is closed with a
comment. An unknown error is never read as temporary. A job stopped by its time
limit counts as "cancelled" on GitHub, so it is told from a run stopped by hand
through the job's annotations (the calling job needs ``checks: read``).

Standard library + the ``gh`` CLI (present on GitHub-hosted runners). The same
file is copied into each repository; do not edit one copy only.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time

MARK = "[自動]"
MAX_JOBS = 5          # failed jobs whose log is read (a matrix can have dozens)
WINDOW = 60           # lines before the first error line that are searched
MAX_QUOTE = 12        # error lines quoted in the issue
TAIL = 8              # output lines before the first error quoted in the issue
TRIES = 3             # the API itself can answer 502
SLEEP = 10

TESTS = re.compile(
    r"^(FAILED|ERROR) \S*tests?[/\\]\S+"
    r"|^=+ .*\b\d+ (failed|errors?)\b.*=+$"
    r"|errors? during collection"
    r"|^\d+ OK, [1-9]\d* NG\b"
    r"|\b\d+ of \d+ FAIL \d+ \S+ \.\.\.",         # dbt: a data test returned rows
    re.M,
)
# Searched only in the lines the runner itself marked as errors.
GITHUB = re.compile(
    r"Fetching artifact metadata failed"
    r"|No artifacts named"
    r"|githubstatus\.com"
    r"|runner has received a shutdown signal"
    r"|lost communication with the server"
    r"|Failed to download action"
    r"|Deployment request failed"
    r"|Failed to create deployment \(status: 5\d\d\)"
    r"|Timeout reached, aborting"
    r"|HttpError: .*\b50[0234]\b"
    r"|Unable to download artifact"
    r"|ECONNRESET|ETIMEDOUT|EAI_AGAIN",
)
NETWORK = re.compile(
    r"ReadTimeout|Read timed out|Connection reset by peer|RemoteDisconnected"
    r"|Temporary failure in name resolution|Could not resolve host"
    r"|Max retries exceeded"
    r"|\b50[234] (Server Error|Bad Gateway|Service Unavailable|Gateway Time-?out)"
    r"|HTTP Error 50[234]|HTTP 50[234]\b|returned error: 50[234]"
    r"|429 Too Many Requests",
)
KIND_JA = {
    "github": "GitHub 側の一時的な失敗",
    "network": "通信の一時的な失敗",
    "timeout": "時間切れ",
    "tests": "テストの失敗",
    "unknown": "原因を自動で判定できない失敗",
}
RANK = {"github": 0, "network": 1, "timeout": 2, "tests": 3, "unknown": 4}
TIME_LIMIT = "exceeded the maximum execution time"
_STAMP = re.compile(r"^﻿?\d{4}-\d\d-\d\dT[\d:.]+Z ")
_ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")       # dbt and others colour their output


def clean(log: str) -> list[str]:
    return [_STAMP.sub("", _ANSI.sub("", line)) for line in log.splitlines()]


def classify(log: str) -> tuple[str, list[str], list[str]]:
    """(kind, error lines, output just before the first error) for one failed job's log."""
    lines = clean(log)
    idx = [i for i, l in enumerate(lines) if "##[error]" in l]
    errors = [lines[i].replace("##[error]", "").strip() for i in idx]
    first = idx[0] if idx else len(lines)
    before = lines[max(0, first - WINDOW):first]
    window = "\n".join(before)
    err_text = "\n".join(errors)
    tail = [l for l in before if l.strip() and not l.startswith("##[")][-TAIL:]
    failing = [l for l in before if TESTS.search(l) and l not in tail][:4]
    tail = failing + tail          # name the failing test even when it printed early
    if TESTS.search(window):
        kind = "tests"
    elif GITHUB.search(err_text):
        kind = "github"
    elif NETWORK.search(window) or NETWORK.search(err_text):
        kind = "network"
    else:
        kind = "unknown"
    return kind, errors, tail


def worst(kinds: list[str]) -> str:
    return max(kinds, key=RANK.__getitem__) if kinds else "unknown"


def verdict(kind: str, event: str, rerun_by: str, repeated: bool) -> tuple[str, str]:
    """(short verdict for the title, sentence for the body)."""
    if kind == "timeout":
        return "対応が必要", (
            "🔴 **対応が必要です。** 制限時間を過ぎて途中で止まり、最後まで終わっていません。"
            "どのステップに時間がかかったかを見てください。"
        )
    if kind in ("tests", "unknown"):
        return "対応が必要", "🔴 **対応が必要です。** 一時的な失敗とは判定できませんでした。"
    if repeated:
        return "対応が必要", (
            "🔴 **対応が必要です。** 一時的な失敗に見えますが、前回の失敗が回復しないまま"
            "続けて失敗しました。"
        )
    if event == "schedule" or rerun_by:
        when = rerun_by or "次回の定期実行"
        return "放置でよい", (
            f"🟢 **放置でかまいません。** 一時的な失敗で、コードやデータの問題ではありません。"
            f"{when}でやり直され、成功するとこのイシューは自動で閉じます。"
        )
    return "再実行だけ必要", (
        "🟡 **再実行だけ必要です。** 一時的な失敗で、コードやデータの問題ではありませんが、"
        "この実行は定期実行ではないため自動ではやり直されません。"
    )


def title_prefix(workflow: str) -> str:
    return f"{MARK} {workflow}:"


def build_issue(workflow, event, run_url, jobs, rerun_by, repeated):
    """jobs: [{name, step, kind, errors}] -> (title, body)."""
    kind = worst([j["kind"] for j in jobs])
    short, sentence = verdict(kind, event, rerun_by, repeated)
    title = f"{title_prefix(workflow)} {short}（{KIND_JA[kind]}）"
    out = [sentence, "", f"- 種類: {KIND_JA[kind]}", f"- ワークフロー: {workflow}（{event}）",
           f"- 実行: {run_url}", ""]
    for j in jobs:
        out.append(f"**失敗したジョブ: {j['name']}** / ステップ: {j['step'] or '不明'}"
                   f" / 判定: {KIND_JA[j['kind']]}")
        quote = [e[:300] for e in j["errors"][:MAX_QUOTE]] or ["（エラー行を取得できませんでした）"]
        out += ["```", *[q.replace("```", "'''") for q in quote], "```", ""]
        if j.get("tail"):
            out += ["直前の出力:", "```", *[t[:300].replace("```", "'''") for t in j["tail"]], "```", ""]
    out.append("このイシューはワークフローが自動で立てました（`.github/scripts/ci_report.py`）。")
    return title, "\n".join(out)


def decide(needs: dict) -> str:
    results = [v.get("result") for v in needs.values()]
    if "failure" in results:
        return "fail"
    if results and all(r in ("success", "skipped") for r in results) and "success" in results:
        return "ok"
    return "cancelled" if "cancelled" in results else "none"       # none: nothing ran


# ---- GitHub (gh CLI) -------------------------------------------------------
def gh(*args, data=None, text=False):
    for attempt in range(TRIES):
        p = _gh_once(args, data)
        if p.returncode and "--allow-escape-sequences" in p.stderr:
            # Newer gh refuses to print a coloured log (dbt) unless told to.
            p = _gh_once(("--allow-escape-sequences", *args), data)
        if not p.returncode or not re.search(r"HTTP 5\d\d|timeout|connection", p.stderr, re.I):
            break
        if attempt < TRIES - 1:
            time.sleep(SLEEP * (attempt + 1))
    if p.returncode:
        raise RuntimeError(f"gh api {' '.join(args[:3])}: {p.stderr.strip()[:300]}")
    return p.stdout if text else (json.loads(p.stdout) if p.stdout.strip() else None)


def _gh_once(args, data):
    return subprocess.run(["gh", "api", *args], input=json.dumps(data) if data is not None else None,
                          capture_output=True, text=True)


def failed_jobs(repo, run_id):
    jobs = gh(f"repos/{repo}/actions/runs/{run_id}/jobs?per_page=100&filter=latest")["jobs"]
    out = []
    for j in [j for j in jobs if j.get("conclusion") == "cancelled"][:MAX_JOBS]:
        step = next((s["name"] for s in j.get("steps", []) if s.get("conclusion") == "cancelled"), "")
        try:
            notes = [a["message"] for a in gh(f"repos/{repo}/check-runs/{j['id']}/annotations")]
            limit, kind = [m for m in notes if TIME_LIMIT in m], "timeout"
        except RuntimeError as e:       # cannot tell: say so rather than stay silent
            limit, kind = [f"止まった理由を取得できませんでした: {e}"], "unknown"
        if limit:
            out.append({"name": j["name"], "step": step, "kind": kind, "errors": limit, "tail": []})
    for j in [j for j in jobs if j.get("conclusion") == "failure"][:MAX_JOBS]:
        step = next((s["name"] for s in j.get("steps", []) if s.get("conclusion") == "failure"), "")
        try:
            kind, errors, tail = classify(gh(f"repos/{repo}/actions/jobs/{j['id']}/logs", text=True))
        except RuntimeError as e:       # no log = no evidence that it was temporary
            kind, errors, tail = "unknown", [f"ログを取得できませんでした: {e}"], []
        out.append({"name": j["name"], "step": step, "kind": kind, "errors": errors, "tail": tail})
    return out


def open_issue(repo, workflow):
    prefix = title_prefix(workflow)
    for i in gh(f"repos/{repo}/issues?state=open&per_page=100"):
        if "pull_request" not in i and i["title"].startswith(prefix):
            return i
    return None


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY"))
    ap.add_argument("--run-id", default=os.environ.get("GITHUB_RUN_ID"))
    ap.add_argument("--workflow", default=os.environ.get("GITHUB_WORKFLOW"))
    ap.add_argument("--event", default=os.environ.get("GITHUB_EVENT_NAME"))
    ap.add_argument("--needs", default=os.environ.get("NEEDS", ""), help="toJSON(needs)")
    ap.add_argument("--mode", choices=["auto", "fail", "ok"], default="auto")
    ap.add_argument("--rerun-by", default=os.environ.get("RERUN_BY", ""),
                    help="what runs this workflow again by itself, e.g. 毎週月曜の定期実行")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    mode = a.mode if a.mode != "auto" else decide(json.loads(a.needs or "{}"))
    run_url = f"{os.environ.get('GITHUB_SERVER_URL', 'https://github.com')}/{a.repo}/actions/runs/{a.run_id}"
    print(f"ci_report: mode={mode} workflow={a.workflow} event={a.event}")
    if mode == "none":
        return 0
    existing = open_issue(a.repo, a.workflow)
    if mode == "ok":
        if existing and not a.dry_run:
            n = existing["number"]
            gh("-X", "POST", f"repos/{a.repo}/issues/{n}/comments", "--input", "-",
               data={"body": f"✅ 回復しました。後の実行が成功したので閉じます: {run_url}"})
            gh("-X", "PATCH", f"repos/{a.repo}/issues/{n}", "--input", "-",
               data={"state": "closed", "state_reason": "completed"})
        print(f"ci_report: {'closed #%d' % existing['number'] if existing else 'no open issue'}")
        return 0
    jobs = failed_jobs(a.repo, a.run_id)
    if mode == "cancelled" and not jobs:
        print("ci_report: stopped by hand, nothing to report")
        return 0
    title, body = build_issue(a.workflow, a.event, run_url, jobs, a.rerun_by, bool(existing))
    print(title, body, sep="\n")
    if a.dry_run:
        return 0
    if existing:
        n = existing["number"]
        gh("-X", "POST", f"repos/{a.repo}/issues/{n}/comments", "--input", "-", data={"body": body})
        gh("-X", "PATCH", f"repos/{a.repo}/issues/{n}", "--input", "-", data={"title": title})
        print(f"ci_report: commented on #{n}")
    else:
        made = gh("-X", "POST", f"repos/{a.repo}/issues", "--input", "-",
                  data={"title": title, "body": body})
        print(f"ci_report: opened #{made['number']}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:      # reporting must never change a run's result
        print(f"::warning::ci_report could not report: {e}")
        sys.exit(0)
