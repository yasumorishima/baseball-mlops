"""Write evaluation/RESULTS_2026.md from evaluation/results/results_2026.json (no number typed by hand).

    python evaluation/report_2026.py [--check]      # --check: stop if the file differs
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
NAME = {"ensemble": "公開した予測（組み合わせ）", "pred": "LightGBM", "cat": "CatBoost", "bayes": "ElasticNet（マーセル法の補正）",
        "marcel": "マーセル法", "last": "前の年と同じ", "mean": "採点した選手の平均（終わってからわかる値）"}
READ = {"better": "マーセル法より良い", "worse": "マーセル法より悪い", "indistinguishable": "区別できない"}
SLICE = {"less_playing_time": ("100〜299打席", "30〜99回"), "more_playing_time": ("300打席以上", "100回以上"),
         "age_under_30": ("30歳未満", "30歳未満"), "age_30_plus": ("30歳以上", "30歳以上")}


def make():
    d = json.loads((HERE / "results/results_2026.json").read_text())
    out = ["# 2026年の予測の採点結果", "", "決まりは `PREREG_2026.md`（2026年の成績を読む前に凍結）。このファイルは `report_2026.py` が `results/results_2026.json` から作ります。",
           "", "外れは |予測 − 実際| の平均。差は「予測の外れ − マーセル法の外れ」で、マイナスなら予測のほうが当たっています。", "", "## 結論", "",
           "| | 人数 | 予測の外れ | マーセル法の外れ | 差 | 97.5%区間（判定用） | 95%区間 | 読み |", "|---|---|---|---|---|---|---|---|"]
    for i, (r, ja, n) in enumerate((("batter", "打者 wOBA", 4), ("pitcher", "投手 xFIP", 3))):
        x, m = d[r], d[r]["sets"]["A"]["models"]
        s = "woba" if r == "batter" else "xfip"
        p, iv = x["primary"], lambda c: f"{c[0]:+.{n}f} 〜 {c[1]:+.{n}f}"      # noqa: E731
        out.append(f"| {ja} | {p['n']} | {m[f'ensemble_{s}']['mae']:.{n}f} | {m[f'marcel_{s}']['mae']:.{n}f} | {p['diff']:+.{n}f} | {iv(p['ci975'])} | {iv(p['ci95'])} | {READ[p['reading']]} |")
    out += ["", "1年分だけの結果です。マーセル法はこのリポジトリの作り方のもので、2026年の平均より高めに出ていました（下の「かたより」）。差の一部はそこから来ています。"]
    for i, (r, ja, n) in enumerate((("batter", "打者 wOBA", 4), ("pitcher", "投手 xFIP", 3))):
        x, c = d[r], d[r]["counts"]
        iv = lambda q: f"{q[0]:+.{n}f} 〜 {q[1]:+.{n}f}"      # noqa: E731
        out += ["", f"## {ja}", "", f"予測 {c['players_in_file']}人のうち、同名のため除外 {c['shared_name']}、2026年の出場なし {c['did_not_play']}、出場が基準未満 {c['below_floor']}、値なし {c['no_value']}、採点 {c['scored']}人。マーセル法より近かった選手は {x['primary']['share_closer']:.1%}（同じ {x['primary']['share_tied']:.1%}）。"]
        for s, label in (("A", "セットA（公開中の予測）"), ("B", "セットB（develop の後の版）")):
            out += ["", f"**{label}**", "", "| 予測方法 | 外れ | RMSE | かたより（予測 − 実際） | マーセル法との差 | 95%区間 |", "|---|---|---|---|---|---|"]
            for k, v in x["sets"][s]["models"].items():
                key = "last" if k.endswith("_last") else k.split("_")[0]
                q = v["vs_marcel"]
                out.append(f"| {NAME[key]} | {v['mae']:.{n}f} | {v['rmse']:.{n}f} | {v['bias']:+.{n}f} | " + (f"{q['diff']:+.{n}f} | {iv(q['ci95'])} |" if q else "– | – |"))
            v = x["sets"][s]["interval80"]
            out.append(f"\n80%の幅に入ったのは {v['k']} / {v['n']}人（{v['share']:.1%}、95%区間 {v['ci95'][0]:.1%} 〜 {v['ci95'][1]:.1%}）。下に外れ {v['below']}人、上に外れ {v['above']}人。")
        out += ["", "**選手の種類ごと（参考。結論には使わない）**", "", "| | 人数 | 予測の外れ | マーセル法の外れ | 差 | 95%区間 | 80%の幅に入った割合 |", "|---|---|---|---|---|---|---|"]
        for k, v in x["slices"].items():
            q = v["paired"]
            out.append(f"| {SLICE[k][i]} | {q['n']} | {v['ensemble']['mae']:.{n}f} | {v['marcel']['mae']:.{n}f} | {q['diff']:+.{n}f} | {iv(q['ci95'])} | {v['interval80']['share']:.1%} |")
    out += ["", "出典: MLB Stats API（MLB Advanced Media、HF `yasumorishima/mlb-stats` 経由）。予測の入力は Baseball Savant と FanGraphs。"]
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    f, text = HERE / "RESULTS_2026.md", make()
    if "--check" in sys.argv:
        sys.exit(0 if f.read_text(encoding="utf-8") == text else "RESULTS_2026.md differs from the result file")
    f.write_text(text, encoding="utf-8")
