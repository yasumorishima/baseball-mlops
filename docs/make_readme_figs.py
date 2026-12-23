"""README figures: the 2026 result, the yearly prediction error (ML vs Marcel) and the site tour.

Reads only committed files: predictions/backtest/backtest_summary.json
(CV years 2020-2024 + 2025 strict holdout). No number is typed by hand.
(2026: evaluation/results/results_2026.json.)
Run from the repo root:  python docs/make_readme_figs.py [--site-gif <dir with the shots of docs/site_gif.js>]
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = ["WenQuanYi Zen Hei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "images"
ML, MARCEL = "#2a6fdb", "#9aa0a6"


def rows(role):
    s = json.loads((ROOT / "predictions/backtest/backtest_summary.json").read_text())[role]
    r = [dict(x, holdout=False) for x in s["cv_yearly"]]
    r.append(dict(s["holdout"], holdout=True))
    return r


def panel(ax, role, label, fmt):
    r = rows(role)
    wins = sum(x["ml_mae"] < x["marcel_mae"] for x in r)
    xs = range(len(r))
    w = 0.38
    ax.bar([x - w / 2 for x in xs], [x["marcel_mae"] for x in r], w, color=MARCEL, label="Marcel 法（従来の定番）")
    ax.bar([x + w / 2 for x in xs], [x["ml_mae"] for x in r], w, color=ML, label="機械学習（このリポジトリ）")
    top = max(max(x["marcel_mae"], x["ml_mae"]) for x in r)
    for i, x in enumerate(r):
        ax.text(i - w / 2, x["marcel_mae"] + top * 0.01, fmt.format(x["marcel_mae"]), ha="center", va="bottom", fontsize=8, color="#555")
        ax.text(i + w / 2, x["ml_mae"] + top * 0.01, fmt.format(x["ml_mae"]), ha="center", va="bottom", fontsize=8, color=ML)
    ax.set_xticks(list(xs))
    ax.set_xticklabels([f"{x['year']}\n(本番テスト)" if x["holdout"] else str(x["year"]) for x in r], fontsize=9)
    ax.set_ylim(0, top * 1.18)
    ax.set_title(f"{label}：{len(r)}年中{wins}年で機械学習の誤差が小さい", fontsize=11, loc="left")
    ax.set_ylabel("予測のはずれ幅（平均絶対誤差）\n小さいほど良い", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="y", labelsize=8)


def result():
    d = json.loads((ROOT / "evaluation/results/results_2026.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(10, 3))
    for ax, (role, s, last, name, fmt) in zip(axes, (("batter", "woba", "wOBA_last", "打者 wOBA", "{:.4f}"), ("pitcher", "xfip", "xFIP_last", "投手 xFIP", "{:.3f}"))):
        m, p = d[role]["sets"]["A"]["models"], d[role]["primary"]
        assert p["reading"] == "better"      # the title below says so
        v = [m[c]["mae"] for c in (last, "mean", f"marcel_{s}", f"ensemble_{s}")]
        ax.barh(["前の年と同じ", "全員を平均と見る", "Marcel 法", "この予測"], v, color=[MARCEL] * 3 + [ML], height=0.6)
        for i, x in enumerate(v):
            ax.text(x + max(v) * 0.01, i, fmt.format(x), va="center", fontsize=9)
        ax.set_xlim(0, max(v) * 1.15)
        ax.set_title(f"{name}（{p['n']}人）", fontsize=11, loc="left")
        ax.set_xticks([])
        ax.spines[["top", "right", "bottom"]].set_visible(False)
    fig.suptitle("2026年の答え合わせ：開幕前の予測は Marcel 法より外れが小さかった（短いほど当たり）", fontsize=12, x=0.02, ha="left")
    fig.tight_layout()
    fig.savefig(OUT / "result_2026.png", dpi=130)


def site_gif(folder):
    """Join the shots taken by docs/site_gif.js; the file name ends with how long a shot stays (ms)."""
    from PIL import Image
    files = sorted(Path(folder).glob("f*_*.png"))
    ims = [Image.open(f).convert("RGB") for f in files]
    ims = [im.resize((800, round(im.height * 800 / im.width)), Image.LANCZOS) for im in ims]
    ims = [im.quantize(colors=256, method=Image.Quantize.MAXCOVERAGE, dither=Image.Dither.NONE) if int(f.stem.split("_")[1]) > 1000 else im.quantize(colors=112, dither=Image.Dither.NONE) for f, im in zip(files, ims)]
    out = OUT / "site_tour.gif"
    ims[0].save(out, save_all=True, append_images=ims[1:], duration=[int(f.stem.split("_")[1]) for f in files], loop=0, optimize=True)
    print("wrote", out, out.stat().st_size)


def main():
    if "--site-gif" in sys.argv:
        return site_gif(sys.argv[sys.argv.index("--site-gif") + 1])
    result()
    OUT.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 7.4))
    panel(axes[0], "batter", "打者の翌年 wOBA（打撃の総合力）", "{:.4f}")
    panel(axes[1], "pitcher", "投手の翌年 xFIP（投球の実力指標）", "{:.3f}")
    axes[0].legend(frameon=False, fontsize=9, loc="upper right", ncol=2, bbox_to_anchor=(1, 1.02))
    fig.suptitle("翌年成績の予測：機械学習は従来の Marcel 法よりはずれが小さい年が多い", fontsize=12, x=0.02, ha="left")
    fig.text(0.02, 0.005, "2020-2024 は時系列の検証、2025 は調整に一度も使っていない本番テスト。出典: predictions/backtest/backtest_summary.json",
             fontsize=7.5, color="#666", ha="left")
    fig.tight_layout(rect=(0, 0.02, 1, 0.96))
    fig.savefig(OUT / "backtest_ml_vs_marcel.png", dpi=150)


if __name__ == "__main__":
    main()
