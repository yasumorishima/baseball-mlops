"""Data behind every view of the dashboard, as plain pandas (no Streamlit).

Used by the local app only; the public site has its own build (`site_build/build.py`) since 2026-12-22:
- ``streamlit/app.py`` (local use; the Streamlit Cloud deployment is retired),

Reads only the committed files in ``predictions/`` (the frozen 2026 prediction
record and the backtest outputs); nothing here writes to them.
"""

import json
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parent.parent
PRED_DIR = BASE / "predictions"
PROJ_DIR = BASE / "data" / "projections"
BACKTEST_DIR = PRED_DIR / "backtest"

# Per role: target column stem, last-season column, sort direction (xFIP: low = good),
# rounding of the ML - Marcel column, the CI chart caption and the scatter axis padding.
KINDS = {
    "batter": dict(stat="woba", metric="wOBA", last="wOBA_last", ascending=False,
                   diff_round=3, pad=0.01, header="⚾ 打者 wOBA 予測（翌年）",
                   ci_title="Bayes 予測 + 80% 信頼区間（上位30名）"),
    "pitcher": dict(stat="xfip", metric="xFIP", last="xFIP_last", ascending=True,
                    diff_round=2, pad=0.1, header="⚾ 投手 xFIP 予測（翌年）",
                    ci_title="Bayes 予測 + 80% 信頼区間（上位30名、xFIP低い順）"),
}


def load_predictions(kind: str) -> pd.DataFrame:
    fname = "batter_predictions.csv" if kind == "batter" else "pitcher_predictions.csv"
    for d in [PRED_DIR, PROJ_DIR]:
        path = d / fname
        if path.exists():
            df = pd.read_csv(path)
            # players who share a name: their inputs may be mixed and the file repeats rows (evaluation/PREREG_2026.md)
            ids = pd.read_csv(BASE / "evaluation" / f"idmap_{kind}.csv")
            return df[~df["player"].isin(ids.loc[ids["status"] != "ok", "player"])].reset_index(drop=True)
    return pd.DataFrame()


def load_bayes_coef() -> dict:
    coef_path = PRED_DIR / "bayes_coef.json"
    if coef_path.exists():
        try:
            return json.loads(coef_path.read_text())
        except Exception:
            pass
    return {}


def sort_options(df: pd.DataFrame, kind: str) -> list:
    """[(label shown in the radio, column)] in the app's order."""
    s = KINDS[kind]["stat"]
    opts = [(f"ML予測 (pred_{s})", f"pred_{s}"), ("Marcel予測", f"marcel_{s}")]
    if f"bayes_{s}" in df.columns:
        opts.insert(1, ("Bayes予測", f"bayes_{s}"))
    if f"ensemble_{s}" in df.columns:
        opts.insert(1, ("アンサンブル予測", f"ensemble_{s}"))
    return opts


def top50(df: pd.DataFrame, kind: str, col: str) -> pd.DataFrame:
    return (df.sort_values(col, ascending=KINDS[kind]["ascending"])
            .head(50).reset_index(drop=True))


def display_table(df_show: pd.DataFrame, kind: str) -> pd.DataFrame:
    k = KINDS[kind]
    s, m = k["stat"], k["metric"]
    base_cols = ["player", "Team", "Age", k["last"], f"marcel_{s}", f"pred_{s}"]
    base_names = ["選手名", "チーム", "年齢", f"昨季{m}", "Marcel予測", "ML予測"]
    if f"bayes_{s}" in df_show.columns:
        base_cols += [f"bayes_{s}", "ci_lo80", "ci_hi80"]
        base_names += ["Bayes予測", "CI下限(80%)", "CI上限(80%)"]
    if f"ensemble_{s}" in df_show.columns:
        base_cols += [f"ensemble_{s}"]
        base_names += ["アンサンブル予測"]
    display = df_show[base_cols].copy()
    display.columns = base_names
    display["差 (ML-Marcel)"] = (display["ML予測"] - display["Marcel予測"]).round(k["diff_round"])
    return display


def ci_rows(df_show: pd.DataFrame, kind: str) -> pd.DataFrame:
    """Bayes estimate with its 80% interval as error bars (first 30 rows with an interval)."""
    b = f"bayes_{KINDS[kind]['stat']}"
    if b not in df_show.columns:
        return pd.DataFrame(columns=["player", "value", "err_lo", "err_hi"])
    df_ci = df_show.dropna(subset=[b, "ci_lo80", "ci_hi80"]).head(30)
    return pd.DataFrame({
        "player": df_ci["player"],
        "value": df_ci[b],
        "err_lo": (df_ci[b] - df_ci["ci_lo80"]).clip(lower=0),
        "err_hi": (df_ci["ci_hi80"] - df_ci[b]).clip(lower=0),
    }).reset_index(drop=True)


def coef_items(coef_data: dict, kind: str) -> list:
    """[(feature, beta)] sorted by |beta|, largest first."""
    if kind not in coef_data:
        return []
    items = sorted(coef_data[kind].items(), key=lambda x: abs(x[1]["coef"]), reverse=True)
    return [(name, v["coef"]) for name, v in items]


def scatter_data(df_show: pd.DataFrame, kind: str) -> dict:
    """Marcel vs ML; the 10 players with the largest |ML - Marcel| get a label."""
    k = KINDS[kind]
    s = k["stat"]
    diff = (df_show[f"pred_{s}"] - df_show[f"marcel_{s}"]).abs()
    top10_idx = diff.nlargest(10).index
    labels = df_show["player"].where(df_show.index.isin(top10_idx), "")
    lo = min(df_show[f"marcel_{s}"].min(), df_show[f"pred_{s}"].min()) - k["pad"]
    hi = max(df_show[f"marcel_{s}"].max(), df_show[f"pred_{s}"].max()) + k["pad"]
    return dict(x=df_show[f"marcel_{s}"].tolist(), y=df_show[f"pred_{s}"].tolist(),
                player=df_show["player"].tolist(), label=labels.tolist(),
                diff=diff.tolist(), lo=float(lo), hi=float(hi))


# ---------------------------------------------------------------------------
# Backtest
# ---------------------------------------------------------------------------

def load_backtest_summary():
    path = BACKTEST_DIR / "backtest_summary.json"
    if not path.exists():
        return None
    return json.loads(path.read_text())


def backtest_view(summary: dict, kind: str) -> dict:
    """The backtest page for one role.

    ``backtest_summary.json`` names the per-year cross-validation rows ``cv_yearly``
    (and ``cv_ml_wins_all_years`` / ``cv_total_years`` / ``cv_ml_win_years``); the
    app used to read ``yearly`` / ``ml_wins_all_years`` and stopped with a KeyError
    (measured 2026-12-04 with AppTest). Older summaries with the plain names still work.
    """
    data = summary[kind]

    def pick(*names):
        for n in names:
            if n in data:
                return data[n]
        raise KeyError(names[0])

    yearly = pd.DataFrame(pick("cv_yearly", "yearly"))
    table = yearly.copy()
    table.columns = ["年度", "選手数", "ML MAE", "Marcel MAE", "ML勝利", "改善率(%)"]
    return dict(
        wins_all=bool(pick("cv_ml_wins_all_years", "ml_wins_all_years")),
        total_years=int(pick("cv_total_years", "total_years")),
        win_years=int(pick("cv_ml_win_years", "ml_win_years")),
        yearly=yearly, table=table,
        era=data.get("era_split", {}), holdout=data.get("holdout", {}),
    )


OUTLIER_COLS = ["player", "season", "actual", "ml_pred", "marcel_pred", "ml_error",
                "ml_worse_than_marcel"]
OUTLIER_NAMES = ["選手名", "年度", "実績", "ML予測", "Marcel予測", "ML誤差", "MLがMarcelより悪い"]


def outliers_table(kind: str):
    path = BACKTEST_DIR / f"outliers_{kind}.csv"
    if not path.exists():
        return None
    outliers = pd.read_csv(path).head(20)
    return outliers[OUTLIER_COLS].rename(columns=dict(zip(OUTLIER_COLS, OUTLIER_NAMES)))


# Spring-training check (develop only): the CSVs were written by spring_update.yml,
# which is disabled; master has none of them.
SPRING_PATHS = {"batter": PRED_DIR / "spring_batting_2026.csv",
                "pitcher": PRED_DIR / "spring_pitching_2026.csv"}
SPRING_NONE = "オープン戦データはありません（取得ワークフロー spring_update は停止中です）。"


ABOUT_MD = """
    ### baseball-mlops

    **MLB Statcast × MLOps** — 選手成績予測パイプライン

    | 項目 | 内容 |
    |---|---|
    | データ | MLB Statcast (pybaseball) — EV / Barrel% / xwOBA / sprint speed 等 |
    | モデル | LightGBM（5-fold CV）|
    | ベースライン | Marcel 法（5/4/3 加重平均 + 平均回帰 + 年齢調整） |
    | 予測ターゲット | 打者: 翌年 wOBA / 投手: 翌年 xFIP |
    | 再学習 | GitHub Actions cron（毎週月曜）— 2026-04 に終了。表示中の予測は 2026 年開幕前に固定したもの |
    | モデル管理 | W&B Model Registry（production タグ）|
    | API | FastAPI — W&B からロード（現在はデプロイしていません） |

    ### NPB Hawk-Eye への移植

    Statcast = NPB Hawk-Eye と同じトラッキングデータ形式。
    `runs_per_game` パラメータを変えるだけで NPB にも対応できる設計。
    """
