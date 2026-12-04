"""
baseball-mlops Streamlit ダッシュボード

Marcel 予測 vs ML 予測 vs 実績 の 3 列比較
W&B モデルバージョン・最終更新日時を表示（API が動いているときのみ）

ローカル用。公開版は GitHub Pages の静的サイト（site/ + site_build/）で、
数字は同じ app_views.py から作っています。
"""

import os
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

st.set_page_config(
    page_title="baseball-mlops",
    page_icon="⚾",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown("""
<style>
@media (max-width: 768px) {
    [data-testid="stMetric"] { padding: 0.3rem 0.4rem; }
    [data-testid="stMetricLabel"] { font-size: 0.75rem !important; }
    [data-testid="stMetricValue"] { font-size: 1.1rem !important; }
    [data-testid="stHorizontalBlock"] { gap: 0.3rem !important; }
    .stDataFrame td, .stDataFrame th { font-size: 0.8rem !important; }
}
</style>
""", unsafe_allow_html=True)

API_URL = os.environ.get("API_URL", "http://localhost:8002")
# データの読み込みと表の計算は app_views.py（静的サイト site_build/ と共通）。
# predictions/ を優先、なければ data/projections/
sys.path.insert(0, str(Path(__file__).resolve().parent))


from app_views import (  # noqa: E402  (same folder; shared with site_build/)
    ABOUT_MD, KINDS, SPRING_NONE, SPRING_PATHS, backtest_view, ci_rows, coef_items, display_table,
    load_backtest_summary, load_bayes_coef, outliers_table, scatter_data,
    sort_options, top50,
)
from app_views import load_predictions as _load_predictions  # noqa: E402


# ---------------------------------------------------------------------------
# データ取得
# ---------------------------------------------------------------------------

@st.cache_data(ttl=3600)
def load_predictions(kind: str) -> pd.DataFrame:
    return _load_predictions(kind)


def get_model_info() -> dict:
    try:
        r = requests.get(f"{API_URL}/model/info", timeout=3)
        return r.json()
    except Exception:
        return {}


# ---------------------------------------------------------------------------
# ページ
# ---------------------------------------------------------------------------

def page_predictions(kind: str):
    k = KINDS[kind]
    s, m = k["stat"], k["metric"]
    fmt = ".3f" if kind == "batter" else ".2f"
    st.header(k["header"])
    df = load_predictions(kind)
    if df.empty:
        st.warning("予測データがありません。train.py を実行してください。")
        return

    # ソート
    opts = sort_options(df, kind)
    sort_label = st.radio("並び替え", [label for label, _ in opts], horizontal=True)
    col = dict(opts)[sort_label]
    df_show = top50(df, kind, col)

    # テーブル
    st.dataframe(display_table(df_show, kind), use_container_width=True, height=600)

    # CI バーチャート（Bayes あり時のみ）
    if f"bayes_{s}" in df.columns:
        st.subheader(k["ci_title"])
        df_ci = ci_rows(df_show, kind)
        if not df_ci.empty:
            fig_ci = go.Figure()
            fig_ci.add_trace(go.Bar(
                x=df_ci["player"],
                y=df_ci["value"],
                error_y=dict(
                    type="data",
                    symmetric=False,
                    array=df_ci["err_hi"].tolist(),
                    arrayminus=df_ci["err_lo"].tolist(),
                ),
                name=f"Bayes {m}",
                hovertemplate="<b>%{x}</b><br>Bayes: %{y:" + fmt + "}<extra></extra>",
            ))
            fig_ci.update_layout(
                xaxis_tickangle=-45,
                yaxis_title=f"予測 {m}",
                height=450,
            )
            st.plotly_chart(fig_ci, use_container_width=True)

    # β係数エクスパンダー
    items = coef_items(load_bayes_coef(), kind)
    if items:
        with st.expander("Bayes Ridge β係数（Statcast特徴量の寄与）"):
            names = [n for n, _ in items]
            values = [v for _, v in items]
            # 打者: 正 = 良い（青）／投手: xFIP は高いと悪いので正 = 赤
            pos, neg = ("#1a73e8", "#d93025") if kind == "batter" else ("#d93025", "#1a73e8")
            colors = [pos if v >= 0 else neg for v in values]
            fig_coef = go.Figure(go.Bar(
                x=values, y=names,
                orientation="h",
                marker_color=colors,
                hovertemplate="%{y}: %{x:.4f}<extra></extra>",
            ))
            fig_coef.update_layout(
                xaxis_title="β係数（z-score スケール）",
                height=max(250, len(names) * 35),
            )
            st.plotly_chart(fig_coef, use_container_width=True)

    # 散布図: Marcel vs ML（乖離Top10のみラベル表示、他はホバーで確認）
    st.subheader("Marcel vs ML — 乖離が大きい選手をハイライト")
    sc = scatter_data(df_show, kind)
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=sc["x"], y=sc["y"],
        mode="markers+text",
        text=sc["label"],
        textposition="top center",
        hovertemplate="<b>%{customdata}</b><br>Marcel: %{x:" + fmt + "}<br>ML: %{y:" + fmt
                      + "}<extra></extra>",
        customdata=sc["player"],
        marker=dict(
            size=9,
            color=sc["diff"],
            colorscale="RdYlGn" if kind == "batter" else "RdYlGn_r",
            showscale=True,
            colorbar=dict(title="|ML - Marcel|"),
        ),
    ))
    fig.add_shape(type="line", x0=sc["lo"], y0=sc["lo"], x1=sc["hi"], y1=sc["hi"],
                  line=dict(dash="dash", color="gray"))
    fig.update_layout(
        xaxis_title=f"Marcel 予測 {m}",
        yaxis_title=f"ML 予測 {m}",
        height=500,
    )
    st.plotly_chart(fig, use_container_width=True)


def page_batters():
    page_predictions("batter")


def page_pitchers():
    page_predictions("pitcher")


def page_spring():
    st.header("🌸 Spring Training 2026 検証")
    st.caption("オープン戦実績 vs モデル予測の比較（develop 環境のみ）")

    bat_spring_path = SPRING_PATHS["batter"]
    pit_spring_path = SPRING_PATHS["pitcher"]
    bat_pred = load_predictions("batter")
    pit_pred = load_predictions("pitcher")

    tab1, tab2 = st.tabs(["打者", "投手"])

    with tab1:
        if not bat_spring_path.exists():
            st.info(SPRING_NONE)
        elif bat_pred.empty:
            st.warning("予測データがありません。")
        else:
            spring = pd.read_csv(bat_spring_path)
            bat_merge_cols = ["player", "pred_woba", "marcel_woba"]
            if "ensemble_woba" in bat_pred.columns:
                bat_merge_cols.append("ensemble_woba")
            merged = spring.merge(bat_pred[bat_merge_cols], on="player", how="inner")
            if merged.empty:
                st.info(f"予測データと一致する選手が見つかりません（オープン戦出場: {len(spring)} 人）")
            else:
                disp_cols = ["player", "Team", "PA", "wOBA", "pred_woba", "marcel_woba"]
                disp_names = ["選手名", "チーム", "打席数", "実績wOBA", "ML予測", "Marcel予測"]
                if "ensemble_woba" in merged.columns:
                    disp_cols.append("ensemble_woba")
                    disp_names.append("アンサンブル予測")
                display = merged[disp_cols].copy()
                display.columns = disp_names
                display["ML誤差"] = (display["実績wOBA"] - display["ML予測"]).round(3)
                display["Marcel誤差"] = (display["実績wOBA"] - display["Marcel予測"]).round(3)
                st.dataframe(display.sort_values("打席数", ascending=False),
                             use_container_width=True)
                ml_mae = display["ML誤差"].abs().mean()
                mar_mae = display["Marcel誤差"].abs().mean()
                c1, c2 = st.columns(2)
                c1.metric("ML MAE (暫定)", f"{ml_mae:.4f}")
                c2.metric("Marcel MAE (暫定)", f"{mar_mae:.4f}",
                          delta=f"{mar_mae - ml_mae:+.4f}", delta_color="inverse")
                st.caption(f"※ オープン戦は参考値。サンプル数: {len(display)} 選手")

    with tab2:
        if not pit_spring_path.exists():
            st.info(SPRING_NONE)
        elif pit_pred.empty:
            st.warning("予測データがありません。")
        else:
            spring = pd.read_csv(pit_spring_path)
            pit_merge_cols = ["player", "pred_xfip", "marcel_xfip"]
            if "ensemble_xfip" in pit_pred.columns:
                pit_merge_cols.append("ensemble_xfip")
            merged = spring.merge(pit_pred[pit_merge_cols], on="player", how="inner")
            if merged.empty:
                st.info(f"予測データと一致する選手が見つかりません（オープン戦出場: {len(spring)} 人）")
            else:
                disp_cols = ["player", "Team", "IP", "xFIP", "pred_xfip", "marcel_xfip"]
                disp_names = ["選手名", "チーム", "投球回", "実績xFIP", "ML予測", "Marcel予測"]
                if "ensemble_xfip" in merged.columns:
                    disp_cols.append("ensemble_xfip")
                    disp_names.append("アンサンブル予測")
                display = merged[disp_cols].copy()
                display.columns = disp_names
                display["ML誤差"] = (display["実績xFIP"] - display["ML予測"]).round(3)
                display["Marcel誤差"] = (display["実績xFIP"] - display["Marcel予測"]).round(3)
                st.dataframe(display.sort_values("投球回", ascending=False),
                             use_container_width=True)
                ml_mae = display["ML誤差"].abs().mean()
                mar_mae = display["Marcel誤差"].abs().mean()
                c1, c2 = st.columns(2)
                c1.metric("ML MAE (暫定)", f"{ml_mae:.4f}")
                c2.metric("Marcel MAE (暫定)", f"{mar_mae:.4f}",
                          delta=f"{mar_mae - ml_mae:+.4f}", delta_color="inverse")
                st.caption(f"※ オープン戦は参考値。サンプル数: {len(display)} 選手")


def page_backtest():
    st.header("Backtest: Year-by-Year Stability")

    summary = load_backtest_summary()
    if summary is None:
        st.info("バックテスト未実行。GitHub Actions の Backtest Analysis を実行してください。")
        return

    tab_bat, tab_pit = st.tabs(["打者 wOBA", "投手 xFIP"])

    for tab, kind, metric in [(tab_bat, "batter", "wOBA"), (tab_pit, "pitcher", "xFIP")]:
        with tab:
            v = backtest_view(summary, kind)
            yearly = v["yearly"]

            # 全年度勝利かどうか
            if v["wins_all"]:
                st.success(f"ML は全 {v['total_years']} 年度で Marcel に勝利")
            else:
                st.warning(f"ML は {v['win_years']}/{v['total_years']} 年度で Marcel に勝利")

            # 年度別 MAE 棒グラフ
            st.subheader(f"年度別 MAE 比較 ({metric})")
            fig = go.Figure()
            fig.add_trace(go.Bar(
                x=yearly["year"], y=yearly["marcel_mae"],
                name="Marcel", marker_color="#9e9e9e",
            ))
            fig.add_trace(go.Bar(
                x=yearly["year"], y=yearly["ml_mae"],
                name="ML (LightGBM)", marker_color="#1a73e8",
            ))
            fig.update_layout(
                barmode="group",
                xaxis_title="Year", yaxis_title="MAE",
                xaxis=dict(dtick=1),
                height=400,
            )
            st.plotly_chart(fig, use_container_width=True)

            # 年度別テーブル
            st.dataframe(v["table"], use_container_width=True, hide_index=True)

            # Pre/Post 2023
            era = v["era"]
            if era:
                st.subheader("2023年ルール変更 前後比較")
                cols = st.columns(len(era))
                for col, (label, info) in zip(cols, era.items()):
                    period = "~2022" if "pre" in label else "2023~"
                    with col:
                        st.metric(f"{period} ML MAE", f"{info['ml_mae_weighted']:.4f}")
                        st.metric(f"{period} Marcel MAE", f"{info['marcel_mae_weighted']:.4f}",
                                  delta=f"{info['improvement_pct']:+.1f}%",
                                  delta_color="normal")
                        st.caption(f"{info['n_players_total']}選手, {info['years']}")

            # 2025 True Holdout
            holdout = v["holdout"]
            if holdout:
                st.subheader(f"{holdout['year']} True Holdout")
                st.caption("Optuna + CV では一切使用していない完全未知データでの評価")
                h1, h2, h3 = st.columns(3)
                h1.metric(f"ML MAE ({metric})", f"{holdout['ml_mae']:.4f}")
                h2.metric(f"Marcel MAE ({metric})", f"{holdout['marcel_mae']:.4f}",
                          delta=f"{holdout['improvement_pct']:+.1f}%",
                          delta_color="normal")
                h3.metric("選手数", holdout["n_players"])
                if holdout.get("ml_wins"):
                    st.success(f"ML は 2025 holdout でも Marcel に勝利（{holdout['improvement_pct']:.1f}% 改善）")
                else:
                    st.warning("Marcel が 2025 holdout で ML に勝利")

            # 大外れ選手
            outliers = outliers_table(kind)
            if outliers is not None:
                st.subheader("大外れ選手 TOP 20")
                st.dataframe(outliers, use_container_width=True, hide_index=True)
                st.caption("ケガ・急激な覚醒・移籍など、データに含まれない要因で予測が外れた可能性あり")


def page_about():
    st.header("このプロジェクトについて")
    st.markdown(ABOUT_MD)


# ---------------------------------------------------------------------------
# メイン
# ---------------------------------------------------------------------------

info = get_model_info()

# ヘッダー: モデル情報バッジ
col1, col2, col3 = st.columns([3, 2, 2])
with col1:
    st.title("⚾ baseball-mlops")
with col2:
    if info:
        st.metric("wOBA model", f"v{info.get('woba_model_version', '?')}")
with col3:
    if info:
        updated = info.get("last_updated", "")[:10]
        st.metric("最終更新", updated)

st.divider()

# メインエリアのナビ（サイドバーが閉じているスマホでも操作できる）
page = st.radio(
    "ページを選択",
    ["打者 wOBA 予測", "投手 xFIP 予測", "🌸 Spring Training 検証", "Backtest", "About"],
    horizontal=True,
    label_visibility="collapsed",
)

if page == "打者 wOBA 予測":
    page_batters()
elif page == "投手 xFIP 予測":
    page_pitchers()
elif page == "🌸 Spring Training 検証":
    page_spring()
elif page == "Backtest":
    page_backtest()
else:
    page_about()
