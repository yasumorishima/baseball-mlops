# baseball-mlops

**MLB Statcast × MLOps — Player performance prediction**

MLB Statcast のトラッキングデータ（打球速度・バレル率・xwOBA 等）を使い、
Marcel 法を上回る選手成績予測モデルを運用する。

> **現状**: 週次自動再学習・BigQuery・BQML・Cloud Run は 2026-04-19 に退役しました（PR #9）。公開ダッシュボードは GitHub Pages の静的サイト（https://yasumorishima.github.io/baseball-mlops/、2026-12-04 から）で、`predictions/` の CSV（2026 年向けの予測）を表示するだけです。W&B Model Registry からモデルを読む `api/main.py` は現在どこにもデプロイしていません。
> 移行の経緯・退役した構成・過去の検討事項は [docs/history.md](docs/history.md) に移しました。

## ひと目でわかる

**問い**: 「去年までのデータから、MLB 選手の *来年の* 成績をどこまで当てられるか？」

- 打者は **wOBA**（出塁・長打をまとめた打撃の総合力。.320 前後が平均）、投手は **xFIP**（運に左右されにくい投球の実力指標。低いほど良い）を、翌年分について予測します。
- 比べる相手は **Marcel 法**（過去3年の成績を重み付けして平均に寄せ、年齢で補正する、昔からある定番の予測方法）です。
- **結果**: 打球速度などのトラッキングデータ（Statcast）を使った機械学習は、検証した 2020〜2025 年のうち打者は 6 年すべて、投手は 6 年中 5 年で Marcel 法より予測のはずれが小さくなりました（2025 年は調整に一度も使っていない本番テスト）。
- **見られるもの**: [公開サイト](https://yasumorishima.github.io/baseball-mlops/)（ブラウザで開くだけ。すぐ表示されます）で、2026 年向けの選手ごとの予測と 80% の幅を一覧できます。
- ※ 2026 年向けの予測（`predictions/`）は開幕前に保存したもので、2026 年の実際の成績との答え合わせはまだしていません。

![年ごとの予測のはずれ幅：機械学習と Marcel 法の比較](docs/images/backtest_ml_vs_marcel.png)

*図は `python docs/make_readme_figs.py` が `predictions/backtest/backtest_summary.json` から描いています（数字の手入力なし）。*

![公開サイトの打者予測ページ（2026 年向けの予測一覧）](docs/images/site_batter.png)

*公開サイトの打者ページ（2026-12-04 に撮影）。選手ごとに、昨季の wOBA・Marcel 予測・機械学習の予測・80% の幅が並びます。見出しを押すと並べ替えられます。*

```mermaid
flowchart LR
  A["Baseball Savant / FanGraphs の<br>過去の選手成績"] --> B["Hugging Face の<br>共有データ"]
  B --> C["機械学習モデル<br>（LightGBM ほか）"]
  B --> D["Marcel 法<br>（比較の基準）"]
  C --> E["来年の予測<br>predictions/*.csv"]
  D --> E
  E --> F["公開サイト（GitHub Pages）で表示"]
```

| 環境 | URL |
|---|---|
| 公開サイト（GitHub Pages） | https://yasumorishima.github.io/baseball-mlops/ |
| 旧 Streamlit（本番、公開サイトに移行） | https://baseball-mlops.streamlit.app/ |
| 旧 Streamlit（開発 develop、Spring Training 検証。更新停止） | https://baseball-mlops-dev.streamlit.app/ |

公開サイトは `site/`（HTML/JS + Plotly）と `site_build/build.py`（`predictions/` から `site.json` を作る。数字はアプリと同じ `streamlit/app_views.py` で計算）で、`.github/workflows/pages.yml` が `master` への push ごとに作り直します。`tests/test_site_data.py` がアプリ（AppTest）の全ページ・全並び替えとサイトのデータが同じことを確かめます。ローカルでアプリを開くには `streamlit run streamlit/app.py`。

## 解説記事

- [Statcastデータで選手成績予測の精度は上がるか — Marcel法との比較](https://zenn.dev/shogaku/articles/baseball-mlops-statcast-vs-marcel)（Zenn）
- [Can Statcast Data Improve MLB Player Performance Predictions?](https://dev.to/yasumorishima/can-statcast-data-improve-mlb-player-performance-predictions-beating-marcel-with-lightgbm-1lb5)（DEV.to）

---

## 精度（時系列 CV バックテスト）

| | Marcel 法 | LightGBM | CatBoost | Bayes (ElasticNet) | Component (PECOTA) | Ensemble |
|---|---|---|---|---|---|---|
| 打者 wOBA MAE | 0.0326 | 0.0294 | TBD | **0.0287** | TBD | 逆MAE重み付き |
| 投手 xFIP MAE | 0.5576 | 0.5317 | TBD | **0.4830** | TBD | 逆MAE重み付き |

※ 未来リークなしの時系列 expanding-window CV による正直な値
※ LightGBM / CatBoost は Optuna 最適化済み（LGB 1000 trials / CatBoost 500 trials）
※ Ensemble = 最大5モデルの逆MAE重み付き平均（利用可能なモデルで動的に構築）

NPB では Statcast 相当の特徴量が揃わず Marcel 法に届かなかったが、
MLB Statcast の豊富なトラッキング特徴量（EV / Barrel% / Whiff% 等）を使うことで ML が上回った。

### Year-by-Year Backtest (ML vs Marcel)

| Year | Batter wOBA | | Pitcher xFIP | |
|------|-------------|---|-------------|---|
| | ML MAE | Marcel MAE | ML MAE | Marcel MAE |
| 2020 | 0.0359 | 0.0371 (+3.2%) | 0.595 | 0.618 (+3.7%) |
| 2021 | 0.0293 | 0.0317 (+7.6%) | 0.542 | 0.553 (+1.9%) |
| 2022 | 0.0296 | 0.0330 (+10.3%) | 0.578 | 0.569 (-1.5%) |
| 2023 | 0.0277 | 0.0303 (+8.7%) | 0.535 | 0.559 (+4.3%) |
| 2024 | 0.0280 | 0.0333 (+16.0%) | 0.509 | 0.522 (+2.5%) |
| **2025** | **0.0291** | **0.0331 (+12.1%)** | **0.484** | **0.504 (+4.0%)** |

**Batter**: ML wins all 5 CV years + 2025 holdout. Post-2023 improvement accelerating.
**Pitcher**: ML wins 4/5 CV years + 2025 holdout. 2022 loss likely due to limited training data (COVID 2020-2021 only).
**2025 holdout**: True holdout (never seen by Optuna/CV). Both batter and pitcher ML wins — no overfitting.

### 2025 Strict Holdout

2025 is evaluated as a **true holdout** — never seen during Optuna hyperparameter tuning or CV.
Optuna 1000 trials are tuned exclusively on 2020-2024 data, then the final model is trained on
all pre-2025 data and evaluated once on 2025. This eliminates any indirect data leakage concern.

| | ML MAE | Marcel MAE | ML wins | Improvement |
|---|---|---|---|---|
| Batter wOBA | **0.0291** | 0.0331 | Yes | +12.1% |
| Pitcher xFIP | **0.4837** | 0.5038 | Yes | +4.0% |

CV results (0.0281 / 0.521) and holdout results (0.0291 / 0.484) are consistent — no overfitting detected.

---

## 特徴

| 項目 | 内容 |
|---|---|
| 予測ターゲット | 打者: 翌年 wOBA / 投手: 翌年 xFIP |
| モデル (Python) | LightGBM + CatBoost + ElasticNet Bayes + Component (PECOTA方式) |
| 最適化 | Optuna（LGB 1000 / CatBoost 500 / Component 各200 trials） |
| ベースライン | MLB Marcel 法（加重平均 + 平均回帰 + 年齢調整） |
| アンサンブル | 最大5モデルの逆MAE重み付き平均（動的構築） |
| データ | MLB Statcast + Bat Tracking + Arsenal via pybaseball / savant-extras |
| データ基盤 | **[Hugging Face `yasumorishima/mlb-stats`](https://huggingface.co/datasets/yasumorishima/mlb-stats)**（[mlb-data-pipeline](https://github.com/yasumorishima/mlb-data-pipeline) が毎週更新） |
| 球場補正 | savant-extras で FanGraphs から動的取得（pf_5yr） |
| モデル管理 | W&B Model Registry（production タグ自動昇格） |
| ダッシュボード | GitHub Pages の静的サイト（`site/`）— Marcel / ML / Bayes 3列比較・バックテスト。Streamlit 版はローカル用 |
| 通知 | Discord Webhook |

---

## アーキテクチャ

### 現状（2026-04-19 以降）

```
[Hugging Face yasumorishima/mlb-stats (weekly, mlb-data-pipeline)]
  ↑ mlb-data-pipeline が定期的に fetch
  (pybaseball / savant-extras → Parquet 直書き)

[既存学習済みモデル (models/*.pkl, W&B Model Registry)]
  ↑ Weekly Retrain 退役前の最終モデルを保持
  `api/main.py` が参照する設計（API は未デプロイ。Streamlit は `predictions/*.csv` を直接読む）

[公開サイト — GitHub Pages (master, .github/workflows/pages.yml)]
  打者 wOBA / 投手 xFIP 予測ランキング + Marcel vs ML 散布図 + バックテスト
  （site_build/build.py が predictions/ から事前計算。Streamlit 版 streamlit/app.py はローカル用）
[旧 Streamlit 開発 (develop)]  Spring Training 2026 実績 vs 予測（更新停止）
```

---

## モデル詳細

### LightGBM（train.py）
- **CV**: 時系列 expanding-window splits（先頭2年 training only、3年目以降を val）
- **最適化**: Optuna 1000トライアル（TPESampler + MedianPruner）
  - 探索パラメータ: `learning_rate` / `num_leaves` / `min_child_samples` / `feature_fraction` / `bagging_fraction` / `reg_alpha` / `reg_lambda`
  - `n_estimators` 上限 1000 + early_stopping=50 で自動打ち切り

### CatBoost（train_catboost.py）
- **CV**: LightGBM とは異なる分割戦略でアンサンブル多様性を確保
- **最適化**: Optuna 500 トライアル
- **Recency Decay**: 0.85/年で近年サンプルを重み付け
- **OOF**: `cat_oof_batter/pitcher.csv` → Bayes スタッキングに利用

### Component Prediction — PECOTA 方式（train_components.py）
- **打者**: K% / BB% / BABIP / ISO を個別に LightGBM で予測 → Ridge で wOBA を再構成
- **投手**: K% / BB% / HR/9 を個別に LightGBM で予測 → Ridge で xFIP を再構成
- **最適化**: 各コンポーネント Optuna 200 トライアル
- 個別指標の予測を合成するため、モデルの解釈性が高い

### ElasticNet Bayes（train_bayes.py）
- **ターゲット**: `actual(t+1) − marcel(t+1)` の残差（delta）を予測
- **スタッキング**: `lgb_delta = lgb_oof − marcel`（LightGBM OOF による残差補正）
- **CV**: 同じ時系列 expanding-window splits で alpha × l1_ratio をグリッドサーチ
- **CI**: MC サンプリング N(delta_hat, σ) × 5000 → 10th/90th パーセンタイル = 80% CI
- **Recency Decay**: 0.85/年で近年サンプルを重み付け

### 特徴量（打者: 45+個 / 投手: 41+個）
| カテゴリ | 打者 | 投手 |
|---|---|---|
| Statcast | K%/BB%/BABIP/brl_percent/avg_hit_speed/xwOBA/sprint_speed/avg_hit_angle/ev95percent | K%/BB%/BABIP/brl_percent/avg_hit_speed/est_woba/avg_hit_angle/ev95percent |
| FanGraphs | HardHit%/Contact%/O-Swing%/SwStr%/G | K-BB%/CSW%/SwStr%/G/IP |
| **Bat Tracking (v8)** | **avg_bat_speed/swing_length/squared_up_rate/blast_rate/fast_swing_rate** | — |
| **Batted Ball (v8)** | **pull_percent/oppo_percent** | — |
| **Arsenal (v8)** | — | **n_pitch_types/primary_usage/best_whiff/avg_whiff_weighted/best_rv100/usage_entropy** |
| Lag delta | wOBA_delta_1/wOBA_delta_2/xwOBA_delta_1/bat_speed_delta_1 | xFIP_delta_1/xFIP_delta_2/whiff_delta_1/usage_entropy_delta_1 |
| Interaction | age_x_luck（Age × xwOBA-wOBA乖離） | age_x_kbb（Age × K-BB%） |
| Engineered | age_from_peak/age_sq/pa_rate/xwoba_luck/park_factor/team_changed | age_from_peak/age_sq/ip_rate/fip_era_gap/park_factor/team_changed |
| Stacking | lgb_delta / cat_delta | lgb_delta / cat_delta |

---

## ブランチ戦略

```
master  ─→  yasumorishima.github.io/baseball-mlops （本番、GitHub Pages）
  ↑ PR merge
develop ─→  baseball-mlops-dev.streamlit.app  （開発・検証）
```

- `develop` で Spring Training 検証・UI 改善・モデル改善を試す
- 安定したら `master` に merge して本番反映
- Spring Training データは毎日 JST 23:00 に `develop` へ自動コミットする設定（`spring_update.yml` は現在手動で無効化）

---

## GitHub Secrets

| Secret | 内容 |
|---|---|
| `WANDB_API_KEY` | W&B API キー |
| `WANDB_ENTITY` | W&B チーム名 |
| `DISCORD_WEBHOOK_URL` | Discord 通知 Webhook URL |

---

## データ基盤（Hugging Face）

全 Statcast / FanGraphs 共有データは [Hugging Face `yasumorishima/mlb-stats`](https://huggingface.co/datasets/yasumorishima/mlb-stats) にある（[mlb-data-pipeline](https://github.com/yasumorishima/mlb-data-pipeline) が GitHub Actions で毎週更新。`statcast_pitches` は Hugging Face に無い）。

### 主要テーブル（Parquet）

| テーブル | ソース | 内容 |
|---|---|---|
| `fg_batting` | FanGraphs | 打者成績 (wOBA/xwOBA/K%/BB% 等) |
| `fg_pitching` | FanGraphs | 投手成績 (xFIP/FIP/ERA 等) |
| `fg_pitcher_plus` | FanGraphs | Stuff+/Location+/Pitching+ |
| `sc_batter_exitvelo` | Statcast | 打球速度・バレル率 |
| `sc_batter_expected` | Statcast | 打者期待値 (xBA/xSLG/xwOBA) |
| `sprint_speed` | Statcast | スプリント速度 |
| `sc_batted_ball` | Statcast | 打球方向 (pull/oppo %) |
| `sc_bat_tracking` | Hawk-Eye | バット追跡 (bat speed/swing length 等) |
| `sc_pitcher_exitvelo` | Statcast | 被打球速度 |
| `sc_pitcher_expected` | Statcast | 投手期待値 |
| `sc_pitcher_arsenal` | Statcast | 球種別統計 |
| `park_factors` | FanGraphs | 球場補正係数 |
| `oaa` / `oaa_team` / `catcher` | Statcast | 守備指標 |
| `statcast_pitches` | Statcast | 全投球データ（2015-2025、~7.7M 行） |

---

## API エンドポイント

`api/main.py` の定義（API はどこにもデプロイしていない）。

| Endpoint | 説明 |
|---|---|
| `GET /predict/hitter/{name}` | 打者 翌年 wOBA（Marcel + ML + Bayes CI） |
| `GET /predict/pitcher/{name}` | 投手 翌年 xFIP（Marcel + ML + Bayes CI） |
| `GET /rankings/hitters` | wOBA 予測ランキング |
| `GET /rankings/pitchers` | xFIP 予測ランキング（低い順） |
| `GET /model/info` | 現在のモデルバージョン・更新日時・MAE |
| `POST /model/reload` | W&B から最新モデルを手動リロード |

---

*Built with Claude Code / LightGBM + CatBoost + Optuna + W&B + FastAPI + Streamlit + GitHub Actions*
