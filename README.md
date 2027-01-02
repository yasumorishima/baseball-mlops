# baseball-mlops

**MLB Statcast × MLOps — Player performance prediction**

MLB Statcast のトラッキングデータ（打球速度・バレル率・xwOBA 等）を使い、
次の年の選手成績を予測し、シーズン後に Marcel 法と比べて答え合わせをする。

> **現状**: 週次自動再学習・BigQuery・BQML・Cloud Run は 2026-04-19 に退役しました（PR #9）。公開ダッシュボードは GitHub Pages の静的サイト（https://yasumorishima.github.io/baseball-mlops/、2026-12-04 から）で、`predictions/` の CSV（2026 年向けの予測）と、その採点結果（`evaluation/results/`）を表示します。W&B Model Registry からモデルを読む `api/main.py` は現在どこにもデプロイしていません。 右上のボタンでライト／ダークを切り替えられます。
> 移行の経緯・退役した構成・過去の検討事項は [docs/history.md](docs/history.md) に移しました。

## ひと目でわかる

**問い**: 「去年までのデータから、MLB 選手の *来年の* 成績をどこまで当てられるか？」

- 打者は **wOBA**（出塁・長打をまとめた打撃の総合力。.320 前後が平均）、投手は **xFIP**（運に左右されにくい投球の実力指標。低いほど良い）を、翌年分について予測します。
- 比べる相手は **Marcel 法**（過去3年の成績を重み付けして平均に寄せ、年齢で補正する、昔からある定番の予測方法）です。
- **2026年の答え合わせ**: 開幕前に保存した予測は、打者も投手も Marcel 法より外れが小さくなりました（打者 377人で .0270 対 .0285、投手 320人で 0.449 対 0.483）。採点の決まりは成績を読む前に[凍結](evaluation/PREREG_2026.md)し、採点は1回だけ行いました（[すべての結果](evaluation/RESULTS_2026.md)）。
- 差は小さく（打者 5%、投手 7%）、300打席以上の打者では差がありませんでした。1年分だけの結果です。
- **過去の年**: 機械学習（LightGBM）だけの検証では、2020〜2025年のうち打者は6年すべて、投手は6年中5年で Marcel 法より外れが小さくなりました（2025年は調整に一度も使っていない年）。
- **舞台は本物の球場**: 選手を選ぶと、予想したときの球団の本拠地と、まわりの街に変わります。フェンスの距離は Baseball Savant、建物の場所は © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright)（[ODbL](https://opendatacommons.org/licenses/odbl/)）、客席・色・屋根は実物に似せて描いた絵です。
- **予測の理由も絵で**: 選手ごとに、2023〜2025年の成績・予測・実際を1本の線に並べ、成績がよく似ていた過去の50人が次の年にどうなったかを10個の玉で見せます。
- **見られるもの**: [公開サイト](https://yasumorishima.github.io/baseball-mlops/)で、選手ごとの予測と実際の成績、80%の幅を見られます。「選手」のページは、予測（輪）と実際（青い点）を1本の線の上に並べ、パソコンでは「点線に近いほど、予測どおり」の図も出ます。大きく違った選手には色が付きます。

![公開サイトの画面（答え合わせの玉、選手ごとの予測と実際の図、過去の年）](docs/images/site_tour.gif)

*公開サイトの画面です。最初の画面では選手1人が玉1個になって落ちてきます。黄色い所に落ちた選手が「ほぼ予測どおり」、右の青は予測より良かった選手、左のオレンジは悪かった選手です。玉や名前を押すと、その選手の結果が言葉で出ます。Marcel 法と玉でくらべるボタンもあります。細かい数字は「くわしい採点を見る」の中です。作り直すときは `node docs/site_gif.js <フォルダ>` のあと `python docs/make_readme_figs.py --site-gif <フォルダ>`。*

![2026年の外れ：この予測、Marcel法、平均、前の年と同じ](docs/images/result_2026.png)

![年ごとの予測のはずれ幅：機械学習と Marcel 法の比較](docs/images/backtest_ml_vs_marcel.png)

*図は `python docs/make_readme_figs.py` が `evaluation/results/results_2026.json` と `predictions/backtest/backtest_summary.json` から描いています（数字の手入力なし）。*

```mermaid
flowchart LR
  A["Baseball Savant / FanGraphs の<br>過去の選手成績"] --> B["Hugging Face の<br>共有データ"]
  B --> C["機械学習モデル<br>（LightGBM ほか）"]
  B --> D["Marcel 法<br>（比較の基準）"]
  C --> E["来年の予測<br>predictions/*.csv"]
  D --> E
  E --> G["2026年の成績で採点<br>evaluation/"]
  G --> F["公開サイト（GitHub Pages）で表示"]
```

| 環境 | URL |
|---|---|
| 公開サイト（GitHub Pages） | https://yasumorishima.github.io/baseball-mlops/ |

公開サイトは `site/`（HTML/JS、ライブラリなし）と `site_build/build.py`（`predictions/` と `evaluation/results/` から `site.json` を作る）で、`.github/workflows/pages.yml` が `master` への push ごとに作り直します。`tests/` が、サイトの数字と結論を pandas で計算し直して確かめます。ローカルでアプリを開くには `streamlit run streamlit/app.py`。Streamlit Community Cloud の公開（本番・develop とも）は 2026-12-04 に削除しました。

## 解説記事

- [Statcastデータで選手成績予測の精度は上がるか — Marcel法との比較](https://zenn.dev/shogaku/articles/baseball-mlops-statcast-vs-marcel)（Zenn）
- [Can Statcast Data Improve MLB Player Performance Predictions?](https://dev.to/yasumorishima/can-statcast-data-improve-mlb-player-performance-predictions-beating-marcel-with-lightgbm-1lb5)（DEV.to）

---

## 2026年の答え合わせ（開幕前に保存した予測）

| | 人数 | この予測 | Marcel 法 | 差（97.5%区間） | 読み |
|---|---|---|---|---|---|
| 打者 wOBA | 377 | **0.0270** | 0.0285 | -0.0016（-0.0030 〜 -0.0001） | Marcel 法より良い |
| 投手 xFIP | 320 | **0.449** | 0.483 | -0.034（-0.053 〜 -0.015） | Marcel 法より良い |

外れは |予測 − 実際| の平均。詳しい数字、選手の種類ごとの結果、もう1つの予測（`develop` の版）は [evaluation/RESULTS_2026.md](evaluation/RESULTS_2026.md)。下の過去の検証とは年も選手も違うので、数字どうしは直接比べられません。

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
| 球場補正 | 学習時は savant-extras で取得（pf_5yr）。現在の HF `park_factors` は Baseball Savant から |
| モデル管理 | W&B Model Registry（production タグ自動昇格） |
| ダッシュボード | GitHub Pages の静的サイト（`site/`）— 2026年の答え合わせ・選手ごとの予測と実際・過去の年。Streamlit 版はローカル用 |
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
  2026年の答え合わせ + 選手ごとの予測と実際 + 過去の年
  （site_build/build.py が predictions/ と evaluation/results/ から作る。Streamlit 版 streamlit/app.py はローカル用）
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
develop ─→  （公開なし。開発・検証用ブランチ）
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
| `park_factors` | Baseball Savant | 球場補正係数 |
| `oaa` / `oaa_team` / `catcher` | Statcast | 守備指標 |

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
