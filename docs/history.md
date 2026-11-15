# baseball-mlops — 履歴と退役した構成

README から移した記述です（2026-11-15）。本文は README にあったときのまま一字も変えていません。現在の状態は [README](../README.md) を見てください。

## 2026-04-19 インフラ移行のお知らせ（README 冒頭にあったもの）

> **📢 2026-04-19 インフラ移行**
> BigQuery `mlb_shared` / BQML モデル群 / Cloud Run / 週次自動再学習ワークフローは全て退役しました。
> - データ基盤: BigQuery → RPi5 Parquet → **[Hugging Face `yasumorishima/mlb-stats`](https://huggingface.co/datasets/yasumorishima/mlb-stats)**（RPi5 の保存先は 2026-10-08 時点で存在しない）
> - 訓練パイプライン: 一旦撤去（BQML 6 SQL・`weekly_retrain.yml`・`gcp_deploy.yml`・`bqml_train.py`・`load_to_bq.py` を削除）
> - 本番 API: Cloud Run 未使用（Dockerfile と docker-compose.yml は将来の RPi5 Docker デプロイ用に保持）
> - **Streamlit ダッシュボードと W&B Model Registry 連携の推論ランタイムは従来通り稼働**
> - 訓練パイプラインは RPi5 Parquet 前提で別セッションにて再設計予定

## 「特徴」表から移した退役済みの行

| 項目 | 内容 |
|---|---|
| ~~モデル (BQML)~~ | ~~Boosted Tree Regressor + 線形回帰~~ — **2026-04-19 退役** |
| ~~自動再学習~~ | ~~GitHub Actions cron（毎週月曜 JST 11:00）~~ — **2026-04-19 撤去、再設計待ち** |
| ~~API (本番)~~ | ~~Cloud Run — FastAPI サーバーレスコンテナ~~ — **未使用** |
| API 構成 | Dockerfile + docker-compose.yml は RPi5 Docker 用に残存（将来の port 8003+ デプロイ想定、8002 は hormuz 衝突） |

## アーキテクチャ: 過去の構成と再設計方針

### 過去の構成（2026-04-19 まで、参考）

従来は GitHub Actions 週次 cron で Statcast fetch → LightGBM/CatBoost/ElasticNet/Component/Ensemble 学習 → BQML 学習 → Cloud Run デプロイを回していた。BQ `mlb_shared` 退役と長期的な CI 不稼働（3 ヶ月間 Weekly Retrain 全 failure/cancelled）を受けて、訓練パイプラインは一旦撤去。

現存する訓練コード: `src/train.py` / `src/train_catboost.py` / `src/train_components.py` / `src/train_bayes.py` / `src/ensemble.py` / `src/backtest.py` / `src/fetch_statcast.py` / `src/fetch_spring_training.py`（全て CSV ベース、BQ 非依存）。

削除: `src/bqml_train.py` / `src/load_to_bq.py` / `sql/*.sql` 5 本 / `.github/workflows/{weekly_retrain,gcp_deploy}.yml`。

### 将来の再設計方針

- データ転送: RPi5 Parquet → GH Actions ubuntu-latest へ Tailscale + rsync で取得（予定）
- 訓練環境: ubuntu-latest（RPi5 ARM は Optuna 1000 trials には力不足）
- API: 必要になれば Dockerfile を RPi5 Docker で起動（port 8003 以降）

## GitHub Secrets: 不要化した Secret

> ~~`GCP_SA_KEY`~~ / ~~`API_RELOAD_URL`~~ は 2026-04-19 に不要化（BQ + Cloud Run 退役、RPi5 API 未稼働）。

## データ基盤: BigQuery ミラーと退役済みの資源

2026-04-19 まで BigQuery `data-platform-490901.mlb_shared` がミラーとして存在したが、依存先の CI が長期不稼働・BQML 訓練も停止していたため退役。

### 退役済み（2026-04-19）

- **BigQuery dataset `data-platform-490901.mlb_shared`** — `bq rm -r -f -d` 実行済
- **BQML models**: `bqml_batter_woba` / `bqml_pitcher_xfip` / `_linear` 4 本 — SQL ファイル削除、再設計で Python ML に移行予定
- **Analysis views**: `v_batter_trend` / `v_pitcher_trend` / `v_batted_ball_leaders` / `v_pitcher_arsenal` / `v_park_effects` / `v_model_comparison` / `v_data_coverage` — 退役
- **raw_* 13 テーブル**: baseball-mlops 側で `fetch_statcast.py` から再生成可能（BQ への書き出しは不要化）

## 過去の「今後の検討」

README の末尾にあった検討事項です。

## 今後の検討

### モデル改善
| 項目 | 概要 | 期待効果 |
|---|---|---|
| **Marcel 重みの MLB 最適化** | 現在 Tango 原典値（5/4/3、REG_PA=1200）を使用。NPB では最適化で MAE 1.4% 改善実績あり。MLB Statcast 期（2015〜）データでグリッドサーチ + ブートストラップ検定で再評価する | ベースライン精度向上 |
| **Neural Network（TabNet / FT-Transformer）** | テーブルデータ向け深層学習。LGB/Cat とは異なる非線形パターンを学習 | アンサンブル多様性向上 |
| **Similarity-Based Prediction** | 過去の類似選手キャリアパスから予測（PECOTA original approach） | 急激な衰退・ブレイクアウト検出 |
| **Pitch-Level Features** | 球種別 Stuff+ / Location+ をピッチレベルで集約 | 投手予測の精度向上 |
| **Platoon Splits** | 対左/対右の成績差を特徴量に追加 | プラトーン選手の精度向上 |
| **Injury / Workload Features** | IL 日数・前年投球数・WAR推移から故障リスクを加味 | 稼働率の予測 |
| **Bayesian Hyperparameter Transfer** | 前週の Optuna best_params を初期値に warm-start | 学習時間短縮 |

### データ拡張
| 項目 | 概要 |
|---|---|
| **Minor League Statcast** | MiLB Hawk-Eye データ（取得可能になり次第） |
| **Catcher Framing** | 捕手フレーミング指標の投手特徴量への反映 |
| **Defensive Metrics** | OAA / DRS をポジション別に取得 |

### インフラ・運用
| 項目 | 概要 |
|---|---|
| **A/B テスト基盤** | 新モデルと production モデルを並行評価し自動昇格 |
| **Data Drift 検出** | 入力特徴量の分布変化を W&B で監視・アラート |
| **Streamlit 選手比較機能** | 2選手の予測・特徴量を横並び比較 |
| **API レスポンスキャッシュ** | Redis で予測結果をキャッシュし応答速度向上 |

### NPB Hawk-Eye への移植

Statcast = Hawk-Eye と同じトラッキングデータ形式。
NPB Hawk-Eye データ公開後、`fetch_statcast.py` のデータソースを差し替えるだけで移植可能な設計。

