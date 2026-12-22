# PREREG 2026 — scoring the frozen 2026 predictions

Status: FROZEN when merged to `master` (md5 in `evaluation/MD5SUMS_prereg.txt`). Written with seasons up to 2025 only. A gap found before the run goes into `evaluation/AMENDMENTS.md` before the run; nothing changes after it.

## Question
Were the predictions saved before Opening Day 2026 closer to the 2026 season than the Marcel method?

"Marcel" is this repository's version (`src/train.py`): the last three seasons weighted 5/4/3, pulled towards fixed constants (.320 wOBA with 1,000 PA; 4.20 xFIP with 200 innings; the more playing time, the less), plus an age term (.003 wOBA / .006 xFIP per year from 27). A reading is about this version. Its constants need not equal the level of 2026, so part of a difference can come from the level; the bias of every column is reported for that reason.

## Inputs (frozen, never regenerated)
- **Set A** (the predictions on the public site): `predictions/batter_predictions.csv`, `pitcher_predictions.csv`, commit `4a6bae1`, 2026-03-16 06:03 UTC.
- **Set B** (later version): `develop@decbd23`, 2026-03-21 18:13 UTC, copied unchanged to `evaluation/inputs/setB/`. It was on the public `develop` branch, not on the present public site. Planned with 5 models, but its `component_*` columns are empty: they are not scored, and its ensemble puts Marcel in their place (Marcel's weight becomes 0.34 / 0.38), which pulls set B's difference to Marcel towards 0.
- **Known defect in the frozen files, found before the run:** the code that made the 2026 predictions filled the "two years ago" and "three years ago" inputs one season too early (2023 and 2022 instead of 2024 and 2023) for the machine-learning model (`_predict_next_season` in `src/train.py`). The predictions are scored as they were saved.
- The regular season was 2026-03-25 to 2026-09-27 (statsapi `/seasons/2026`). The commit times are git metadata.
- **Outcome tables:** HF `yasumorishima/mlb-stats` at revision `8766357cf4a21385b194f333c6cf9202d7689ca1`, `statsapi_batting` (`woba`) and `statsapi_pitching` (`xfip`), season 2026. Read from metadata columns only: 751 / 868 rows, `is_partial` all False, fetched 2026-12-21.

## What was already known about 2026
Not a blind test in the strict sense: 2026 player statistics were used before in other repositories of the same owner (decision pairs, `process_reliability` with 2025 → 2026 wOBA and ERA scored on 2026-12-22, a team-wins test, a bat-tracking site that shows 2026 wRC+). No use of these prediction files was found in them, and no 2026 `woba` / `xfip` value was compared with them. The predictions themselves were fixed before the season.

## Matching (2025 rows only, `evaluation/prepare_2026.py`)
- A player is matched by name (accents, dots and Jr. removed) **and** by the 2025 value: `*_last` in the file and the Stats API value differ by at most 0.006. Four pitchers are written differently in the Stats API (list `ALIAS`). Result: `evaluation/idmap_*.csv`, 537 of 537 batters and 475 of 475 pitchers matched.
- **Excluded: players who share a name with another player who played in the same role in 2022–2025**: 2 batters (Max Muncy, twice) and 2 pitchers (Luis Garcia, Logan Allen). The training code joined tables by name. For the two Max Muncys the inputs were mixed (the file has 16 rows for them); for the two pitchers they may have been, in the Savant joins. They are excluded in every comparison, not scored in some other way. Luis L. Ortiz stays: a second Luis Ortiz exists in the Stats API, but the files write his name with the initial.

## Scale
The predictions are on the FanGraphs scale, the outcome comes from the Stats API. On the 2025 season both agree: wOBA bias −0.00002, sd 0.0004 (n 537); xFIP bias +0.00001, sd 0.003 (n 475), correlation above 0.9999. **No conversion is applied.**

## Population
Matched, not excluded, and 2026 plate appearances ≥ 100 (batters) or outs ≥ 90, i.e. 30 innings (pitchers), with a value in the outcome column (a missing value is dropped and counted): the filters of the training targets in `src/train.py`. Season totals across teams. The numbers of players without a 2026 row in that role and of players below the floor are reported.

## Statistics
- **Primary, one per role:** set A, mean over players of |`ensemble` − actual| − |`marcel` − actual|. Interval: percentile bootstrap over players, 10,000 resamples, seed 20261222.
- Two roles are two tests, so the reading uses the **97.5% interval** (Bonferroni over 2); the 95% interval is printed next to it.
- **Reading:** interval entirely below 0 = *better than Marcel*; entirely above 0 = *worse*; otherwise *indistinguishable*, which does not mean equal.
- **Secondary (reported, no claim):** every model column of sets A and B, last season's value, and the 2026 mean of the scored players (known only afterwards) with MAE, RMSE, bias and the paired difference to Marcel; the share of players inside the 80% range `ci_lo80`–`ci_hi80` with a Wilson interval, counted below and above; the share of players for whom the ensemble was closer (that range belongs to the Bayes model, not to the ensemble).
- **Slices, all reported, descriptive only:** playing time (batters 100–299 / 300+ PA; pitchers 30–99 / 100+ innings) and age in 2025 (under 30 / 30+), each with MAE, paired difference and coverage.
- The 2025 holdout figures of the README are quoted next to the result and not tested against it.

## Expected resolution (`prepare_2026.py`, from the 2024 → 2025 share of players who reach the floor and the 2025 holdout MAE)
| | expected n | 97.5% half-width | expected difference if the ensemble is the right centre |
|---|---|---|---|
| batters | about 384 | about 0.0016 wOBA | −0.0024 |
| pitchers | about 314 | about 0.020 xFIP | −0.019 |

So batters can be decided if the ensemble is right; **for pitchers "indistinguishable" is likely even then.** A null is reported with these numbers.

## Run
`python evaluation/score_2026.py <dir> --score`: checks that every frozen file is listed and unchanged, refuses if `evaluation/results/` exists, and writes `results_2026.json` and one table per role (prediction and actual value of each scored player; the public site shows them). The code was rehearsed with 2025 in place of the outcome (those numbers mean nothing: 2025 was an input).
