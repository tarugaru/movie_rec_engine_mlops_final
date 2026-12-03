# Monitoring and drift-testing plan (Ellie)

Goal: prove that the deployed model is watched, that a clean batch is quiet, and that every kind of corruption
we can think of is caught and explained. Code lives in `monitoring/`; tests in `tests/test_monitoring_*.py` and
`tests/test_drift_injector.py`.

## 1. What is monitored

| Layer | What | Source | Tool |
|---|---|---|---|
| Inputs | PSI on 7 numeric/categorical features + 18 genre flags | `request_log.inputs_json` | Evidently `ValueDrift(method=psi)` |
| Outputs | PSI on the predicted rating | `request_log.prediction` | Evidently |
| Quality | RMSE vs. clean baseline (and NDCG@10 from top-10 lists) | `request_log.true_rating`, backfilled | Evidently `RMSE` + `src/metrics.py` |
| Data quality | schema (columns, dtypes), ranges, allowed values | request frame | `check_schema`, `check_ranges` |
| Coverage | unseen-ID rate (fallback share) | `request_log.fallback_reason` | wrapper |
| API guard | HTTP 422 count for rejected requests | scenario replay | replay script (Week 3) |

Evidently is pinned to **0.7.23** and imported in exactly one file, `monitoring/evidently_wrapper.py`
(`run_monitoring()`); the wrapper raises if a different version is installed.

## 2. Thresholds (`monitoring/thresholds.py`)

| Signal | Watch | Alert |
|---|---|---|
| Feature PSI / prediction PSI | >= 0.1 | >= 0.2 (re-tune in Week 3) |
| RMSE | | > 15% above baseline (needs >= 200 labelled rows) |
| NDCG@10 | | > 15% below baseline |
| Unseen-ID rate | | > 10% of requests |
| Schema or range violation | | any |

Natural drift sets the floor: run `python -m monitoring.noise_floor` (writes `docs/noise_floor.csv` and
`docs/noise_floor_summary.json`). It reports PSI between random halves of the clean test file, between consecutive
months of train+val, and between train/val/test. **The alert level must sit above the largest natural PSI.**

Noise-floor results (`python -m monitoring.noise_floor`, real ML-1M data):

| Comparison | Max PSI | 95th pct PSI | Worst feature |
|---|---|---|---|
| split_half (20 repeats) | 0.0013 | 0.0005 | occupation |
| month_to_month (May 2000 to Jan 2001, 8 pairs) | 0.3155 | 0.1049 | occupation (2000-09 → 2000-10) |
| split_pairs (train/val/test) | 0.1153 | 0.0523 | item_rating_count (train → test) |

ML-1M activity is concentrated in 2000. From February 2001 on, each month has fewer than 250 distinct users, so
per-user features such as occupation are not comparable between windows. Month-to-month PSI was therefore computed
only for windows with at least 2,000 ratings and 300 distinct users (May 2000 to January 2001; 357 to 2,270
users per window).

Reading the results:
- The clean check is safe: split_half is 0.0013, about 150x below the 0.2 alert level.
- Of the 216 month-to-month values, 5 (2.3%) exceed 0.2: four on occupation and one on user_rating_count.
  No genre or item-level feature exceeds 0.2.
- The largest value (occupation, Sep → Oct 2000) comes from windows of about 490 and 420 users. Ratings cluster
  by user, so the effective sample is closer to the number of users than the number of rows, and a 21-category
  feature like occupation moves with which users happen to be active. We treat this as natural population
  variation plus sampling noise, not model-relevant drift.
- The 95th percentile (0.099) is consistent with the "up to about 0.1 month to month" in the EDA.
- train → test reaches 0.115 on item_rating_count, which is why the Evidently reference is a half of the
  test file rather than the training data.
- Monitored `user_mean_rating` and `item_mean_rating` are shrunk with the training pseudo-count (5, read from
  `configs/best.json`), exactly as the served MF predictor writes them to the request log. A parity test
  (`tests/test_monitoring_parity.py`) enforces that the monitoring frame and the logged features agree.
- Decision: keep the alert at 0.2 (1.7x above the largest split_half/split_pairs value). Batches with few
  distinct users can false-alarm on user-level features, so the monitoring DAG should skip user-level drift
  checks below about 300 distinct users (planned for Week 3).

## 3. Clean baseline design

The clean test file is the Evidently reference. To avoid comparing a file with itself it is split into two random
halves (`split_reference_and_batch`): half A is the reference, half B is the clean batch sent through the API.
Both halves must be scored by the model so prediction drift has a reference. Pass criterion: no alert.
The test file is only read through `data_io.load_split`, which checks its hash against `data/split_manifest.json`.

## 4. Drift scenarios (`monitoring/drift_injector.py`)

Every scenario produces a corrupted frame, matching `POST /predict` bodies, and the labels to backfill.

| Scenario | How it is built | Expected to fire |
|---|---|---|
| clean (control) | untouched rows | nothing |
| demographic_drift | 60% of requests from female users aged <= 25 | data_drift (gender, age), prediction_drift |
| genre_skew | 70% of requests for Horror / Sci-Fi movies | data_drift (genre flags), prediction_drift |
| concept_drift_flip_genre | true ratings of Comedy movies become 6 - r | rmse_rise, ndcg_drop; data_drift stays quiet |
| concept_drift_noise | Gaussian noise (sd 1.0) added to true ratings | rmse_rise, ndcg_drop |
| unseen_ids | 30% unseen users, 30% unseen movies (ids from 900000) | unseen_id_rate (API answers with fallback=true) |
| out_of_range | age -5/200, year 3025/1066, counts 10^7, occupation 99, mean rating 9.9 in 30% of rows | range_violation; API returns 422 |
| schema_rename / drop / dtype / extra | rename `movie_year`, drop `movie_id`, send age as string, add `device` | schema_mismatch; API returns 422 |
| swapped_columns | swap `user_rating_count` and `item_rating_count` | data_drift on both (accepted by API) |
| concept_drift_shrink (available) | ratings pulled toward 3 | rmse_rise |

Design notes:
- Strict API validation means out-of-range and schema scenarios never reach the model; they are caught by the
  422 (API layer) and by the wrapper's range/schema checks (offline layer). Both are recorded as evidence.
- Swapped columns use two columns with the same valid range so the API accepts them and only the distribution moves.
- Concept drift changes labels only, which is how we show data drift and model-quality decay are different alerts.
- Delayed labels: replay the held-out rows, then backfill `true_rating` with
  `request_log.backfill_true_rating(request_id, rating)`. Until then only data/prediction drift can fire.

## 5. Evidence to capture for each scenario

Before/after Evidently HTML (`run_monitoring(..., report_path=...)`), the alert list (`MonitoringResult.to_dict()`),
the HTTP status counts for the replay, and a two-line note on what fired and what did not.

## 6. Status

| Item | Status |
|---|---|
| Monitoring plan, thresholds, report outline | done (this file, `docs/report_outline.md`) |
| Evidently pinned + single wrapper | done, `monitoring/evidently_wrapper.py` |
| Drift scenarios designed | done (section 4) |
| Drift injector | done, all scenarios tested against the real API schema |
| Natural-drift (PSI) noise floor | script done; run on real data and fill the table in section 2 |
| Replay through the live API, backfill, DAG, thresholds tuning | Week 3 |
