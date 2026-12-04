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
| API guard | HTTP 422 count for rejected requests | scenario replay | replay script  |

Evidently is pinned to **0.7.23** and imported in exactly one file, `monitoring/evidently_wrapper.py`
(`run_monitoring()`); the wrapper raises if a different version is installed.

## 2. Thresholds (`monitoring/thresholds.py`)

| Signal | Watch | Alert |
|---|---|---|
| Feature PSI / prediction PSI | >= 0.1 | >= 0.2  |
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
| month_to_month (May 2000 to Jan 2001, 8 pairs) | 0.3155 | 0.0987 | occupation (2000-09 → 2000-10) |
| split_pairs (train/val/test) | 0.1153 | 0.0524 | item_rating_count (train → test) |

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
  checks below about 300 distinct users.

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
| Monitoring plan, thresholds, report outline | done |
| Evidently pinned, single wrapper | done (`monitoring/evidently_wrapper.py`, 0.7.23) |
| Drift injector, all scenarios | done |
| Natural-drift (PSI) noise floor | done (section 2) |
| Dashboard | done (section 7) |
| Replay through the live API, label backfill, scenario verification | done, 15 of 15 on two seeds (section 8) |
| Scheduled monitoring DAG | done (section 9) |
| Report, slides, rehearsals | in progress |
## 7. Dashboard

Every `run_monitoring(..., workspace=...)` call logs three Evidently snapshots to a local workspace
(`monitoring/workspace`): a data-drift report (PSI per feature and for the prediction), a "signals" report that turns
our own checks into plottable series (alerts fired, which signal, unseen-ID rate), and an RMSE report when labels
exist. The `evidently-ui` compose service serves it at http://localhost:8001 as an 11-panel timeline: alerts fired,
which alerts fired per batch, share of drifted features, prediction PSI, PSI for user / rating-statistic / movie and
genre features, RMSE, and unseen-ID rate. Timestamps for scenario runs are simulated (batches 6 hours apart);
scheduled-check points use real UTC time. `python -m monitoring.offline_demo` fills the dashboard without the API.

## 8. Live-API scenario verification

`python -m monitoring.run_scenarios` sends each batch through the deployed API (`serving.replay`), backfills the true
ratings into the request log, reads the batch back from the log, runs the monitor, and judges it. The Evidently
reference is a clean sample of the test file scored through the same API, so reference and batches share the logged
feature definitions. Results are in `docs/evidence/summary.md` (seed 1) and `summary_seed0.md` (seed 0).

**Result: 15 of 15 batches behaved as expected on both seeds**, including all four clean batches raising no alert.

| Scenario | Must fire | Notes |
|---|---|---|
| clean (x4) | nothing | the baseline check |
| demographic drift, genre skew, swapped columns | data_drift | seen on the logged inputs |
| concept drift (genre flip, label noise) | rmse_rise, and NOT data_drift | labels change, inputs do not |
| unseen ids | unseen_id_rate | the API answers with the global mean (fallback) |
| out-of-range values | http_422 | the API rejects them; the accepted rows are clean |
| schema change (rename, drop, dtype, extra column) | http_422 + schema_mismatch | every request fails, so the monitor inspects the batch as sent |

What the results show:
- **Two layers catch corrupted data.** The API's strict validation (HTTP 422) stops out-of-range values and schema
  changes before the model; the monitor flags what the API accepted. Rejected requests are not logged, so the replay
  counts them and passes the rate to the monitor (alert at more than 1%).
- **The served model is MF, which uses only user and movie ids.** Demographic, genre, and swapped-column drift is
  detected on the logged inputs but is not required to move predictions. Unseen ids do move them (fallback to the
  global mean), so they also affect prediction drift and RMSE in the recorded run.
- **Input drift and label drift stay distinguishable:** the concept-drift batches raise RMSE and must not raise data
  drift.

## 9. Scheduled monitoring

The `monitoring_pipeline` DAG runs daily: `wait_for_api`, `build_reference`, `backfill_labels`, `check`. It runs in
Airflow's main Python (Evidently 0.7.23). `build_reference` scores a clean sample through the API once and saves the
logged rows and baseline RMSE to `data/monitoring/`; `backfill_labels` fills missing `true_rating` from the held-out
test file (hash-checked); `check` monitors the last 24 hours of logged requests, logs the run to the dashboard, and
exits 1 on any alert, so the task turns red. A window with fewer than 200 requests is skipped, not alerted. Windows
with fewer than 300 distinct users skip user-level drift, because the noise-floor run showed those features swing
with who happened to be active. Daily, not hourly, because the window is 24 hours: an hourly schedule would re-alert
on the same bad batch 24 times.

Demonstration: after the first run, `python -m monitoring.inject_drift unseen_ids --n 1500` and trigger the DAG again;
`check` goes red and its log shows `"status": "alert"` and the fired signals.

**Dilution.** A window judges all mixed traffic since the reference. Running the whole scenario suite and then one
check masked the corruptions (unseen ids 4.7% against a 10% limit, RMSE -2%), which is why the demonstration injects
a single batch. In production, windows would be segmented by time or traffic source.

## 10. Limits

- Scenario strengths (60 / 70 / 30%) are my choices; the 0.2 PSI alert comes from the noise floor, not from tuning
  on these scenarios. No sensitivity sweep, so no claim about how small a shift is still caught.
- The reference describes the model that produced it; rebuild it after registering a new model.
- Airflow and the API share one SQLite request log through a Docker bind mount.
- Tested on one machine (macOS, Docker Desktop).