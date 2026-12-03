# Drift scenario results (live API)

Model served: `v1.0.0` (model_loaded=True). Reference: 3000 clean rows scored through the API. Thresholds: PSI alert 0.2, RMSE +15%, unseen ids 10%, HTTP 422 1%.

| Batch | Sent | HTTP 200 / 422 | Monitored | Must fire | Fired | Result |
|---|---|---|---|---|---|---|
| clean | 2000 | 2000 / 0 | served | nothing | nothing | PASS |
| demographic_drift | 2000 | 2000 / 0 | served | data_drift | data_drift | PASS |
| genre_skew | 2000 | 2000 / 0 | served | data_drift | data_drift | PASS |
| clean | 2000 | 2000 / 0 | served | nothing | nothing | PASS |
| concept_drift_flip_genre | 2000 | 2000 / 0 | served | rmse_rise | rmse_rise | PASS |
| concept_drift_noise | 2000 | 2000 / 0 | served | rmse_rise | rmse_rise | PASS |
| clean | 2000 | 2000 / 0 | served | nothing | nothing | PASS |
| unseen_ids | 2000 | 2000 / 0 | served | unseen_id_rate | prediction_drift, rmse_rise, unseen_id_rate (also: prediction_drift, rmse_rise) | PASS |
| out_of_range | 2000 | 1400 / 600 | served | http_422 | http_422 | PASS |
| swapped_columns | 2000 | 2000 / 0 | served | data_drift | data_drift | PASS |
| schema_rename_column | 2000 | 0 / 2000 | sent | http_422, schema_mismatch | http_422, schema_mismatch | PASS |
| schema_drop_column | 2000 | 0 / 2000 | sent | http_422, schema_mismatch | http_422, schema_mismatch | PASS |
| schema_dtype_change | 2000 | 0 / 2000 | sent | http_422, schema_mismatch | http_422, schema_mismatch | PASS |
| schema_extra_column | 2000 | 0 / 2000 | sent | http_422, schema_mismatch | http_422, schema_mismatch | PASS |
| clean | 2000 | 2000 / 0 | served | nothing | nothing | PASS |

**15 of 15 batches behaved as expected.**
