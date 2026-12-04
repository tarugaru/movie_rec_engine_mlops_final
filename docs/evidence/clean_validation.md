# Baseline validation: clean test data through the deployed API

Model served: `v1.0.0`. Reference: 3,000 clean rows scored through the API (baseline RMSE 0.8816). Clean data validated: 51,380 requests in 11 disjoint batches from the other half of the held-out test file.

| Batch | Requests | HTTP 200 / 422 | Largest feature PSI | Prediction PSI | RMSE (vs baseline) | Unseen ids | Alerts |
|---|---|---|---|---|---|---|---|
| clean batch 1 | 5,000 | 5,000 / 0 | 0.0093 (user_mean_rating) | 0.0056 | 0.8879 (+0.7%) | 0.0% | none |
| clean batch 2 | 5,000 | 5,000 / 0 | 0.0111 (user_rating_count) | 0.0063 | 0.8497 (-3.6%) | 0.1% | none |
| clean batch 3 | 5,000 | 5,000 / 0 | 0.0111 (movie_year) | 0.0039 | 0.8725 (-1.0%) | 0.0% | none |
| clean batch 4 | 5,000 | 5,000 / 0 | 0.0095 (user_mean_rating) | 0.0049 | 0.8718 (-1.1%) | 0.1% | none |
| clean batch 5 | 5,000 | 5,000 / 0 | 0.0085 (item_mean_rating) | 0.0056 | 0.8778 (-0.4%) | 0.0% | none |
| clean batch 6 | 5,000 | 5,000 / 0 | 0.0104 (item_mean_rating) | 0.0053 | 0.8718 (-1.1%) | 0.1% | none |
| clean batch 7 | 5,000 | 5,000 / 0 | 0.0114 (movie_year) | 0.0063 | 0.8660 (-1.8%) | 0.0% | none |
| clean batch 8 | 5,000 | 5,000 / 0 | 0.0126 (user_rating_count) | 0.0041 | 0.8625 (-2.2%) | 0.0% | none |
| clean batch 9 | 5,000 | 5,000 / 0 | 0.0091 (user_mean_rating) | 0.0068 | 0.8650 (-1.9%) | 0.0% | none |
| clean batch 10 | 5,000 | 5,000 / 0 | 0.0085 (occupation) | 0.0046 | 0.8602 (-2.4%) | 0.0% | none |
| clean batch 11 | 1,380 | 1,380 / 0 | 0.0144 (item_mean_rating) | 0.0102 | 0.8995 (+2.0%) | 0.0% | none |

**11 of 11 clean batches raised no alert.** Alert thresholds: PSI at least 0.2, RMSE more than 15% above baseline, unseen ids above 10%, HTTP 422 above 1%.

Largest PSI over all batches: 0.0144 (alert level 0.2). RMSE over all validated requests: 0.8694 (baseline 0.8816).

Offline test RMSE from the single test evaluation (`artifacts/test_metrics.json`):
- global mean: RMSE 1.1609
- user mean: RMSE 1.0839
- item mean: RMSE 0.9924
- user+item bias (damped): RMSE 0.9251
- MF (PyTorch): RMSE 0.8689
- LightGBM: RMSE 0.8974
