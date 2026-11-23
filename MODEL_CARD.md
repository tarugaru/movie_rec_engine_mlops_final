# Model card: MovieLens-1M rating predictor

## Summary
A biased matrix-factorisation model (PyTorch) that predicts the rating a user would give a movie (1 to 5). It
is trained on MovieLens 1M with a per-user chronological split. On the held-out test set it reaches
**RMSE 0.869**, against 0.925 for the best baseline. It is **not** a good top-N recommender: popularity beats it on
NDCG@10 (see *Limitations*).

| | |
|---|---|
| Shipped model | `MF (PyTorch)`, `artifacts/final/mf.pt` |
| Alternative evaluated | LightGBM on train-only features, `artifacts/final/lgbm.txt` |
| Chosen by | lowest validation RMSE (0.8598 vs 0.8886), decided before the test set was read |
| Trained on | train + validation (897,450 ratings) with frozen hyperparameters |
| Frozen config | `configs/best.json`, sha256 `4027d2d66db8…` |

## Intended use
- **In scope:** `/predict`, which gives a rating estimate for a (user, movie) pair where both were seen in training.
  The model also falls back to the global mean and learned biases for an unseen user or movie.
- **Out of scope:** ranking or recommending items. The model is trained for rating accuracy, and its ranking quality
  is below a popularity baseline. Do not describe it as a recommender without a ranking objective (BPR or lambdarank).
- Ratings come from MovieLens users in 2000 to 2003. The model is a course-project system, not a production
  recommender.

## Data
- **Source:** MovieLens 1M (1,000,209 ratings, 6,040 users, 3,706 rated movies, 4.3% dense).
  The raw file's sha256 is recorded in `data/split_manifest.json`.
- **Split:** per-user chronological 80/10/10. Each user's ratings are sorted by `(timestamp, movie_id)`, the oldest
  80% go to train, the next 10% to validation, and the newest 10% to test. Every user appears in every split, with at
  least 2 validation and 2 test rows. This split was chosen because ratings arrive in short sessions (about 66% of
  users rated everything within a day), so a global time cut would leave roughly half the test rows as cold users.
- **Integrity:** the hashes of the train, val, and test files are in `data/split_manifest.json`. Training and
  evaluation scripts check them and abort on a mismatch. `tests/` verifies no leakage and no overlap.
- **Test isolation:** `test.csv` was not read by any tuning or training code. It was read once, by
  `src/evaluate_test.py`, after its hash was verified. The result is `artifacts/test_metrics.json`.

## Models
**MF (shipped).** `r̂ = μ + b_u + b_i + p_u·q_i`, squared error with L2 on the factors and biases. Hyperparameters
came from a 26-trial Optuna search on validation RMSE:
`dim 48, lr 0.00274, λ 0.0656, λ_bias 0.00132, batch 2048`, 11 epochs for the final fit. The final fit used 11 epochs
because the best epoch on train-only was 10, scaled by the data growth of 1.125.

**LightGBM (alternative).** Regression on 33 features computed from train rows only: smoothed user, item, and
user-genre rating statistics (out-of-fold on training rows, so a row never sees its own rating), rating counts,
user demographics, movie genres, and movie age. 2,224 rounds at learning rate 0.05.

**Baselines** (fit on train + val for the test comparison): global mean, user mean, item mean, and a damped
user+item bias model. Ranking baselines: most popular, and most popular among positive ratings.

## Results (test set, 102,759 ratings, 6,040 users)

| Rating model | RMSE | MAE |
|---|---|---|
| global mean | 1.1609 | 0.9581 |
| user mean | 1.0839 | 0.8588 |
| item mean | 0.9924 | 0.7895 |
| user+item bias (best baseline) | 0.9251 | 0.7291 |
| LightGBM | 0.8974 | 0.7033 |
| **MF (shipped)** | **0.8689** | **0.6808** |

MF improves on the best baseline by 0.056 RMSE (95% CI [0.053, 0.060], resampling users).

| Ranking (relevant = rating ≥ 4) | NDCG@10 | Recall@10 | Hit rate@10 |
|---|---|---|---|
| most popular (positives) | **0.0584** | 0.0493 | 0.2719 |
| most popular | 0.0569 | 0.0479 | 0.2756 |
| LightGBM (re-rank top-300 popular) | 0.0455 | 0.0398 | 0.2299 |
| MF | 0.0247 | 0.0235 | 0.1512 |

5,821 users with at least one relevant test item were scored. Candidates are movies the user has not rated in
train + val.

**Validation to test.** Every model scores worse on test than on validation: MF 0.8598 to 0.8689, and the best
baseline 0.9134 to 0.9251. The held-out mean rating also drops (train 3.62, val 3.47, test 3.42), and the positive
rate falls from 58.8% to 51.6%. Later ratings are harsher, and models are trained on earlier ones.

## Limitations
- **Ranking is weak.** Optimising rating error pushes obscure, highly rated movies up, so MF's NDCG@10 (0.025) is
  well below popularity (0.058). The re-ranking LightGBM figure covers only the 300 most popular candidates.
- **Temporal drift.** Test ratings are lower on average than training ratings. A deployed model will see the same
  kind of drift, which is what the monitoring work is for.
- **Narrow data.** The ratings are from 2000 to 2003 and come from users with 20 or more ratings. The catalogue stops
  around 2000, and there are no new users or items after that. Behaviour on genuinely cold users or items rests only on
  the fallback. In the test set 0.03% of rows have a movie unseen in train + val, and none have an unseen user.
- **No fairness analysis.** Demographic features (gender, age, occupation) are inputs to LightGBM only. MF does not use
  them, but error by group has not been measured.
- **Selection effects.** Hyperparameters were selected on validation, so validation numbers are slightly optimistic.
  The test numbers are not affected by that, and the test set was evaluated once.
- **Single seed.** The reported numbers come from one training run (seed 0). No variation across seeds was measured.

## Reproduce
```
python src/split_data.py                  # frozen split (refuses to overwrite)
python src/tune.py --trials 25 --damp-sweep --freeze   # searches on val, writes configs/best.json
python src/final_train.py                 # retrain on train+val -> artifacts/final/
python src/evaluate_test.py               # single-shot test evaluation (refuses a second run)
python -m pytest
```
LightGBM runs single-threaded because importing torch and a multi-threaded LightGBM in one process crashes on macOS.

## Monitoring
Live RMSE, prediction PSI, input PSI, and unseen-ID rate are tracked by the `monitoring/` package, using the same
metric definitions as `src/metrics.py`. The clean-batch noise floor is in `docs/noise_floor_summary.json`.
