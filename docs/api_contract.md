# API contract (owner: Member 3)

Source of truth for the code is `serving/schemas.py` (ranges, request/response models) and `serving/request_log.py`
(log schema). This document explains them. Items marked **TO CONFIRM** need a thumbs-up from the named member before
the Nov 13 lock.

Run locally: `uvicorn serving.app:create_app --factory --reload`. Interactive docs are at `/docs`.

The API serves `artifacts/lgbm.txt` (written by `python src/train.py`) with the train-only statistics from
`data/processed/train.csv` (hash-checked against the manifest; the test file is never read). If the model file is
missing it starts with the stub and `/health` reports `model_loaded: false`. Week 3 replaces the local file with
`models:/movie-rating@production`.

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Liveness and model status |
| POST | `/predict` | Predicted rating for one user and movie |
| GET | `/recommend/{user_id}?n=10` | Top-N movies for a user (`n` 1 to 50, default 10) |

### GET /health

```json
{"status": "ok", "model_loaded": true, "model_version": "v1.0.0"}
```

### POST /predict

Request. Only `user_id` and `movie_id` are required. `overrides` replaces the features the API would otherwise look up
server-side (demographics from users.dat, genres and year from movies.dat, rating stats from train). The drift
injector uses it to corrupt single features.

```json
{
  "user_id": 1,
  "movie_id": 1193,
  "overrides": {
    "age": 25, "gender": "F", "occupation": 10,
    "movie_year": 1975, "genres": ["Drama"],
    "user_mean_rating": 4.1, "user_rating_count": 53,
    "item_mean_rating": 4.3, "item_rating_count": 1725
  }
}
```

Response:

```json
{
  "request_id": "9f2c0b6e5d3a4c1f8a7e2b1d0c4f6a53",
  "user_id": 1,
  "movie_id": 1193,
  "predicted_rating": 4.21,
  "model_version": "v1.0.0",
  "fallback": false,
  "fallback_reason": null
}
```

`request_id` is the key for backfilling `true_rating` in the request log.

### GET /recommend/{user_id}

```json
{
  "request_id": "0b1c...",
  "user_id": 1,
  "n": 10,
  "model_version": "v1.0.0",
  "strategy": "popular_rerank",
  "fallback": false,
  "fallback_reason": null,
  "recommendations": [
    {"movie_id": 2858, "predicted_rating": 4.4, "title": "American Beauty (1999)"}
  ]
}
```

`strategy` says how the list was built. Today a known user gets `popular_rerank`: the 300 most popular movies they have
not rated, re-ranked by the model, best first. **TO CONFIRM (Member 1):** the train.py notes show neither model beats
most-popular on NDCG@10 (0.0319 MF and 0.0451 LightGBM re-rank, against 0.0585 popular). The field lets the
implementation switch between pure model ranking, re-ranking popular movies, or popularity alone without changing the
contract.

### Fallback

Unknown user or movie IDs are valid input, not errors. "Unknown" means not in the ratings the model was fit on. `/predict`
returns the global mean of those ratings (about 3.617) with `fallback: true` and does not call the model. Overrides
sent with an unknown ID are logged but do not change the answer.

`/recommend` for an unknown user returns the most popular movies (`strategy: "popular"`, `fallback: true`, reason
`unknown_user`). Each item's `predicted_rating` there is the movie's mean train rating, not the global mean, so the
list is not a column of identical numbers.

| `fallback_reason` | Meaning |
|---|---|
| `unknown_user` | user_id not in training |
| `unknown_movie` | movie_id not in training |
| `unknown_user_and_movie` | both unseen |
| `model_unavailable` | no model loaded (the stub always returns this) |

### Validation errors (HTTP 422)

Validation is strict, so a bad request fails with 422 and is not logged. This is how the "out-of-range values" and
"schema changes" drift scenarios are caught at the API.

- Missing or wrong-typed fields, such as `"user_id": "abc"` or `1.5`.
- Unknown fields anywhere in the body (a renamed column, an added column).
- `user_id` or `movie_id` below 1.
- Override values outside the feature schema below.
- `n` outside 1 to 50.

## Feature schema (overrides)

**TO CONFIRM (Member 1):** these are derived from the ML-1M definitions and the features in `src/train.py`.

| Field | Type | Allowed |
|---|---|---|
| `age` | int | ML-1M bucket code: 1, 18, 25, 35, 45, 50, 56 |
| `gender` | str | `"F"`, `"M"` |
| `occupation` | int | 0 to 20 |
| `movie_year` | int | 1900 to 2030 |
| `genres` | list[str] | unique values from the 18 ML-1M genres (see `GENRES` in `serving/schemas.py`); replaces the movie's genre flags |
| `user_mean_rating`, `item_mean_rating` | float | 1.0 to 5.0 |
| `user_rating_count`, `item_rating_count` | int | 0 to 100000 |

Note for the drift injector (**Member 4**): age is the bucket code, so "age = 200" or "age = -5" is rejected with a
422 rather than reaching the model. Shift the age mix by choosing different valid codes for demographic drift, and
use out-of-range values to test the 422 path.

## SQLite request log

Table `request_log`, default path `data/request_log.sqlite` (override with `MOVIE_REC_LOG_DB`). One row per
successful `/predict` or `/recommend` call.

| Column | Type | Notes |
|---|---|---|
| `id` | INTEGER PK | autoincrement |
| `request_id` | TEXT UNIQUE | returned to the client |
| `timestamp` | TEXT | UTC, ISO 8601 |
| `endpoint` | TEXT | `predict` or `recommend` |
| `user_id` | INTEGER | |
| `movie_id` | INTEGER | NULL for recommend |
| `inputs_json` | TEXT | features the model saw: looked-up values with overrides applied |
| `prediction` | REAL | predicted rating (predict); NULL for recommend |
| `output_json` | TEXT | recommend: the returned list; NULL for predict |
| `model_version` | TEXT | |
| `fallback` | INTEGER | 0 or 1 |
| `fallback_reason` | TEXT | see the fallback table; NULL when `fallback` is 0 |
| `true_rating` | REAL | **NULL until backfilled** with `request_log.backfill_true_rating(request_id, rating)` |

Unseen-ID rate for monitoring: `AVG(COALESCE(fallback_reason LIKE 'unknown_%', 0))`. The `COALESCE` matters:
`fallback_reason` is NULL on non-fallback rows, `NULL LIKE ...` is NULL, and `AVG` skips NULLs, so the bare form
returns 1.0 whenever any row is a fallback.

Rejected requests (422) are not logged. Count them from the API's HTTP logs if the schema-change scenario needs it.
**TO CONFIRM (Member 4):** do you need 422s in the table?

## Model URI

The API loads `models:/movie-rating@production` from MLflow. **TO CONFIRM (Member 2):** registered model name
`movie-rating`, alias `production`, semver tag `v1.0.0` returned as `model_version`.
