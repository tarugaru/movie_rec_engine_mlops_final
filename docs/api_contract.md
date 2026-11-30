# API contract (owner: Member 3)

Source of truth for the code is `serving/schemas.py` (ranges, request/response models) and `serving/request_log.py`
(log schema). This document explains them. Items marked **TO CONFIRM** need a thumbs-up from the named member before
the Nov 13 lock.

Run locally: `uvicorn serving.app:create_app --factory --reload`. Interactive docs are at `/docs`.

The API serves `artifacts/lgbm.txt` (written by `python src/train.py`) with the train-only statistics from
`data/processed/train.csv` (hash-checked against the manifest; the test file is never read). If the model file is
missing it starts with the stub and `/health` reports `model_loaded: false`. Week 3 replaces the local file with
`models:/movie-rating@production`.

There are two predictors behind the same API (`serving/app_types.py` defines the interface):

| | Module | Model | How it is loaded |
|---|---|---|---|
| LightGBM (Week 2) | `serving/predictor.py` | `artifacts/lgbm.txt` | `create_app()` with no argument, local file only |
| Matrix factorization (Week 3) | `serving/mf_predictor.py` | `mf.pt`, the model selected in `configs/best.json` | the container (`serving/main.py`), from the registry, see "Model loading" |

Only LightGBM uses `overrides` to compute a prediction. Matrix factorization uses the IDs alone, so with it `overrides`
change what is logged and monitored, not the predicted rating (see the request log section).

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

LightGBM always uses `popular_rerank`. The MF predictor reads `RECOMMEND_STRATEGY`:

| Value | Meaning |
|---|---|
| `popular_rerank` (default) | the 300 most popular movies the user has not rated, re-ranked by the MF predicted rating |
| `mf_rank` | every movie the user has not rated, ranked by MF score |
| `popular` | most popular unrated movies, in popularity order (MF score shown) |

Test NDCG@10 for reference: MF 0.0247, LightGBM re-rank 0.0455, most popular 0.0569. Nobody has yet measured MF
re-ranking the top 300, so the MF default is a judgment call. **TO CONFIRM (Member 1).**

### Fallback

Unknown user or movie IDs are valid input, not errors. "Unknown" means not in the ratings the model was fit on. `/predict`
returns the global mean of those ratings (about 3.617) with `fallback: true` and does not call the model. Overrides
sent with an unknown ID are logged but do not change the answer.

`/recommend` for an unknown user returns the most popular movies (`strategy: "popular"`, `fallback: true`, reason
`unknown_user`). Each item's `predicted_rating` there is the movie's mean train rating, not the global mean, so the
list is not a column of identical numbers.

The fallback value is the global mean of the ratings the serving model was fit on: about 3.617 for LightGBM (train)
and about 3.60 for MF (train + val). For MF a movie that exists in movies.dat but was never rated in train or val is
`unknown_movie`.

| `fallback_reason` | Meaning |
|---|---|
| `unknown_user` | user_id not in training |
| `unknown_movie` | movie_id not in training |
| `unknown_user_and_movie` | both unseen |
| `model_unavailable` | no model could be loaded, so the stub is serving (`/health` shows `model_loaded: false`) |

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

`inputs_json` for `/predict` uses the monitoring column names (`monitoring/schema.py`): `user_id`, `movie_id`,
`gender`, `age`, `occupation`, `movie_year`, `user_mean_rating`, `user_rating_count`, `item_mean_rating`,
`item_rating_count`, and the 18 genre flags `g_<Genre>` (0/1). Looked-up values come first and `overrides` replace
them, so an injected value is what gets logged. For an unseen user or movie: mean = train mean, count = 0, and the
demographic or year/genre fields are absent. For `/recommend` it is `{"user_id", "n"}` (plus `n_candidates` for LightGBM).

Unseen-ID rate for monitoring: `AVG(COALESCE(fallback_reason LIKE 'unknown_%', 0))`. The `COALESCE` matters:
`fallback_reason` is NULL on non-fallback rows, `NULL LIKE ...` is NULL, and `AVG` skips NULLs, so the bare form
returns 1.0 whenever any row is a fallback.

Rejected requests (422) are not logged. Count them from the API's HTTP logs if the schema-change scenario needs it.
**TO CONFIRM (Member 4):** do you need 422s in the table?

## Model loading

The container (`serving/main.py`) loads `MODEL_URI` (default `models:/movie-rating@production`) from the MLflow
registry at `MLFLOW_TRACKING_URI` once at startup, using the MF predictor. What the registering side (Member 2)
must provide:

- registered model `movie-rating` with alias `production`;
- the model version's artifacts contain `mf.pt` exactly as written by `src/final_train.py`, at any depth (a plain
  artifact folder and a pyfunc `artifacts={"checkpoint": "mf.pt"}` have both been tested);
- a tag `semver` on that version (e.g. `v1.0.0`). It is returned as `model_version`. Without it the API reports
  `v<registry version number>`.

`MODEL_SOURCE`: `auto` (default) tries the registry, then a local `artifacts/final/mf.pt` (`model_version: "local"`),
then the stub. `registry` and `local` use only that source. The startup log says which one was used, and `/health`
shows `model_loaded` and `model_version`. A registry change needs `docker compose restart api`.

The LightGBM predictor is not registry-aware yet: it only loads `artifacts/lgbm.txt`.
