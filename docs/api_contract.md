# API contract (owner: Member 3)

Source of truth for the code is `serving/schemas.py` (ranges, request/response models) and `serving/request_log.py`
(log schema). This document explains them. Items marked **TO CONFIRM** need a thumbs-up from the named member before
the Nov 13 lock.

Run locally: `uvicorn serving.app:create_app --factory --reload`. Interactive docs are at `/docs`.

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

`strategy` says how the list was built. The server picks it with `RECOMMEND_STRATEGY`:

| Value | Meaning |
|---|---|
| `popular_rerank` (default) | the 300 most popular movies the user has not rated, re-ranked by the MF predicted rating |
| `mf_rank` | every movie the user has not rated, ranked by MF score |
| `popular` | most popular unrated movies, in popularity order (MF score shown). Also what a user the model has never seen gets, with `fallback: true` |

Movies the user already rated (train + val) are never recommended. **TO CONFIRM (Member 1):** the default is a
judgment call. Neither model beats most-popular on NDCG@10 (test: MF 0.0247, LightGBM re-rank 0.0455, popular
0.0569), and nobody has yet measured MF re-ranking the top 300. Switching is one environment variable, no contract change.

### Fallback

Unknown user or movie IDs are valid input, not errors. They get the model's global mean (about 3.60) with `fallback: true`.

| `fallback_reason` | Meaning |
|---|---|
| `unknown_user` | user_id not in training |
| `unknown_movie` | movie_id not in training |
| `unknown_user_and_movie` | both unseen |
| `model_unavailable` | no model could be loaded, so the stub is serving (`/health` shows `model_loaded: false`) |

"Unknown" means not in the shipped model's training data (train + val). A movie that exists in movies.dat but was never
rated in train or val is `unknown_movie`. The fallback value is the model's global mean (about 3.60, train + val).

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
| `inputs_json` | TEXT | flat JSON of the features the model saw (see below) |
| `prediction` | REAL | predicted rating (predict); NULL for recommend |
| `output_json` | TEXT | recommend: the returned list; NULL for predict |
| `model_version` | TEXT | |
| `fallback` | INTEGER | 0 or 1 |
| `fallback_reason` | TEXT | see the fallback table; NULL when `fallback` is 0 |
| `true_rating` | REAL | **NULL until backfilled** with `request_log.backfill_true_rating(request_id, rating)` |

`inputs_json` for `/predict` uses the monitoring column names (`monitoring/schema.py`): `user_id`, `movie_id`,
`gender`, `age`, `occupation`, `movie_year`, `user_mean_rating`, `user_rating_count`, `item_mean_rating`,
`item_rating_count`, and the 18 genre flags `g_<Genre>` (0/1). Looked-up values come first and `overrides` replace
them, so an injected value is what gets logged. Rating means are shrunk toward the train mean with the same `damp` as
training, and the stats come from train only, exactly as in `monitoring/data_io.build_feature_frame`. For an unseen
user or movie: mean = train mean, count = 0, and the demographic or year/genre fields are absent. For `/recommend` it is
`{"user_id", "n"}`.

The shipped model is matrix factorization, which only uses the IDs. `overrides` therefore change what is logged and
monitored, not the predicted rating. Demographic or range drift shows up as input drift but not as prediction drift.

Unseen-ID rate for monitoring: `AVG(fallback_reason LIKE 'unknown_%')`.

Rejected requests (422) are not logged. Count them from the API's HTTP logs if the schema-change scenario needs it.
**TO CONFIRM (Member 4):** do you need 422s in the table?

## Model loading

`MODEL_URI` (default `models:/movie-rating@production`) is read from the MLflow registry at `MLFLOW_TRACKING_URI`
once at startup. What the registering side (Member 2) must provide:

- registered model `movie-rating` with alias `production`;
- the model version's artifacts contain `mf.pt` exactly as written by `src/final_train.py`, at any depth (a plain
  artifact folder and a pyfunc `artifacts={"checkpoint": "mf.pt"}` have both been tested);
- a tag `semver` on that version (e.g. `v1.0.0`). It is returned as `model_version`. Without it the API reports
  `v<registry version number>`.

`MODEL_SOURCE`: `auto` (default) tries the registry, then a local `artifacts/final/mf.pt` (`model_version: "local"`),
then the stub. `registry` and `local` use only that source. The startup log says which one was used, and `/health`
shows `model_loaded` and `model_version`. A registry change needs `docker compose restart api`.
