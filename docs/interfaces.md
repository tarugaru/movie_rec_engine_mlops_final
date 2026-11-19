# Interfaces (draft, Week 1)

Status: draft for team review. Sections 4 and 5 are filled in by Tallulah.

## 1. Model URI
The API loads the production model with:
`models:/movie-rating@production`

The registry uses an alias named `production`. The semantic version
(v1.0.0) is stored as a tag on the model version.

## 2. API contract (owner: Noah, reviewed by Anisa)

### POST /predict
Request:
```json
{"user_id": 1, "movie_id": 1193}
```
Response:
```json
{"rating": 4.2, "model_version": "v1.0.0", "fallback": false}
```

### GET /recommend/{user_id}?n=10
Response:
```json
{
  "user_id": 1,
  "model_version": "v1.0.0",
  "fallback": false,
  "recommendations": [
    {"movie_id": 318, "predicted_rating": 4.7},
    {"movie_id": 858, "predicted_rating": 4.6}
  ]
}
```

### GET /health
Response:
```json
{"status": "ok", "model_version": "v1.0.0"}
```

### Errors
- Invalid input returns HTTP 422 (Pydantic validation).
- Unknown users or movies return the global mean with `"fallback": true`.

## 3. SQLite request log schema
Table: `requests`

| column | type | notes |
|---|---|---|
| id | INTEGER | primary key |
| timestamp | TEXT | ISO 8601, UTC |
| endpoint | TEXT | /predict or /recommend |
| user_id | INTEGER | |
| movie_id | INTEGER | null for /recommend |
| prediction | REAL | |
| model_version | TEXT | |
| fallback | INTEGER | 0 or 1 |
| true_rating | REAL | nullable, backfilled later |

## 4. Feature schema (owner: Tallulah)
TODO: column names, dtypes, and allowed ranges.

## 5. Split manifest (owner: Tallulah)
TODO: file names, row counts, and hashes, written once at split time.

## 6. Service addresses

| service | inside Docker | on a Mac |
|---|---|---|
| Airflow | airflow-webserver:8080 | http://localhost:8080 |
| MLflow | http://mlflow:5000 | http://localhost:5000 |
| Postgres | postgres:5432 | localhost:5432 |