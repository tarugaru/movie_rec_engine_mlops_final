# Interfaces (draft, Week 1)

Status: draft for team review. Sections 4 and 5 are filled in by Tallulah.

## 1. Model URI
The API loads the production model with:
`models:/movie-rating@production`

The registry uses an alias named `production`. The semantic version
(v1.0.0) is stored as a tag on the model version.

## 2. API contract (owner: Noah, reviewed by Anisa)
Moved: see [api_contract.md](api_contract.md). It is the source of truth for the endpoints, JSON shapes, fallback
rules and model loading. The earlier draft that was here (`rating` field, no `request_id`) is out of date.

## 3. SQLite request log schema
Moved: see the "SQLite request log" section of [api_contract.md](api_contract.md). The table is `request_log`
(not `requests`), at `data/request_log.sqlite`.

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
| API | http://api:8000 | http://localhost:8000 (docs at /docs) |