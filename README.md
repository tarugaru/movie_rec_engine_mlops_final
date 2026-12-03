# movie_rec_engine_mlops_final
Final Project in MLOps 

## Run order

### Prerequisites
- Docker Desktop (running)
- Git
- Docker Desktop memory set to at least 8 GB (Settings → Resources). train and tune are killed with less.

### First-time setup
```bash
git clone https://github.com/tarugaru/movie_rec_engine_mlops_final.git
cd movie_rec_engine_mlops_final
cp .env.example .env
```
Open `.env` and set `POSTGRES_PASSWORD` and `AIRFLOW_ADMIN_PASSWORD`.
Use letters and numbers only (no `!`, `$`, `#`, `@`, `/`, `:`),
because the password is placed inside database connection URLs.

```bash
mkdir -p data logs plugins
docker compose up -d --build
```
The first build takes a few minutes.

### URLs
- Airflow: http://localhost:8080 (login from `.env`)
- MLflow: http://localhost:5000
- API: http://localhost:8000 (interactive docs at /docs)

### Smoke test
In Airflow, unpause and trigger `hello_world`. Both tasks should go green,
and an experiment named `smoke-test` should appear in MLflow.

### Files that are not in Git
`data/`, `artifacts/final/*.pt` and `*.txt`, and `.env` are gitignored, so a fresh clone needs them:
- **`data/`:** run the split once (it refuses to overwrite an existing split):
  `docker compose exec airflow-scheduler /home/airflow/training-venv/bin/python src/split_data.py`
  Then check the hashes against `data/split_manifest.json`.
- **`artifacts/final/mf.pt`:** the frozen model that the single test evaluation used. Get it from the modeling owner
  and check it with `shasum -a 256` (expected `9ffd378f274f3ae65ce682ec72d6786e6c668a71689ace9ce96b083c3c3ea687`).

### Training pipeline
In Airflow, unpause `training_pipeline` and trigger it with config `{"tune_trials": 2}` for a quick run
(the default is 25 trials per model and takes over an hour). Stages: ingest, split, features, train, tune,
register, evaluate. Only one run is allowed at a time.
- `tune` writes to `artifacts/runs/<timestamp>/`, never to `configs/best.json`.
- `register` registers `artifacts/final/mf.pt` as `movie-rating` v1.0.0 (alias `production`) and skips if it
  already exists.
- `evaluate` verifies the test file hash and logs the existing test metrics. It never re-runs the test evaluation.

Registry: http://localhost:5000/#/models. After registering, `docker compose restart api` and
`curl localhost:8000/health` should show `model_version: v1.0.0`.

### API smoke test
```bash
curl localhost:8000/health        # model_loaded should be true; model_version is v1.0.0 once registered, "local" if not
curl -X POST localhost:8000/predict -H 'content-type: application/json' -d '{"user_id": 1, "movie_id": 1193}'
curl 'localhost:8000/recommend/1?n=5'
python -m serving.replay --n 2000     # clean batch through the API: latency, errors, fallback rate
```
The API reads `data/` (created by the split step) and writes `data/request_log.sqlite`. If it started before the model
was registered, run `docker compose restart api`. Details: `docs/api_contract.md`.

### Stop and restart
```bash
docker compose stop     # stop, keep data
docker compose up -d    # start again
```
Do not use `docker compose down -v` unless you want to wipe the databases.

### Monitoring
Needs the API serving a model (`curl localhost:8000/health` shows `model_loaded: true`).

- **Dashboard:** http://localhost:8001 (the `evidently-ui` service, reading `monitoring/workspace`).
- **Scheduled check:** in Airflow, unpause `monitoring_pipeline` and trigger it. Tasks: `wait_for_api`,
  `build_reference` (first run only; saves the reference to `data/monitoring/`), `backfill_labels`, `check`.
  `check` turns red when an alert fires; its log lists the signals. Window: trigger with `{"window_hours": 1}` to change.
- **Drift scenarios with evidence:** on the host, `python -m monitoring.run_scenarios --reset` writes
  `docs/evidence/summary.md`.
- **Without the API:** `python -m monitoring.offline_demo --reset`.
Design, thresholds and results: `docs/monitoring_plan.md`.

### Troubleshooting
- Port 5000 busy on a Mac: AirPlay Receiver may be using it. Turn it off
  in System Settings, or change the MLflow port mapping in `docker-compose.yml`.
- Changed the Postgres password after the first run: run `docker compose down -v`
  and start again, since Postgres only reads its password on first creation.
- `pip check` in the Airflow image lists mismatches for the Google, Microsoft and Snowflake provider packages.
  This is expected: Evidently needs a newer `cryptography` than Airflow's constraints allow, so it is installed
  outside the constraints (see `docker/airflow/Dockerfile`). Those providers are not used.
- A task ends with return code -9: Docker ran out of memory. Raise the limit to 8 GB or more and stop the `api`
  container while training.
