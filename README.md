# movie_rec_engine_mlops_final
Final Project in MLOps 

## Run order

### Prerequisites
- Docker Desktop (running)
- Git

### First-time setup
```bash
git clone (https://github.com/tarugaru/movie_rec_engine_mlops_final.git)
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

### Smoke test
In Airflow, unpause and trigger `hello_world`. Both tasks should go green,
and an experiment named `smoke-test` should appear in MLflow.

### Stop and restart
```bash
docker compose stop     # stop, keep data
docker compose up -d    # start again
```
Do not use `docker compose down -v` unless you want to wipe the databases.

### Troubleshooting
- Port 5000 busy on a Mac: AirPlay Receiver may be using it. Turn it off
  in System Settings, or change the MLflow port mapping in `docker-compose.yml`.
- Changed the Postgres password after the first run: run `docker compose down -v`
  and start again, since Postgres only reads its password on first creation.
