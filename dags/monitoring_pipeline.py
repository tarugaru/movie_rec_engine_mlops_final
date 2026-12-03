from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.bash import BashOperator

# Monitoring runs in Airflow's MAIN Python (it has Evidently 0.7.23), not in the training venv, which has no Evidently.
# `cd /opt/airflow` puts the repo root on the import path so `monitoring` and `serving` import (both are mounted).
ROOT = "/opt/airflow"
API = "http://api:8000"                 # the api service on the compose network
RUN = "set -e; cd " + ROOT + "; python -m monitoring.scheduled_check "

with DAG(
    dag_id="monitoring_pipeline",
    start_date=datetime(2026, 1, 1),
    schedule="@daily",
    catchup=False,
    max_active_runs=1,
    default_args={"retries": 0},        # an alert is a result, not a failure to retry
    params={"window_hours": 24},        # how much logged traffic each check looks at; override when triggering
    tags=["monitoring"],
) as dag:

    # 1. WAIT_FOR_API: the served model must be loaded. A reference or window from the stub would be meaningless.
    wait_for_api = BashOperator(
        task_id="wait_for_api",
        bash_command=(
            "python -c \"import json, sys, urllib.request; "
            "h = json.load(urllib.request.urlopen('" + API + "/health', timeout=10)); print(h); "
            "sys.exit(0 if h.get('model_loaded') else 1)\""
        ),
        retries=2,
        retry_delay=timedelta(minutes=1),
    )

    # 2. BUILD_REFERENCE: score a clean sample of the test file through the API and save what the API logged as the
    #    Evidently reference plus its baseline RMSE (data/monitoring/). Idempotent: does nothing if it already exists.
    #    After a NEW model is registered, delete data/monitoring/ (or run the module with --rebuild) to rebuild it.
    build_reference = BashOperator(
        task_id="build_reference",
        bash_command=RUN + "build-reference --url " + API,
        execution_timeout=timedelta(minutes=30),
    )

    # 3. BACKFILL_LABELS: simulated delayed labels. Logged requests with no true_rating get the real rating from the
    #    held-out test file (hash-checked) when that (user, movie) pair is in it. Never overwrites an existing label.
    backfill_labels = BashOperator(
        task_id="backfill_labels",
        bash_command=RUN + "backfill",
    )

    # 4. CHECK: monitor the last `window_hours` of logged requests against the reference and log the run to the
    #    Evidently dashboard. The command exits 1 when any alert fires, so THE TASK TURNS RED ON AN ALERT; the log
    #    shows which signals fired. Too few requests in the window is not an alert (the task stays green).
    check = BashOperator(
        task_id="check",
        bash_command=RUN + "check --window-hours {{ params.window_hours }}",
    )

    wait_for_api >> build_reference >> backfill_labels >> check
