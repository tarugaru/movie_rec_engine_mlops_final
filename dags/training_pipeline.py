from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.bash import BashOperator

PY = "/home/airflow/training-venv/bin/python"
ROOT = "/opt/airflow"
RUN_DIR = ROOT + "/artifacts/runs/{{ ts_nodash }}"

with DAG(
    dag_id="training_pipeline",
    start_date=datetime(2026, 1, 1),
    schedule=None,
    catchup=False,
    max_active_runs=1,
    tags=["training"],
) as dag:

    # 1. INGEST: raw files are present and the raw ratings hash is the one recorded in the split manifest
    ingest = BashOperator(
        task_id="ingest",
        bash_command=(
            "set -e; cd " + ROOT + "; "
            "test -f ml-1m/ratings.dat; test -f ml-1m/users.dat; test -f ml-1m/movies.dat; "
            "H=$(sha256sum ml-1m/ratings.dat | cut -d' ' -f1); echo raw ratings sha256 $H; "
            "grep -q $H data/split_manifest.json && echo 'raw hash matches the manifest'"
        ),
    )

    # 2. SPLIT: never recreate a frozen split. Create it only if missing, then verify train/val hashes.
    #    (load_splits is hash-checked and never opens data/holdout/test.csv)
    split = BashOperator(
        task_id="split",
        bash_command=(
            "set -e; cd " + ROOT + "; "
            "if [ -f data/processed/train.csv ] && [ -f data/processed/val.csv ] && [ -f data/holdout/test.csv ]; "
            "then echo 'split exists, verifying'; else " + PY + " src/split_data.py; fi; "
            "cd src && " + PY + " -c \"import train as T; tr, va, man = T.load_splits(); "
            "print('train', len(tr), 'val', len(va), 'hashes OK')\""
        ),
    )

    # 3. FEATURES: build the train-only LightGBM feature matrices and record their shape
    features = BashOperator(
        task_id="features",
        bash_command=(
            "set -e; mkdir -p " + RUN_DIR + "; cd " + ROOT + "/src && " + PY + " -c \""
            "import json, train as T; "
            "tr, va, man = T.load_splits(); users, movies = T.load_side_info(); "
            "mats = T.lgbm_matrices(tr, va, users, movies); "
            "X = mats[0]; "
            "info = {'rows': int(len(X)), 'n_features': int(X.shape[1]), 'columns': list(map(str, X.columns))}; "
            "json.dump(info, open('" + RUN_DIR + "/features.json', 'w'), indent=2); "
            "print(info['rows'], 'rows,', info['n_features'], 'features')\""
        ),
    )

    # 4. TRAIN: baselines + MF + LightGBM with the frozen config; output goes to a per-run folder
    train = BashOperator(
        task_id="train",
        bash_command=(
            "set -e; mkdir -p " + RUN_DIR + "; cd " + ROOT + "; "
            + PY + " src/train.py --out " + RUN_DIR
        ),
    )

    # 5. TUNE: Optuna over MF and LightGBM, every trial logged to MLflow.
    #    Writes to a per-run folder, so the frozen configs/best.json is never overwritten.
    tune = BashOperator(
        task_id="tune",
        bash_command=(
            "set -e; mkdir -p " + RUN_DIR + "/tuning; cd " + ROOT + "; "
            "export GIT_PYTHON_REFRESH=quiet; "
            + PY + " src/tune.py --model both --trials {{ params.tune_trials }} --mlflow "
            "--out-config " + RUN_DIR + "/best_run.json --study-dir " + RUN_DIR + "/tuning"
        ),
        params={"tune_trials": 25},
        execution_timeout=timedelta(hours=3),
    )

    # 6. REGISTER: movie-rating v1.0.0 (alias production) from the frozen, test-evaluated mf.pt.
    #    Idempotent: skips if this exact file is already registered under this semver.
    register = BashOperator(
        task_id="register",
        bash_command=(
            "set -e; cd " + ROOT + "; export GIT_PYTHON_REFRESH=quiet; "
            + PY + " src/register_model.py --expected-sha256 "
            "9ffd378f274f3ae65ce682ec72d6786e6c668a71689ace9ce96b083c3c3ea687 --semver v1.0.0"
        ),
    )

    # 7. EVALUATE: the single test evaluation is already done (artifacts/test_metrics.json).
    #    Verify the test file hash against the evaluation record, then log the existing metrics to MLflow.
    #    Never runs evaluate_test.py and never parses test.csv rows.
    evaluate = BashOperator(
        task_id="evaluate",
        bash_command=(
            "set -e; cd " + ROOT + "; export GIT_PYTHON_REFRESH=quiet; " + PY + " - <<'EOF'\n"
            "import hashlib, json, os\n"
            "import mlflow\n"
            "man = json.load(open('data/split_manifest.json'))\n"
            "tm = json.load(open('artifacts/test_metrics.json'))\n"
            "h = hashlib.sha256()\n"
            "with open(man['files']['test']['path'], 'rb') as f:\n"
            "    for c in iter(lambda: f.read(1 << 20), b''):\n"
            "        h.update(c)\n"
            "assert h.hexdigest() == man['files']['test']['sha256'] == tm['test_sha256'], 'test file hash mismatch'\n"
            "print('test file hash matches the manifest and the evaluation record')\n"
            "mlflow.set_tracking_uri(os.environ.get('MLFLOW_TRACKING_URI', 'http://mlflow:5000'))\n"
            "mlflow.set_experiment('movie-rating-evaluation')\n"
            "with mlflow.start_run(run_name='test-evaluation-record'):\n"
            "    mlflow.set_tag('note', 'single test evaluation recorded 2026-11-23; not re-run')\n"
            "    mlflow.log_param('test_sha256', tm['test_sha256'])\n"
            "    mlflow.log_param('config_sha256', tm['config_sha256'])\n"
            "    for model, m in tm['rating'].items():\n"
            "        key = model.replace(' ', '_').replace('(', '').replace(')', '').replace('+', 'plus')\n"
            "        mlflow.log_metric('test_rmse_' + key, m['rmse'])\n"
            "        mlflow.log_metric('test_mae_' + key, m['mae'])\n"
            "    mlflow.log_artifact('artifacts/test_metrics.json')\n"
            "print('logged test metrics to MLflow')\n"
            "EOF"
        ),
    )

    ingest >> split >> features >> train >> tune >> register >> evaluate