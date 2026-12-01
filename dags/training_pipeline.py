from datetime import datetime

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

    ingest >> split >> features >> train