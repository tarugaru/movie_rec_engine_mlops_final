from datetime import datetime

from airflow import DAG
from airflow.operators.python import PythonOperator


def write_file():
    import os

    os.makedirs("/opt/airflow/data", exist_ok=True)
    with open("/opt/airflow/data/hello.txt", "w") as f:
        f.write("hello from airflow\n")
    print("Wrote /opt/airflow/data/hello.txt")


def log_to_mlflow():
    import mlflow

    mlflow.set_tracking_uri("http://mlflow:5000")
    mlflow.set_experiment("smoke-test")
    with mlflow.start_run():
        mlflow.log_param("hello", "world")
        mlflow.log_metric("rmse", 1.0)
    print("Logged a run to MLflow")


with DAG(
    dag_id="hello_world",
    start_date=datetime(2026, 1, 1),
    schedule=None,
    catchup=False,
) as dag:
    t1 = PythonOperator(task_id="write_file", python_callable=write_file)
    t2 = PythonOperator(task_id="log_to_mlflow", python_callable=log_to_mlflow)
    t1 >> t2