FROM apache/airflow:2.10.5-python3.11
COPY requirements.txt requirements-unconstrained.txt /tmp/
RUN pip install --no-cache-dir -r /tmp/requirements.txt \
    --constraint "https://raw.githubusercontent.com/apache/airflow/constraints-2.10.5/constraints-3.11.txt"
# Evidently needs cryptography>=43.0.1, which Airflow's constraints pin to 42.0.8
RUN pip install --no-cache-dir -r /tmp/requirements-unconstrained.txt