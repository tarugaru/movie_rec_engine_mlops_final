FROM apache/airflow:2.10.5-python3.11

# LightGBM needs the OpenMP runtime on Linux
USER root
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
USER airflow

COPY requirements.txt requirements-unconstrained.txt requirements-training.txt /tmp/
RUN pip install --no-cache-dir -r /tmp/requirements.txt \
    --constraint "https://raw.githubusercontent.com/apache/airflow/constraints-2.10.5/constraints-3.11.txt"
# Evidently needs cryptography>=43.0.1, which Airflow's constraints pin to 42.0.8
RUN pip install --no-cache-dir -r /tmp/requirements-unconstrained.txt

# Separate venv for the training scripts, so their pins never touch Airflow's packages
RUN python -m venv /home/airflow/training-venv \
    && /home/airflow/training-venv/bin/pip install --no-cache-dir --upgrade pip \
    && /home/airflow/training-venv/bin/pip install --no-cache-dir \
       --index-url https://download.pytorch.org/whl/cpu torch==2.11.0 \
    && /home/airflow/training-venv/bin/pip install --no-cache-dir -r /tmp/requirements-training.txt