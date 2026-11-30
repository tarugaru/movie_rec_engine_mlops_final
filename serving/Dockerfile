# Build from the repo root:  docker build -f serving/Dockerfile -t movie-rec-api .
FROM python:3.11-slim

WORKDIR /app

# CPU-only PyTorch (the default wheel pulls in gigabytes of CUDA libraries). Used only to read mf.pt at startup.
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.15.0

COPY serving/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

COPY serving ./serving
COPY configs ./configs
COPY ml-1m ./ml-1m
# data/ (train.csv, val.csv, split manifest, request log) and artifacts/ are mounted at run time, see docker-compose.yml

ENV PYTHONUNBUFFERED=1 \
    MODEL_URI=models:/movie-rating@production \
    MODEL_SOURCE=auto

EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=60s --retries=5 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/health', timeout=4).status == 200 else 1)"

CMD ["uvicorn", "serving.main:create_default_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
