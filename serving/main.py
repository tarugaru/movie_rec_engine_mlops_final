"""Entry point for the container: `uvicorn serving.main:create_default_app --factory --host 0.0.0.0`.

`serving.app.create_app()` with no arguments serves the stub (that is what the unit tests use). This factory loads
the real model per the MODEL_* environment variables (see serving/mf_predictor.py).
"""
import logging

from .app import create_app
from .mf_predictor import load_predictor

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def create_default_app():
    return create_app(load_predictor())
