"""FastAPI app: /health, /predict, /recommend/{user_id}.

Week 1 skeleton. The endpoints, schemas and request log are final; the model behind them is a stub. Week 2/3 replaces
`StubPredictor` with one that loads models:/movie-rating@production, implements the global-mean fallback for unknown
IDs, and resolves features (lookups + overrides). Anything with a `predict` and a `recommend` method of the same shape
can be passed to `create_app`.

Run locally:  uvicorn serving.app:create_app --factory --reload
"""
import uuid
from dataclasses import dataclass, field
from typing import Optional, Protocol

from fastapi import FastAPI, Path, Query

from . import request_log
from .schemas import (DEFAULT_TOP_N, MAX_ID, MAX_TOP_N, HealthResponse, PredictRequest, PredictResponse,
                      Recommendation, RecommendResponse)

GLOBAL_MEAN = 3.617  # mean train rating (data/processed/train.csv); the fallback prediction


@dataclass
class Prediction:
    rating: float
    model_version: str
    features: dict = field(default_factory=dict)  # what the model saw; goes to request_log.inputs_json
    fallback: bool = False
    fallback_reason: Optional[str] = None


@dataclass
class Recommendations:
    items: list  # list[Recommendation]
    model_version: str
    strategy: str
    features: dict = field(default_factory=dict)
    fallback: bool = False
    fallback_reason: Optional[str] = None


class Predictor(Protocol):
    model_loaded: bool
    model_version: str

    def predict(self, user_id: int, movie_id: int, overrides: Optional[dict]) -> Prediction: ...
    def recommend(self, user_id: int, n: int) -> Recommendations: ...


class StubPredictor:
    """Placeholder until the registry model is wired in. Always answers with the global mean and says so."""
    model_loaded = False
    model_version = "stub"

    def predict(self, user_id, movie_id, overrides):
        features = {"user_id": user_id, "movie_id": movie_id, **(overrides or {})}
        return Prediction(GLOBAL_MEAN, self.model_version, features, fallback=True, fallback_reason="model_unavailable")

    def recommend(self, user_id, n):
        items = [Recommendation(movie_id=i, predicted_rating=GLOBAL_MEAN) for i in range(1, n + 1)]
        return Recommendations(items, self.model_version, "stub", {"user_id": user_id, "n": n},
                               fallback=True, fallback_reason="model_unavailable")


def create_app(predictor: Optional[Predictor] = None, log_db_path=request_log.DEFAULT_DB_PATH) -> FastAPI:
    predictor = predictor or StubPredictor()
    request_log.init_db(log_db_path)
    app = FastAPI(title="Movie Rating API", version="0.1.0")
    app.state.predictor = predictor

    @app.get("/health", response_model=HealthResponse)
    def health():
        return HealthResponse(status="ok", model_loaded=predictor.model_loaded, model_version=predictor.model_version)

    @app.post("/predict", response_model=PredictResponse)
    def predict(req: PredictRequest):
        overrides = req.overrides.model_dump(exclude_none=True) if req.overrides else None
        pred = predictor.predict(req.user_id, req.movie_id, overrides)
        request_id = uuid.uuid4().hex
        request_log.log_request(request_id=request_id, endpoint="predict", user_id=req.user_id,
                                movie_id=req.movie_id, inputs=pred.features, prediction=pred.rating, output=None,
                                model_version=pred.model_version, fallback=pred.fallback,
                                fallback_reason=pred.fallback_reason, db_path=log_db_path)
        return PredictResponse(request_id=request_id, user_id=req.user_id, movie_id=req.movie_id,
                               predicted_rating=pred.rating, model_version=pred.model_version,
                               fallback=pred.fallback, fallback_reason=pred.fallback_reason)

    @app.get("/recommend/{user_id}", response_model=RecommendResponse)
    def recommend(user_id: int = Path(..., ge=1, le=MAX_ID),
                  n: int = Query(DEFAULT_TOP_N, ge=1, le=MAX_TOP_N)):
        rec = predictor.recommend(user_id, n)
        request_id = uuid.uuid4().hex
        request_log.log_request(request_id=request_id, endpoint="recommend", user_id=user_id, movie_id=None,
                                inputs=rec.features, prediction=None,
                                output=[r.model_dump() for r in rec.items], model_version=rec.model_version,
                                fallback=rec.fallback, fallback_reason=rec.fallback_reason, db_path=log_db_path)
        return RecommendResponse(request_id=request_id, user_id=user_id, n=n, model_version=rec.model_version,
                                 strategy=rec.strategy, fallback=rec.fallback, fallback_reason=rec.fallback_reason,
                                 recommendations=rec.items)

    return app

