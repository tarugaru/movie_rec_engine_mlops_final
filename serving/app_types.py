"""Types shared by the app and the predictors (kept apart so predictor.py and app.py do not import each other)."""
from dataclasses import dataclass, field
from typing import Optional, Protocol


@dataclass
class Prediction:
    rating: float
    model_version: str
    features: dict = field(default_factory=dict)  # what the model saw; goes to request_log.inputs_json
    fallback: bool = False
    fallback_reason: Optional[str] = None


@dataclass
class Recommendations:
    items: list  # list[schemas.Recommendation]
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
