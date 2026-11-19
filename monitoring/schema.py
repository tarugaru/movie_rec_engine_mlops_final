"""Column names and allowed values for everything in monitoring/.

Allowed ranges are IMPORTED from serving/schemas.py (Member 3) so the API, the drift injector and the monitor
all agree on a single definition. Column names here match the API's `overrides` fields so one frame row maps
directly to one /predict request (see drift_injector.to_payload).
"""
from __future__ import annotations

from serving.schemas import (  # single source of truth for ranges
    AGE_CODES, GENDERS, GENRES, MAX_COUNT, MOVIE_YEAR_RANGE, OCCUPATION_RANGE, RATING_RANGE,
)

ID_COLS = ["user_id", "movie_id"]
GENRE_COLS = [f"g_{g}" for g in GENRES]          # same g_<Genre> naming as src/train.py
CATEGORICAL_FEATURES = ["gender"]
NUMERIC_FEATURES = ["age", "occupation", "movie_year",
                    "user_mean_rating", "user_rating_count", "item_mean_rating", "item_rating_count"]
FEATURE_COLS = CATEGORICAL_FEATURES + NUMERIC_FEATURES + GENRE_COLS   # what the model sees (drift is measured here)

PREDICTION_COL = "prediction"    # model output, from request_log.prediction
TARGET_COL = "true_rating"       # NULL until backfilled, from request_log.true_rating

# column -> (low, high) inclusive. Used by the range check in the monitoring wrapper.
RANGES = {
    "age": (min(AGE_CODES), max(AGE_CODES)),
    "occupation": OCCUPATION_RANGE,
    "movie_year": MOVIE_YEAR_RANGE,
    "user_mean_rating": RATING_RANGE,
    "item_mean_rating": RATING_RANGE,
    "user_rating_count": (0, MAX_COUNT),
    "item_rating_count": (0, MAX_COUNT),
    PREDICTION_COL: RATING_RANGE,
    TARGET_COL: RATING_RANGE,
}
ALLOWED_VALUES = {
    "gender": set(GENDERS),
    "age": set(AGE_CODES),
    **{c: {0, 1} for c in GENRE_COLS},
}
# expected dtype *kind* per column: i=int, f=float, O=object/str
EXPECTED_DTYPE_KINDS = {
    "gender": "O", "age": "i", "occupation": "i", "movie_year": "i",
    "user_mean_rating": "f", "user_rating_count": "i", "item_mean_rating": "f", "item_rating_count": "i",
    **{c: "i" for c in GENRE_COLS},
}
