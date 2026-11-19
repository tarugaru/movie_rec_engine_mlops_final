"""Pydantic request/response schemas for the serving API.

These mirror the feature schema in docs/api_contract.md. The allowed ranges are defined once here (the constants
below) so the API, the tests and the drift injector can import them instead of repeating magic numbers.

Validation is strict on purpose: a value outside the allowed range, an unknown field, or a wrong dtype is a 422.
That is how the "out-of-range values" and "schema changes" drift scenarios get flagged. Unknown user/movie IDs are
NOT validation errors: they are valid input and trigger the global-mean fallback.
"""
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

# ----------------------------------------------------------------------------------------- feature ranges
GENRES = ["Action", "Adventure", "Animation", "Children's", "Comedy", "Crime", "Documentary", "Drama", "Fantasy",
          "Film-Noir", "Horror", "Musical", "Mystery", "Romance", "Sci-Fi", "Thriller", "War", "Western"]
GENDERS = ("F", "M")
AGE_CODES = (1, 18, 25, 35, 45, 50, 56)  # ML-1M age buckets: 1="<18", 18="18-24", 25="25-34", ... 56="56+"
OCCUPATION_RANGE = (0, 20)               # ML-1M occupation codes
RATING_RANGE = (1.0, 5.0)
MOVIE_YEAR_RANGE = (1900, 2030)          # ML-1M movies span 1919-2000; the upper bound leaves headroom
MAX_COUNT = 100_000                      # ML-1M max is ~3.4k ratings per user/movie; this just rejects absurd values
MAX_ID = 10**9                           # IDs are not range-checked against training data (unseen IDs are allowed)
MAX_TOP_N = 50
DEFAULT_TOP_N = 10

Gender = Literal["F", "M"]
AgeCode = Literal[1, 18, 25, 35, 45, 50, 56]


class _Strict(BaseModel):
    # extra="forbid": a renamed/added column is a 422, not silently ignored (schema-change scenario)
    model_config = ConfigDict(extra="forbid", strict=True)


class FeatureOverrides(_Strict):
    """Optional features that replace the values the API would normally look up for this user/movie.

    Omitted fields are looked up server-side (users.dat / movies.dat / train statistics). The drift injector uses
    these to corrupt individual features without needing new users or movies.
    """
    age: Optional[AgeCode] = Field(None, description="ML-1M age bucket code")
    gender: Optional[Gender] = None
    occupation: Optional[int] = Field(None, ge=OCCUPATION_RANGE[0], le=OCCUPATION_RANGE[1])
    movie_year: Optional[int] = Field(None, ge=MOVIE_YEAR_RANGE[0], le=MOVIE_YEAR_RANGE[1])
    genres: Optional[list[Literal[tuple(GENRES)]]] = Field(None, description="Replaces the movie's genre flags")
    user_mean_rating: Optional[float] = Field(None, ge=RATING_RANGE[0], le=RATING_RANGE[1])
    user_rating_count: Optional[int] = Field(None, ge=0, le=MAX_COUNT)
    item_mean_rating: Optional[float] = Field(None, ge=RATING_RANGE[0], le=RATING_RANGE[1])
    item_rating_count: Optional[int] = Field(None, ge=0, le=MAX_COUNT)

    @field_validator("genres")
    @classmethod
    def _unique_genres(cls, v):
        if v is not None and len(set(v)) != len(v):
            raise ValueError("genres must not contain duplicates")
        return v


# --------------------------------------------------------------------------------------------- /predict
class PredictRequest(_Strict):
    user_id: int = Field(..., ge=1, le=MAX_ID)
    movie_id: int = Field(..., ge=1, le=MAX_ID)
    overrides: Optional[FeatureOverrides] = None


FallbackReason = Literal["unknown_user", "unknown_movie", "unknown_user_and_movie", "model_unavailable"]


class PredictResponse(BaseModel):
    request_id: str
    user_id: int
    movie_id: int
    predicted_rating: float = Field(..., ge=RATING_RANGE[0], le=RATING_RANGE[1])
    model_version: str
    fallback: bool
    fallback_reason: Optional[FallbackReason] = None


# ----------------------------------------------------------------------------------------- /recommend
class Recommendation(BaseModel):
    movie_id: int
    predicted_rating: float = Field(..., ge=RATING_RANGE[0], le=RATING_RANGE[1])
    title: Optional[str] = None


class RecommendResponse(BaseModel):
    request_id: str
    user_id: int
    n: int
    model_version: str
    strategy: str = Field(..., description="How the list was built, e.g. 'mf_rank', 'popular_rerank', 'stub'")
    fallback: bool
    fallback_reason: Optional[FallbackReason] = None
    recommendations: list[Recommendation]


# -------------------------------------------------------------------------------------------- /health
class HealthResponse(BaseModel):
    status: Literal["ok"]
    model_loaded: bool
    model_version: str
