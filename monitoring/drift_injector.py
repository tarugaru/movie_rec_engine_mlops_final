"""Drift injector (Ellie): builds corrupted batches from a CLEAN feature frame for the Section 7 scenarios.

Every scenario returns a `Scenario` holding
  frame     the corrupted feature frame (for offline Evidently / wrapper checks)
  payloads  matching POST /predict bodies (user_id, movie_id, overrides) to send to the deployed API
  labels    true ratings to backfill into the request log afterwards (concept drift changes these)
  expect_http_422   True if the API is expected to reject the requests (out-of-range, schema changes)
  expected  the monitoring signals (see thresholds.py) that must fire

The clean frame comes from data_io.build_feature_frame(test, train, users, movies). The clean test file is the
Evidently reference, so build scenarios from the *second half* of it (see split_reference_and_batch).
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from . import thresholds as T
from .schema import GENRE_COLS, GENRES, PREDICTION_COL, TARGET_COL

UNSEEN_ID_START = 900_000   # ML-1M ids top out at 6,040 users / 3,952 movies, and the API allows ids up to 1e9


@dataclass
class Scenario:
    name: str
    description: str
    frame: pd.DataFrame
    payloads: list
    expected: list
    labels: Optional[pd.Series] = None
    expect_http_422: bool = False
    meta: dict = field(default_factory=dict)


# ------------------------------------------------------------------------------------------------ helpers
def _rng(seed) -> np.random.Generator:
    return seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)


def split_reference_and_batch(clean: pd.DataFrame, seed: int = 0):
    """Random halves of the clean test frame: one is the Evidently reference, the other the clean batch.
    This avoids comparing the test file with itself (a trivially clean result)."""
    idx = np.random.default_rng(seed).permutation(len(clean))
    half = len(clean) // 2
    return clean.iloc[idx[:half]].reset_index(drop=True), clean.iloc[idx[half:]].reset_index(drop=True)


def _resample_to_share(df: pd.DataFrame, mask: pd.Series, share: float, n: int, rng) -> pd.DataFrame:
    """Draw n rows (with replacement) so that `share` of them satisfy `mask`."""
    k = int(round(n * share))
    pos, neg = df[mask], df[~mask]
    if len(pos) == 0 or len(neg) == 0:
        raise ValueError("cannot resample: mask selects all or none of the rows")
    out = pd.concat([pos.sample(k, replace=True, random_state=int(rng.integers(1 << 31))),
                     neg.sample(n - k, replace=True, random_state=int(rng.integers(1 << 31)))])
    return out.sample(frac=1.0, random_state=int(rng.integers(1 << 31))).reset_index(drop=True)


def to_payload(row: pd.Series) -> dict:
    """One frame row -> one /predict request body. All features go in `overrides` so injected values reach the
    model (otherwise the API would look the clean values up server-side)."""
    genres = [g for g, col in zip(GENRES, GENRE_COLS) if col in row.index and row[col] == 1]
    ov = {
        "age": int(row["age"]), "gender": str(row["gender"]), "occupation": int(row["occupation"]),
        "movie_year": int(row["movie_year"]), "genres": genres,
        "user_mean_rating": float(row["user_mean_rating"]), "user_rating_count": int(row["user_rating_count"]),
        "item_mean_rating": float(row["item_mean_rating"]), "item_rating_count": int(row["item_rating_count"]),
    }
    return {"user_id": int(row["user_id"]), "movie_id": int(row["movie_id"]), "overrides": ov}


def to_payloads(df: pd.DataFrame) -> list:
    return [to_payload(r) for _, r in df.iterrows()]


def _scenario(name, desc, frame, expected, *, payloads=None, expect_422=False, **meta) -> Scenario:
    return Scenario(name=name, description=desc, frame=frame, expected=expected,
                    payloads=to_payloads(frame) if payloads is None else payloads,
                    labels=frame[TARGET_COL].copy() if TARGET_COL in frame else None,
                    expect_http_422=expect_422, meta=meta)


# ------------------------------------------------------------------------------------------- 1. clean
def clean_batch(batch: pd.DataFrame, n: int, seed=0) -> Scenario:
    """The control: untouched rows. Must raise NO alert."""
    frame = batch.sample(min(n, len(batch)), random_state=int(_rng(seed).integers(1 << 31))).reset_index(drop=True)
    return _scenario("clean", "Untouched held-out rows (control).", frame, expected=[])


# --------------------------------------------------------------------------- 2. demographic data drift
def demographic_shift(batch: pd.DataFrame, n: int, share: float = 0.6, seed=0) -> Scenario:
    """Shift the user mix: `share` of requests come from young (age <= 25) female users.
    In ML-1M that group is only a small fraction of ratings, so gender AND age distributions move together."""
    rng = _rng(seed)
    mask = (batch["gender"] == "F") & (batch["age"] <= 25)
    frame = _resample_to_share(batch, mask, share, n, rng)
    return _scenario("demographic_drift", f"{share:.0%} of requests from female users aged <= 25.", frame,
                     [T.DATA_DRIFT, T.PREDICTION_DRIFT], share=share)


# ------------------------------------------------------------------------------------- 3. genre skew
def genre_skew(batch: pd.DataFrame, n: int, genres=("Horror", "Sci-Fi"), share: float = 0.7, seed=0) -> Scenario:
    """Skew requests toward certain genres: `share` of requests are for movies in any of `genres`."""
    rng = _rng(seed)
    mask = batch[[f"g_{g}" for g in genres]].max(axis=1) == 1
    frame = _resample_to_share(batch, mask, share, n, rng)
    return _scenario("genre_skew", f"{share:.0%} of requests for {'/'.join(genres)} movies.", frame,
                     [T.DATA_DRIFT, T.PREDICTION_DRIFT], genres=list(genres), share=share)


# --------------------------------------------------------------------------------- 4. concept drift
def concept_drift(batch: pd.DataFrame, n: int, mode: str = "flip_genre", genre: str = "Comedy",
                  noise_sd: float = 1.0, shrink: float = 0.3, seed=0) -> Scenario:
    """Change the input->rating relationship. Features and requests are unchanged; only the TRUE ratings
    (backfilled later) move, so data drift stays quiet and RMSE / NDCG@10 must catch it.
      flip_genre  rating -> 6 - rating for movies in `genre`
      shrink      pull all ratings toward 3 (rating -> 3 + (rating - 3) * shrink)
      noise       add Gaussian noise to every rating, then round and clip to 1-5
    """
    rng = _rng(seed)
    frame = batch.sample(min(n, len(batch)), random_state=int(rng.integers(1 << 31))).reset_index(drop=True)
    y = frame[TARGET_COL].astype(float).copy()
    if mode == "flip_genre":
        m = frame[f"g_{genre}"] == 1
        y[m] = 6.0 - y[m]
        desc = f"Ratings flipped (6 - r) for {genre} movies."
    elif mode == "shrink":
        y = 3.0 + (y - 3.0) * shrink
        desc = f"Ratings shrunk toward 3 (x{shrink})."
    elif mode == "noise":
        y = np.clip(np.round(y + rng.normal(0, noise_sd, len(y))), 1, 5)
        desc = f"Gaussian noise (sd={noise_sd}) added to ratings."
    else:
        raise ValueError(f"unknown concept drift mode: {mode}")
    frame[TARGET_COL] = y
    return _scenario(f"concept_drift_{mode}", desc, frame, [T.RMSE_RISE, T.NDCG_DROP], mode=mode)


# ------------------------------------------------------------------------------------- 5. unseen IDs
def unseen_ids(batch: pd.DataFrame, n: int, user_share: float = 0.3, movie_share: float = 0.3, seed=0) -> Scenario:
    """Replace a share of user and movie ids with ids that never appeared in training.
    Valid input to the API: it must answer with the global mean and fallback=true, and the unseen-ID rate must rise."""
    rng = _rng(seed)
    frame = batch.sample(min(n, len(batch)), random_state=int(rng.integers(1 << 31))).reset_index(drop=True)
    nu, nm = int(len(frame) * user_share), int(len(frame) * movie_share)
    frame.loc[rng.choice(len(frame), nu, replace=False), "user_id"] = UNSEEN_ID_START + np.arange(nu)
    frame.loc[rng.choice(len(frame), nm, replace=False), "movie_id"] = UNSEEN_ID_START + np.arange(nm)
    return _scenario("unseen_ids", f"{user_share:.0%} unseen users, {movie_share:.0%} unseen movies.", frame,
                     [T.UNSEEN_IDS], user_share=user_share, movie_share=movie_share)


# ------------------------------------------------------------------------------ 6. out-of-range values
OUT_OF_RANGE_VALUES = {"age": [-5, 200], "movie_year": [3025, 1066], "user_rating_count": [10**7],
                       "item_rating_count": [10**7], "occupation": [99], "user_mean_rating": [9.9]}


def out_of_range(batch: pd.DataFrame, n: int, share: float = 0.3, seed=0) -> Scenario:
    """Set features to impossible values (age -5/200, movie year 3025, counts of 10 million, ...) in `share` of rows.
    The API validates strictly, so these requests must come back HTTP 422. The frame keeps the bad values so the
    wrapper's range check can be verified offline too."""
    rng = _rng(seed)
    frame = batch.sample(min(n, len(batch)), random_state=int(rng.integers(1 << 31))).reset_index(drop=True)
    bad_rows = rng.choice(len(frame), int(len(frame) * share), replace=False)
    cols = list(OUT_OF_RANGE_VALUES)
    for k, r in enumerate(bad_rows):               # round-robin so every column is exercised
        col = cols[k % len(cols)]
        vals = OUT_OF_RANGE_VALUES[col]
        frame.loc[r, col] = vals[(k // len(cols)) % len(vals)]
    # to_payload() would cast fine; Pydantic then rejects them. Floats stay floats, ints stay ints.
    return _scenario("out_of_range", f"{share:.0%} of rows contain impossible feature values.", frame,
                     [T.RANGE_VIOLATION, T.HTTP_422], expect_422=True, share=share)


# --------------------------------------------------------------------------------- 7. schema changes
SCHEMA_KINDS = ("rename_column", "drop_column", "dtype_change", "extra_column")


def schema_change(batch: pd.DataFrame, n: int, kind: str = "rename_column", seed=0) -> Scenario:
    """Break the schema. Applied to BOTH representations:
      frame     a column is renamed / dropped / retyped (the wrapper's schema check must flag it)
      payloads  the JSON key is renamed / dropped / sent as a string / an unknown key is added (API must 422)
    """
    rng = _rng(seed)
    clean = batch.sample(min(n, len(batch)), random_state=int(rng.integers(1 << 31))).reset_index(drop=True)
    payloads = to_payloads(clean)
    frame = clean.copy()
    if kind == "rename_column":
        frame = frame.rename(columns={"movie_year": "year"})
        for p in payloads:
            p["overrides"]["year"] = p["overrides"].pop("movie_year")
    elif kind == "drop_column":
        frame = frame.drop(columns=["movie_id"])
        for p in payloads:
            del p["movie_id"]
    elif kind == "dtype_change":
        frame["age"] = frame["age"].astype(str)
        for p in payloads:
            p["overrides"]["age"] = str(p["overrides"]["age"])
    elif kind == "extra_column":
        frame["device"] = "mobile"
        for p in payloads:
            p["device"] = "mobile"
    else:
        raise ValueError(f"unknown schema change: {kind}")
    return _scenario(f"schema_{kind}", f"Schema change: {kind}.", frame, [T.SCHEMA_MISMATCH, T.HTTP_422],
                     payloads=payloads, expect_422=True, kind=kind)


# ---------------------------------------------------------------------------- 8. swapped columns (optional)
def swapped_columns(batch: pd.DataFrame, n: int, a: str = "user_rating_count", b: str = "item_rating_count",
                    seed=0) -> Scenario:
    """Swap two feature columns that share a valid range, so the API ACCEPTS the data but both distributions shift
    (user counts are tens-to-hundreds, item counts hundreds-to-thousands)."""
    rng = _rng(seed)
    frame = batch.sample(min(n, len(batch)), random_state=int(rng.integers(1 << 31))).reset_index(drop=True)
    frame[[a, b]] = frame[[b, a]].to_numpy()
    return _scenario("swapped_columns", f"Columns {a} and {b} swapped.", frame, [T.DATA_DRIFT, T.PREDICTION_DRIFT],
                     swapped=[a, b])


# ----------------------------------------------------------------------------------------------- registry
def build_scenarios(batch: pd.DataFrame, n: int = 2000, seed: int = 0) -> dict:
    """All scenarios (plus the clean control), keyed by name. `batch` = the clean-batch half of the test frame."""
    items = [clean_batch(batch, n, seed), demographic_shift(batch, n, seed=seed + 1),
             genre_skew(batch, n, seed=seed + 2), concept_drift(batch, n, "flip_genre", seed=seed + 3),
             concept_drift(batch, n, "noise", seed=seed + 4), unseen_ids(batch, n, seed=seed + 5),
             out_of_range(batch, n, seed=seed + 6), swapped_columns(batch, n, seed=seed + 7)]
    items += [schema_change(batch, n, k, seed=seed + 8) for k in SCHEMA_KINDS]
    return {s.name: s for s in items}
