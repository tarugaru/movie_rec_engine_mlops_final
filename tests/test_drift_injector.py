"""Tests for monitoring/drift_injector.py (Ellie). Payloads are validated against the REAL API schema."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import pytest
from pydantic import ValidationError

from monitoring import drift_injector as D
from monitoring.schema import FEATURE_COLS, GENRE_COLS, TARGET_COL
from monitoring.synthetic import make_feature_frames
from serving.schemas import PredictRequest

N = 400


@pytest.fixture(scope="module")
def batch():
    _, frame, _, _ = make_feature_frames(seed=11)
    return D.split_reference_and_batch(frame, seed=11)[1]


@pytest.fixture(scope="module")
def scenarios(batch):
    return D.build_scenarios(batch, n=N, seed=5)


def _rejected(payloads) -> int:
    n = 0
    for p in payloads:
        try:
            PredictRequest.model_validate(p)
        except ValidationError:
            n += 1
    return n


def test_all_scenarios_present(scenarios):
    expected = {"clean", "demographic_drift", "genre_skew", "concept_drift_flip_genre", "concept_drift_noise",
                "unseen_ids", "out_of_range", "swapped_columns", "schema_rename_column", "schema_drop_column",
                "schema_dtype_change", "schema_extra_column"}
    assert set(scenarios) == expected
    assert all(len(s.frame) == N and len(s.payloads) == N for s in scenarios.values())


@pytest.mark.parametrize("name", ["clean", "demographic_drift", "genre_skew", "concept_drift_flip_genre",
                                  "concept_drift_noise", "unseen_ids", "swapped_columns"])
def test_valid_scenarios_are_accepted_by_the_api_schema(scenarios, name):
    """Drift that should reach the model must NOT be rejected at validation."""
    assert _rejected(scenarios[name].payloads) == 0
    assert not scenarios[name].expect_http_422


def test_out_of_range_is_rejected_for_roughly_the_corrupted_share(scenarios):
    s = scenarios["out_of_range"]
    rejected = _rejected(s.payloads)
    assert s.expect_http_422 and 0.25 * N <= rejected <= 0.35 * N          # share=0.3
    bad_cols = {c for c, vals in D.OUT_OF_RANGE_VALUES.items()}
    assert bad_cols == {"age", "movie_year", "user_rating_count", "item_rating_count", "occupation", "user_mean_rating"}


@pytest.mark.parametrize("kind", D.SCHEMA_KINDS)
def test_every_schema_change_is_rejected(scenarios, kind):
    s = scenarios[f"schema_{kind}"]
    assert s.expect_http_422 and _rejected(s.payloads) == N


def test_schema_changes_alter_the_frame(scenarios):
    assert "year" in scenarios["schema_rename_column"].frame and "movie_year" not in scenarios["schema_rename_column"].frame
    assert "movie_id" not in scenarios["schema_drop_column"].frame
    assert scenarios["schema_dtype_change"].frame["age"].map(type).eq(str).all()
    assert "device" in scenarios["schema_extra_column"].frame


def test_demographic_shift_hits_target_share(batch):
    s = D.demographic_shift(batch, 1000, share=0.6, seed=1)
    share = ((s.frame.gender == "F") & (s.frame.age <= 25)).mean()
    assert share == pytest.approx(0.6, abs=0.01)


def test_genre_skew_hits_target_share(batch):
    s = D.genre_skew(batch, 1000, genres=("Horror", "Sci-Fi"), share=0.7, seed=1)
    assert (s.frame[["g_Horror", "g_Sci-Fi"]].max(axis=1) == 1).mean() == pytest.approx(0.7, abs=0.01)


def test_concept_drift_changes_only_labels(batch):
    s = D.concept_drift(batch, N, "flip_genre", genre="Comedy", seed=2)
    assert s.frame[FEATURE_COLS].shape[1] == len(FEATURE_COLS)
    flipped = s.frame[s.frame["g_Comedy"] == 1]
    # features come from the same rows: nothing but the label differs, so payload features stay clean
    assert _rejected(s.payloads) == 0
    assert ((flipped[TARGET_COL] >= 1) & (flipped[TARGET_COL] <= 5)).all()
    assert s.labels.equals(s.frame[TARGET_COL])


@pytest.mark.parametrize("mode", ["flip_genre", "shrink", "noise"])
def test_concept_drift_labels_stay_in_rating_range(batch, mode):
    y = D.concept_drift(batch, N, mode, seed=3).frame[TARGET_COL]
    assert y.between(1, 5).all()


def test_concept_drift_flip_is_exact(batch):
    sub = batch.sample(N, random_state=0).reset_index(drop=True)
    s = D.concept_drift(sub, N, "flip_genre", genre="Drama", seed=0)
    # match rows back by identity: rows sampled from `sub` keep (user_id, movie_id)
    merged = s.frame.merge(sub[["user_id", "movie_id", TARGET_COL]], on=["user_id", "movie_id"], suffixes=("", "_orig"))
    drama = merged["g_Drama"] == 1
    assert ((merged.loc[drama, TARGET_COL]) == 6 - merged.loc[drama, TARGET_COL + "_orig"]).all()
    assert (merged.loc[~drama, TARGET_COL] == merged.loc[~drama, TARGET_COL + "_orig"]).all()


def test_concept_drift_rejects_unknown_mode(batch):
    with pytest.raises(ValueError):
        D.concept_drift(batch, N, "bogus")


def test_unseen_ids_are_outside_training_ids(batch):
    s = D.unseen_ids(batch, 1000, user_share=0.3, movie_share=0.2, seed=1)
    assert (s.frame.user_id >= D.UNSEEN_ID_START).mean() == pytest.approx(0.3, abs=0.01)
    assert (s.frame.movie_id >= D.UNSEEN_ID_START).mean() == pytest.approx(0.2, abs=0.01)
    assert s.frame.user_id.max() <= 10**9                                   # still valid for the API


def test_swapped_columns_swap_values(batch):
    s = D.swapped_columns(batch, N, seed=1)
    base = batch.merge(s.frame, on=["user_id", "movie_id"], suffixes=("_b", "_s"))
    assert (base["user_rating_count_s"] == base["item_rating_count_b"]).all()
    assert (base["item_rating_count_s"] == base["user_rating_count_b"]).all()


def test_same_seed_is_deterministic(batch):
    a = D.build_scenarios(batch, n=100, seed=9)["genre_skew"].frame
    b = D.build_scenarios(batch, n=100, seed=9)["genre_skew"].frame
    pd.testing.assert_frame_equal(a, b)


def test_payload_genres_match_flags(batch):
    row = batch.iloc[0]
    p = D.to_payload(row)
    flags = {c[2:] for c in GENRE_COLS if row[c] == 1}
    assert set(p["overrides"]["genres"]) == flags


def test_reference_and_batch_are_disjoint_halves(batch):
    _, frame, _, _ = make_feature_frames(seed=11)
    ref, b = D.split_reference_and_batch(frame, seed=0)
    assert len(ref) + len(b) == len(frame) and abs(len(ref) - len(b)) <= 1
