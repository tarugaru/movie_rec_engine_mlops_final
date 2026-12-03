"""Tests for the pure parts of monitoring/run_scenarios.py (the live-API run itself is exercised by hand)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import pytest

from monitoring import drift_injector as D
from monitoring import run_scenarios as R
from monitoring import thresholds as T
from monitoring.schema import GENRE_COLS
from monitoring.synthetic import make_feature_frames
from serving import request_log


def test_every_injector_scenario_has_an_expectation_and_vice_versa():
    _, frame, _, _ = make_feature_frames(seed=2)
    scenarios = D.build_scenarios(D.split_reference_and_batch(frame)[1], n=50)
    assert set(scenarios) == set(R.MUST_FIRE)
    assert set(R.TIMELINE) <= set(R.MUST_FIRE)
    for signals in list(R.MUST_FIRE.values()) + list(R.MUST_NOT_FIRE.values()):
        assert set(signals) <= set(T.ALERT_SIGNALS)


def test_judge_clean_must_raise_nothing():
    assert R.judge("clean", set())["passed"]
    verdict = R.judge("clean", {T.DATA_DRIFT})
    assert not verdict["passed"] and verdict["forbidden"] == [T.DATA_DRIFT]


def test_judge_concept_drift_must_not_look_like_input_drift():
    assert R.judge("concept_drift_noise", {T.RMSE_RISE})["passed"]
    verdict = R.judge("concept_drift_noise", {T.RMSE_RISE, T.DATA_DRIFT})
    assert not verdict["passed"] and verdict["forbidden"] == [T.DATA_DRIFT]
    assert R.judge("concept_drift_noise", set())["missing"] == [T.RMSE_RISE]


def test_judge_schema_change_needs_both_layers_and_reports_extras():
    assert not R.judge("schema_rename_column", {T.SCHEMA_MISMATCH})["passed"]       # API 422 alert missing
    ok = R.judge("demographic_drift", {T.DATA_DRIFT, T.PREDICTION_DRIFT})
    assert ok["passed"] and ok["also_fired"] == [T.PREDICTION_DRIFT]


def test_read_log_frame_flattens_features_and_filters_by_request_id(tmp_path):
    db = tmp_path / "log.sqlite"
    request_log.init_db(db)
    feats = {"user_id": 1, "movie_id": 5, "gender": "F", "age": 25, "occupation": 3, "movie_year": 1990,
             "user_mean_rating": 3.9, "user_rating_count": 40, "item_mean_rating": 3.5, "item_rating_count": 200,
             **{c: 0 for c in GENRE_COLS}, "g_Drama": 1}
    for rid, pred in (("a", 4.0), ("b", 3.0), ("c", 2.0)):
        request_log.log_request(request_id=rid, endpoint="predict", user_id=1, movie_id=5, inputs=feats,
                                prediction=pred, output=None, model_version="v1.0.0", fallback=False,
                                fallback_reason=None, db_path=db)
    request_log.backfill_true_rating("a", 5.0, db)
    out = R.read_log_frame(db, ["a", None, "b"])
    assert sorted(out.request_id) == ["a", "b"]                                # "c" not asked for, None skipped
    assert {"user_mean_rating", "g_Drama", "prediction", "true_rating", "fallback_reason"} <= set(out.columns)
    assert "inputs_json" not in out.columns
    assert out.set_index("request_id").loc["a", "true_rating"] == 5.0
    assert np.isnan(out.set_index("request_id").loc["b", "true_rating"])


def test_read_log_frame_empty_ids_gives_empty_frame(tmp_path):
    db = tmp_path / "log.sqlite"
    request_log.init_db(db)
    assert R.read_log_frame(db, [None, None]).empty


def test_markdown_lists_every_batch_and_the_pass_count():
    rec = lambda name, passed: {"name": name, "n_sent": 10, "http_200": 10, "http_422": 0, "mode": "served",
                                "fired": [], "also_fired": [], "passed": passed, "missing": ["rmse_rise"] if not passed else [],
                                "forbidden": []}
    text = R.render_markdown([rec("clean", True), rec("concept_drift_noise", False)],
                             {"model_version": "v1.0.0", "model_loaded": True}, 100)
    assert "| clean |" in text and "FAIL (missing: rmse_rise" in text and "1 of 2 batches" in text
