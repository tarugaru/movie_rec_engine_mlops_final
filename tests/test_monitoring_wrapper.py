"""Tests for monitoring/evidently_wrapper.py (Ellie).

The key properties from the plan: the clean batch raises no alert, and each injected scenario raises its alert.
Synthetic predictions do not depend on features, so prediction_drift is not asserted here (that is verified
against the real model in Week 3); NDCG needs ranked lists and is tested separately with a passed-in value.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import pytest

from monitoring import drift_injector as D
from monitoring import evidently_wrapper as W
from monitoring import thresholds as T
from monitoring.synthetic import make_feature_frames

NOT_CHECKED_ON_SYNTHETIC = {T.PREDICTION_DRIFT, T.NDCG_DROP, T.HTTP_422}   # HTTP 422 is an API-replay signal


@pytest.fixture(scope="module")
def setup():
    train, frame, _, _ = make_feature_frames(seed=21)
    ref, batch = D.split_reference_and_batch(frame, seed=21)
    return {"train": train, "ref": ref, "batch": batch, "baseline": W.compute_baseline(ref)}


@pytest.fixture(scope="module")
def scenarios(setup):
    return D.build_scenarios(setup["batch"], n=800, seed=7)


def _run(setup, frame, label="t"):
    return W.run_monitoring(setup["ref"], frame, label=label, baseline=setup["baseline"],
                            known_users=set(setup["train"].user_id), known_movies=set(setup["train"].movie_id))


def test_clean_batch_raises_no_alert(setup, scenarios):
    res = _run(setup, scenarios["clean"].frame)
    assert res.fired == set(), res.alerts


@pytest.mark.parametrize("seed", range(5))
def test_clean_batches_never_false_alarm(seed):
    """Different random halves of the clean data: no alert on any of them (thresholds sit above natural noise)."""
    _, frame, _, _ = make_feature_frames(seed=30 + seed)
    ref, batch = D.split_reference_and_batch(frame, seed=seed)
    res = W.run_monitoring(ref, batch, baseline=W.compute_baseline(ref))
    assert res.fired == set(), (seed, res.alerts)


SCENARIO_NAMES = ["demographic_drift", "genre_skew", "concept_drift_flip_genre", "concept_drift_noise",
                  "unseen_ids", "out_of_range", "swapped_columns", "schema_rename_column", "schema_drop_column",
                  "schema_dtype_change", "schema_extra_column"]


@pytest.mark.parametrize("name", SCENARIO_NAMES)
def test_each_scenario_raises_its_expected_alerts(setup, scenarios, name):
    s = scenarios[name]
    res = _run(setup, s.frame, name)
    required = set(s.expected) - NOT_CHECKED_ON_SYNTHETIC
    assert required <= res.fired, f"{name}: expected {required}, fired {res.fired}"


def test_concept_drift_is_not_reported_as_data_drift(setup, scenarios):
    """Only labels change, so data drift stays quiet and RMSE carries the alert (separates the two failure types)."""
    res = _run(setup, scenarios["concept_drift_flip_genre"].frame)
    assert T.RMSE_RISE in res.fired and T.DATA_DRIFT not in res.fired


def test_no_rmse_alert_until_labels_arrive(setup, scenarios):
    frame = scenarios["concept_drift_flip_genre"].frame.assign(true_rating=float("nan"))
    res = _run(setup, frame)
    assert T.RMSE_RISE not in res.fired and "rmse" not in res.metrics


def test_rmse_alert_uses_threshold_relative_to_baseline(setup):
    cur = setup["batch"].copy()
    cur["prediction"] = (cur["prediction"] + 0.01).clip(1, 5)             # tiny change: below the 15% threshold
    assert T.RMSE_RISE not in _run(setup, cur).fired


def test_unseen_rate_uses_fallback_reason_when_present(setup):
    cur = setup["batch"].copy()
    cur["fallback_reason"] = [None] * (len(cur) - 100) + ["unknown_user"] * 100      # ~10%+ of 800ish rows
    assert T.UNSEEN_IDS in _run(setup, cur).fired
    cur["fallback_reason"] = None
    assert T.UNSEEN_IDS not in _run(setup, cur).fired


def test_ndcg_drop_alert():
    base = {"rmse": 1.0, "ndcg10": 0.058}
    ref = make_feature_frames(seed=1)[1]
    res = W.run_monitoring(ref, ref.sample(300, random_state=0), baseline=base, ndcg10=0.040)   # -31%
    assert T.NDCG_DROP in res.fired
    res = W.run_monitoring(ref, ref.sample(300, random_state=0), baseline=base, ndcg10=0.056)   # -3%
    assert T.NDCG_DROP not in res.fired


def test_small_batch_is_not_judged_for_drift(setup):
    res = _run(setup, setup["batch"].head(20))
    assert T.DATA_DRIFT not in res.fired and any(a.signal == "insufficient_rows" for a in res.alerts)


def test_html_reports_are_written(setup, scenarios, tmp_path):
    out = tmp_path / "drift.html"
    W.run_monitoring(setup["ref"], scenarios["clean"].frame, baseline=setup["baseline"], report_path=str(out))
    assert out.exists() and out.stat().st_size > 1000 and out.with_suffix(".rmse.html").exists()


def test_wrapper_refuses_a_different_evidently_version(monkeypatch, setup):
    monkeypatch.setattr(W, "_pkg_version", lambda name: "0.0.1")
    with pytest.raises(RuntimeError, match="pinned"):
        _run(setup, setup["batch"])


def test_check_schema_and_ranges_unit(setup):
    good = setup["batch"]
    assert W.check_schema(good) == [] and W.check_ranges(good) == {}
    assert "age" in W.check_ranges(good.assign(age=-5)) and "movie_year" in W.check_ranges(good.assign(movie_year=3025))
    assert any("dtype" in p for p in W.check_schema(good.assign(age=good.age.astype(str))))
    assert any("missing" in p for p in W.check_schema(good.drop(columns=["movie_year"])))
    assert any("unexpected" in p for p in W.check_schema(good.assign(device="x")))
