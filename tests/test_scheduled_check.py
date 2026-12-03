"""Tests for monitoring/scheduled_check.py (the logic behind the scheduled monitoring DAG)."""
import json
import sqlite3
import sys
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest

from monitoring import drift_injector as D
from monitoring import scheduled_check as S
from monitoring import thresholds as T
from monitoring.evidently_wrapper import compute_baseline
from monitoring.schema import GENRE_COLS
from monitoring.synthetic import make_feature_frames
from serving import request_log

FEATURES = ["user_id", "movie_id", "gender", "age", "occupation", "movie_year", "user_mean_rating",
            "user_rating_count", "item_mean_rating", "item_rating_count", *GENRE_COLS]


def _plain(v):
    return v.item() if isinstance(v, np.generic) else v


def _log(db, frame, prefix, endpoint="predict"):
    """Write frame rows into a request log the way the API does (features in inputs_json, no true_rating)."""
    for i, (_, r) in enumerate(frame.iterrows()):
        request_log.log_request(request_id=f"{prefix}{i}", endpoint=endpoint, user_id=int(r.user_id),
                                movie_id=int(r.movie_id), inputs={c: _plain(r[c]) for c in FEATURES},
                                prediction=float(r.prediction), output=None, model_version="t", fallback=False,
                                fallback_reason=None, db_path=db)


def _labels(db):
    with closing(sqlite3.connect(db)) as c:
        return dict(c.execute("SELECT request_id, true_rating FROM request_log").fetchall())


# ----------------------------------------------------------------------------------------------- labels and reads
def test_backfill_only_fills_missing_labels_for_known_pairs(tmp_path):
    db = tmp_path / "log.sqlite"
    request_log.init_db(db)
    _, frame, _, _ = make_feature_frames(seed=3)
    sub = frame.head(4)
    _log(db, sub, "p")
    request_log.log_request(request_id="rec", endpoint="recommend", user_id=1, movie_id=None, inputs={}, prediction=None,
                            output=[], model_version="t", fallback=False, fallback_reason=None, db_path=db)
    request_log.backfill_true_rating("p0", 1.0, db)                       # already labelled: must stay 1.0
    ratings = {(int(r.user_id), int(r.movie_id)): 5.0 for r in sub.head(3).itertuples()}   # p3 has no real rating
    n = S.backfill_missing_labels(db, ratings)
    labels = _labels(db)
    assert n == 2 and labels["p0"] == 1.0 and labels["p1"] == 5.0 and labels["p2"] == 5.0
    assert labels["p3"] is None and labels["rec"] is None


def test_read_log_since_filters_by_time_and_endpoint(tmp_path):
    db = tmp_path / "log.sqlite"
    request_log.init_db(db)
    _, frame, _, _ = make_feature_frames(seed=4)
    _log(db, frame.head(3), "x")
    with closing(sqlite3.connect(db)) as c, c:
        c.execute("UPDATE request_log SET timestamp = '2020-01-01T00:00:00+00:00' WHERE request_id = 'x0'")
    out = S.read_log_since(db, "2021-01-01T00:00:00+00:00")
    assert sorted(out.request_id) == ["x1", "x2"]
    assert {"user_mean_rating", "g_Drama", "prediction", "true_rating", "fallback_reason"} <= set(out.columns)
    assert S.read_log_since(db, "2030-01-01T00:00:00+00:00").empty


def test_read_log_by_ids(tmp_path):
    db = tmp_path / "log.sqlite"
    request_log.init_db(db)
    _, frame, _, _ = make_feature_frames(seed=4)
    _log(db, frame.head(5), "y")
    assert sorted(S.read_log_by_ids(db, ["y1", "y3", "nope"]).request_id) == ["y1", "y3"]
    assert S.read_log_by_ids(db, []).empty


# --------------------------------------------------------------------------------------------------- run_check
@pytest.fixture()
def world(tmp_path):
    _, frame, _, _ = make_feature_frames(seed=51)
    ref, batch = D.split_reference_and_batch(frame, seed=51)
    state = tmp_path / "state"
    state.mkdir()
    ref.to_csv(state / "reference.csv", index=False)
    (state / "baseline.json").write_text(json.dumps({**compute_baseline(ref), "model_version": "t",
                                                     "reference_until": "2000-01-01T00:00:00+00:00"}))
    db = tmp_path / "log.sqlite"
    request_log.init_db(db)
    truth = {(int(r.user_id), int(r.movie_id)): float(r.true_rating) for r in batch.itertuples()}
    return {"batch": batch, "state": state, "db": db, "truth": truth}


def _check(w, **kw):
    kw.setdefault("min_users", None)
    return S.run_check(w["db"], w["state"], None, ratings=w["truth"], **kw)


def test_run_check_needs_a_reference(tmp_path):
    with pytest.raises(FileNotFoundError):
        S.run_check(tmp_path / "log.sqlite", tmp_path / "empty", None, ratings={})


def test_run_check_skips_a_window_with_too_few_requests(world):
    _log(world["db"], world["batch"].head(20), "a")
    r = _check(world)
    assert r["status"] == "skipped" and r["rows"] == 20 and r["fired"] == []


def test_clean_window_is_ok_and_labels_get_backfilled(world):
    _log(world["db"], world["batch"].head(600), "c")
    r = _check(world)
    assert r["status"] == "ok" and r["fired"] == [] and r["backfilled"] == 600
    assert r["reference_matches_model"] is True


def test_drifted_window_raises_data_drift(world):
    drifted = D.demographic_shift(world["batch"], 700, seed=5).frame
    _log(world["db"], drifted, "d")
    r = _check(world)
    assert r["status"] == "alert" and T.DATA_DRIFT in r["fired"]


def test_few_user_guard_skips_user_level_drift_and_says_so(world):
    drifted = D.demographic_shift(world["batch"], 700, seed=5).frame
    _log(world["db"], drifted, "d")
    r = _check(world, min_users=100_000)
    assert "user_drift_skipped" in [n["signal"] for n in r["notices"]]
    assert T.DATA_DRIFT not in r["fired"]


def test_window_starts_after_the_reference(world):
    _log(world["db"], world["batch"].head(300), "e")
    base = json.loads((world["state"] / "baseline.json").read_text())
    base["reference_until"] = datetime.now(timezone.utc).replace(year=2099).isoformat()   # all logged rows predate it
    (world["state"] / "baseline.json").write_text(json.dumps(base))
    r = _check(world, now=datetime(2100, 1, 1, tzinfo=timezone.utc))
    assert r["status"] == "skipped" and r["rows"] == 0
