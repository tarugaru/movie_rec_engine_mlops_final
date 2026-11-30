import json
import sqlite3

import pytest
from fastapi.testclient import TestClient

from serving import request_log
from serving.app import StubPredictor, create_app
from serving.schemas import AGE_CODES, GENRES


@pytest.fixture
def db_path(tmp_path):
    return tmp_path / "log.sqlite"


@pytest.fixture
def client(db_path):
    return TestClient(create_app(StubPredictor(), log_db_path=db_path))


def rows(db_path):
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in conn.execute("SELECT * FROM request_log ORDER BY id")]
    finally:
        conn.close()


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "model_loaded": False, "model_version": "stub"}


def test_predict_minimal(client, db_path):
    r = client.post("/predict", json={"user_id": 1, "movie_id": 1193})
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {"request_id", "user_id", "movie_id", "predicted_rating", "model_version", "fallback",
                         "fallback_reason"}
    assert 1.0 <= body["predicted_rating"] <= 5.0
    [row] = rows(db_path)
    assert row["request_id"] == body["request_id"]
    assert row["endpoint"] == "predict"
    assert row["prediction"] == body["predicted_rating"]
    assert row["true_rating"] is None
    assert row["fallback"] == 1 and row["fallback_reason"] == "model_unavailable"


def test_predict_with_overrides_are_logged(client, db_path):
    ov = {"age": 56, "gender": "F", "occupation": 20, "movie_year": 1999, "genres": ["Drama", "War"],
          "user_mean_rating": 4.2, "user_rating_count": 50, "item_mean_rating": 3.1, "item_rating_count": 10}
    assert client.post("/predict", json={"user_id": 5, "movie_id": 7, "overrides": ov}).status_code == 200
    [row] = rows(db_path)
    assert json.loads(row["inputs_json"]) == {"user_id": 5, "movie_id": 7, **ov}


def test_unseen_ids_are_valid_input(client):
    assert client.post("/predict", json={"user_id": 999_999, "movie_id": 888_888}).status_code == 200


@pytest.mark.parametrize("payload", [
    {"movie_id": 1},                                                       # missing field
    {"user_id": 1},                                                        # missing field
    {"user_id": 0, "movie_id": 1},                                         # ids start at 1
    {"user_id": -3, "movie_id": 1},
    {"user_id": "abc", "movie_id": 1},                                     # wrong dtype
    {"user_id": 1.5, "movie_id": 1},
    {"user_id": 1, "movie_id": 1, "movie": 5},                             # renamed/extra column
    {"user_id": 1, "movie_id": 1, "overrides": {"age": -5}},               # out-of-range values
    {"user_id": 1, "movie_id": 1, "overrides": {"age": 200}},
    {"user_id": 1, "movie_id": 1, "overrides": {"age": 30}},               # not an ML-1M bucket
    {"user_id": 1, "movie_id": 1, "overrides": {"movie_year": 3025}},
    {"user_id": 1, "movie_id": 1, "overrides": {"gender": "X"}},
    {"user_id": 1, "movie_id": 1, "overrides": {"occupation": 21}},
    {"user_id": 1, "movie_id": 1, "overrides": {"user_rating_count": -1}},
    {"user_id": 1, "movie_id": 1, "overrides": {"item_rating_count": 10**9}},
    {"user_id": 1, "movie_id": 1, "overrides": {"item_mean_rating": 7.5}},
    {"user_id": 1, "movie_id": 1, "overrides": {"genres": ["Nonsense"]}},
    {"user_id": 1, "movie_id": 1, "overrides": {"genres": ["Drama", "Drama"]}},
    {"user_id": 1, "movie_id": 1, "overrides": {"age_group": 25}},         # unknown override field
    {"user_id": 1, "movie_id": 1, "overrides": "none"},
])
def test_predict_rejects_bad_input_with_422_and_does_not_log(client, db_path, payload):
    assert client.post("/predict", json=payload).status_code == 422
    assert rows(db_path) == []


def test_predict_accepts_every_valid_age_code_and_genre(client):
    for age in AGE_CODES:
        assert client.post("/predict", json={"user_id": 1, "movie_id": 1, "overrides": {"age": age}}).status_code == 200
    assert client.post("/predict", json={"user_id": 1, "movie_id": 1, "overrides": {"genres": GENRES}}).status_code == 200
    assert client.post("/predict", json={"user_id": 1, "movie_id": 1, "overrides": {"genres": []}}).status_code == 200


def test_recommend_default_and_n(client, db_path):
    r = client.get("/recommend/1")
    assert r.status_code == 200
    body = r.json()
    assert body["n"] == 10 and len(body["recommendations"]) == 10
    assert {"request_id", "user_id", "model_version", "strategy", "fallback", "fallback_reason"} <= set(body)
    assert client.get("/recommend/1?n=3").json()["n"] == 3
    first = rows(db_path)[0]
    assert first["endpoint"] == "recommend" and first["movie_id"] is None and first["prediction"] is None
    assert len(json.loads(first["output_json"])) == 10


@pytest.mark.parametrize("url", ["/recommend/0", "/recommend/abc", "/recommend/-1", "/recommend/1?n=0",
                                 "/recommend/1?n=51", "/recommend/1?n=x"])
def test_recommend_rejects_bad_input(client, url):
    assert client.get(url).status_code == 422


def test_backfill_true_rating(client, db_path):
    rid = client.post("/predict", json={"user_id": 1, "movie_id": 1}).json()["request_id"]
    assert request_log.backfill_true_rating(rid, 4.0, db_path) is True
    assert request_log.backfill_true_rating("nope", 4.0, db_path) is False
    assert rows(db_path)[0]["true_rating"] == 4.0


def test_log_schema_columns(db_path):
    request_log.init_db(db_path)
    cols = [r[1] for r in sqlite3.connect(db_path).execute("PRAGMA table_info(request_log)")]
    assert cols == ["id", "request_id", "timestamp", "endpoint", "user_id", "movie_id", "inputs_json", "prediction",
                    "output_json", "model_version", "fallback", "fallback_reason", "true_rating"]


def test_request_log_file_is_writable_by_other_users(tmp_path):
    db = tmp_path / "shared.sqlite"
    request_log.init_db(db)
    assert db.stat().st_mode & 0o666 == 0o666
