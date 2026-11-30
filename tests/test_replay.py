"""serving/replay.py against the in-process app (no network)."""
import sqlite3

from fastapi.testclient import TestClient

from serving import replay
from serving.app import StubPredictor, create_app


def test_replay_counts_latency_errors_and_backfills(tmp_path, monkeypatch):
    db = tmp_path / "log.sqlite"
    app = create_app(StubPredictor(), log_db_path=db)  # stub model: every answer is the global-mean fallback
    monkeypatch.setattr(replay.httpx, "Client", lambda timeout=None: TestClient(app))
    payloads = [{"user_id": 1, "movie_id": 10}, {"user_id": 2, "movie_id": 20},
                {"user_id": 3, "movie_id": 30, "overrides": {"age": 200}}]       # last one is a 422
    s = replay.replay(payloads, "http://testserver", labels=[4.0, 3.0, 5.0], recommend_users=2)
    assert s["requests"] == 3 and s["ok"] == 2 and s["errors"] == 1 and s["status_counts"] == {"200": 2, "422": 1}
    assert s["fallback_rate"] == 1.0
    assert s["request_ids"][2] is None and s["predict_latency_ms"]["p95"] >= s["predict_latency_ms"]["p50"] > 0
    assert s["recommend"]["requests"] == 2 and s["recommend"]["errors"] == 0
    assert replay.backfill(s["request_ids"], [4.0, 3.0, 5.0], db) == 2
    rows = sqlite3.connect(db).execute(
        "SELECT true_rating FROM request_log WHERE endpoint='predict' ORDER BY id").fetchall()
    assert rows == [(4.0,), (3.0,)]
