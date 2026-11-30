"""SQLite request log: one row per served /predict or /recommend call.

`true_rating` is NULL at request time and backfilled later by `backfill_true_rating` (simulated delayed labels).
The monitoring code (Evidently) reads this table, so the columns are part of the interface in docs/api_contract.md.
"""
import json
import os
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB_PATH = Path(os.environ.get("MOVIE_REC_LOG_DB", ROOT / "data" / "request_log.sqlite"))

SCHEMA = """
CREATE TABLE IF NOT EXISTS request_log (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    request_id     TEXT    NOT NULL UNIQUE,
    timestamp      TEXT    NOT NULL,              -- UTC, ISO 8601
    endpoint       TEXT    NOT NULL CHECK (endpoint IN ('predict', 'recommend')),
    user_id        INTEGER NOT NULL,
    movie_id       INTEGER,                       -- NULL for recommend
    inputs_json    TEXT    NOT NULL,              -- features the model saw (lookups + overrides applied)
    prediction     REAL,                          -- predicted rating (predict); NULL for recommend
    output_json    TEXT,                          -- recommend: the returned list; NULL for predict
    model_version  TEXT    NOT NULL,
    fallback       INTEGER NOT NULL CHECK (fallback IN (0, 1)),
    fallback_reason TEXT,
    true_rating    REAL                           -- NULL until backfilled
);
CREATE INDEX IF NOT EXISTS idx_request_log_timestamp ON request_log (timestamp);
CREATE INDEX IF NOT EXISTS idx_request_log_unlabelled ON request_log (true_rating) WHERE true_rating IS NULL;
"""


def _connect(db_path) -> sqlite3.Connection:
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path, timeout=10)
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


def init_db(db_path=DEFAULT_DB_PATH) -> None:
    with closing(_connect(db_path)) as conn, conn:
        conn.executescript(SCHEMA)
    # The API container runs as root and the log sits in the host-mounted data/ folder. SQLite creates the file 0644
    # (a umask cannot widen that), which would stop the host user and the Airflow containers from backfilling
    # true_rating. SQLite gives the -wal/-shm files the same mode as the main file.
    try:
        os.chmod(db_path, 0o666)
    except OSError:
        pass  # not our file (e.g. read-only mount): leave it alone


def log_request(*, request_id: str, endpoint: str, user_id: int, movie_id: Optional[int], inputs: dict,
                prediction: Optional[float], output: Optional[list], model_version: str, fallback: bool,
                fallback_reason: Optional[str], db_path=DEFAULT_DB_PATH) -> None:
    row = (request_id, datetime.now(timezone.utc).isoformat(), endpoint, user_id, movie_id,
           json.dumps(inputs, sort_keys=True), prediction,
           None if output is None else json.dumps(output), model_version, int(fallback), fallback_reason)
    with closing(_connect(db_path)) as conn, conn:
        conn.execute(
            "INSERT INTO request_log (request_id, timestamp, endpoint, user_id, movie_id, inputs_json, prediction,"
            " output_json, model_version, fallback, fallback_reason) VALUES (?,?,?,?,?,?,?,?,?,?,?)", row)


def backfill_true_rating(request_id: str, true_rating: float, db_path=DEFAULT_DB_PATH) -> bool:
    """Set true_rating for one logged request. Returns False if the request_id is unknown."""
    with closing(_connect(db_path)) as conn, conn:
        cur = conn.execute("UPDATE request_log SET true_rating = ? WHERE request_id = ?", (true_rating, request_id))
        return cur.rowcount == 1
