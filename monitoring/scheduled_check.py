"""Scheduled monitoring: the logic behind the `monitoring_pipeline` Airflow DAG, usable from the command line too.

Three steps, each a function the DAG wraps in a task:
  build_reference     once (skipped if it already exists): score a clean sample of the test file through the API,
                      backfill its labels, and save the logged rows as the Evidently reference plus its baseline RMSE.
  backfill_missing_labels   simulated delayed labels: requests whose true_rating is still NULL get the real rating
                      from the held-out test file when that (user, movie) pair is in it. This is the "production
                      validation" use of the test file; it is read through data_io.load_split, which hash-checks it.
  run_check           monitor the logged requests of the last `window_hours` against the reference, log the run to
                      the Evidently dashboard, and report which alerts fired. Few-user windows skip user-level drift
                      (min_users) because those features then just reflect who happened to be active.

The reference describes the model that produced it. After a new model is registered, rebuild it with --rebuild.

    python -m monitoring.scheduled_check build-reference --url http://localhost:8000
    python -m monitoring.scheduled_check check --window-hours 24

State lives in data/monitoring/ (gitignored, mounted into Airflow); the dashboard workspace is monitoring/workspace.
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import pandas as pd

from . import thresholds as T
from .evidently_wrapper import compute_baseline, run_monitoring
from .schema import TARGET_COL

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB = Path(os.environ.get("MOVIE_REC_LOG_DB", ROOT / "data" / "request_log.sqlite"))
STATE_DIR = ROOT / "data" / "monitoring"
WORKSPACE = ROOT / "monitoring" / "workspace"
MIN_USERS = 300

LOG_COLUMNS = ["request_id", "timestamp", "inputs_json", "prediction", "model_version", "fallback",
               "fallback_reason", "true_rating"]


# ----------------------------------------------------------------------------------------------- the request log
def _frame(rows: list) -> pd.DataFrame:
    """Log rows -> one frame: features flattened out of `inputs_json`, plus prediction, fallback_reason, true_rating..."""
    df = pd.DataFrame(rows, columns=LOG_COLUMNS)
    if df.empty:
        return df
    feats = pd.json_normalize(df["inputs_json"].map(json.loads).tolist())
    return pd.concat([feats, df.drop(columns=["inputs_json"])], axis=1)


def _query(db_path, where: str, params: list) -> pd.DataFrame:
    sql = f"SELECT {', '.join(LOG_COLUMNS)} FROM request_log WHERE {where} ORDER BY id"
    with closing(sqlite3.connect(str(db_path), timeout=30)) as conn:
        return _frame(conn.execute(sql, params).fetchall())


def read_log_since(db_path, since_iso: str, until_iso: Optional[str] = None) -> pd.DataFrame:
    """/predict rows logged after `since_iso` (and up to `until_iso`). Timestamps are UTC ISO strings."""
    where, params = "endpoint = 'predict' AND timestamp > ?", [since_iso]
    if until_iso:
        where += " AND timestamp <= ?"
        params.append(until_iso)
    return _query(db_path, where, params)


def read_log_by_ids(db_path, request_ids: list, chunk: int = 500) -> pd.DataFrame:
    parts = []
    for i in range(0, len(request_ids), chunk):
        ids = request_ids[i:i + chunk]
        parts.append(_query(db_path, f"request_id IN ({','.join('?' * len(ids))})", ids))
    parts = [p for p in parts if not p.empty]
    return pd.concat(parts, ignore_index=True) if parts else _frame([])


# --------------------------------------------------------------------------------------------- delayed labels
def load_true_ratings() -> dict:
    """{(user_id, movie_id): rating} from the held-out test file (hash-checked against the split manifest)."""
    from .data_io import load_split
    t = load_split("test")
    return {(int(u), int(m)): float(r) for u, m, r in zip(t.user_id, t.movie_id, t.rating)}


def backfill_missing_labels(db_path, ratings: dict) -> int:
    """Fill true_rating for logged /predict requests that have none and whose (user, movie) pair has a real rating.
    Never overwrites a label that is already there. Returns the number of rows updated."""
    with closing(sqlite3.connect(str(db_path), timeout=30)) as conn, conn:
        rows = conn.execute("SELECT request_id, user_id, movie_id FROM request_log "
                            "WHERE endpoint = 'predict' AND true_rating IS NULL").fetchall()
        updates = [(ratings[(u, m)], rid) for rid, u, m in rows if (u, m) in ratings]
        conn.executemany("UPDATE request_log SET true_rating = ? WHERE request_id = ?", updates)
    return len(updates)


# ------------------------------------------------------------------------------------------------- the reference
def reference_paths(state_dir: Path = STATE_DIR) -> tuple:
    return Path(state_dir) / "reference.csv", Path(state_dir) / "baseline.json"


def _clean_test_frame() -> pd.DataFrame:
    from .data_io import build_feature_frame, load_side_info, load_split
    users, movies = load_side_info()
    train, test = load_split("train"), load_split("test")
    return build_feature_frame(test, train, users, movies)


def build_reference(url: str, db_path=DEFAULT_DB, state_dir: Path = STATE_DIR, n: int = 3000, seed: int = 0,
                    force: bool = False, clean_frame: Optional[pd.DataFrame] = None) -> dict:
    """Score a clean sample of the test file through the API and save what the API logged as the reference.
    Idempotent: returns the saved baseline if it already exists (unless force=True)."""
    import httpx
    from . import drift_injector as D

    ref_path, base_path = reference_paths(state_dir)
    if ref_path.exists() and base_path.exists() and not force:
        return json.loads(base_path.read_text())
    health = httpx.get(f"{url.rstrip('/')}/health", timeout=10).json()
    if not health.get("model_loaded"):
        raise RuntimeError(f"the API has no model loaded ({health}); a reference built now would describe the stub")
    clean = _clean_test_frame() if clean_frame is None else clean_frame
    ref_half, _ = D.split_reference_and_batch(clean, seed=seed)
    ref = ref_half.sample(min(n, len(ref_half)), random_state=seed).reset_index(drop=True)

    ids = []
    with httpx.Client(base_url=url.rstrip("/"), timeout=10) as client:
        for payload in D.to_payloads(ref):
            r = client.post("/predict", json=payload)
            r.raise_for_status()
            ids.append(r.json()["request_id"])
    with closing(sqlite3.connect(str(db_path), timeout=30)) as conn, conn:
        conn.executemany("UPDATE request_log SET true_rating = ? WHERE request_id = ?",
                         list(zip(ref[TARGET_COL].astype(float), ids)))
    frame = read_log_by_ids(db_path, ids)
    if len(frame) < len(ref):
        raise RuntimeError(f"the request log at {db_path} has {len(frame)} of the {len(ref)} reference rows; "
                           "is that the file the API writes?")
    Path(state_dir).mkdir(parents=True, exist_ok=True)
    frame.to_csv(ref_path, index=False)
    baseline = {**compute_baseline(frame), "rows": len(frame), "model_version": health["model_version"],
                "built_at": datetime.now(timezone.utc).isoformat(), "reference_until": str(frame["timestamp"].max())}
    base_path.write_text(json.dumps(baseline, indent=2))
    return baseline


# ----------------------------------------------------------------------------------------------- the check itself
def run_check(db_path=DEFAULT_DB, state_dir: Path = STATE_DIR, workspace: Optional[Path] = WORKSPACE,
              window_hours: float = 24.0, now: Optional[datetime] = None, ratings: Optional[dict] = None,
              min_users: Optional[int] = MIN_USERS) -> dict:
    """Backfill labels, monitor the last `window_hours` of logged requests, and return a summary dict.
    status: "ok" (nothing fired), "alert" (something fired), "skipped" (too few requests to judge)."""
    ref_path, base_path = reference_paths(state_dir)
    if not (ref_path.exists() and base_path.exists()):
        raise FileNotFoundError(f"no reference in {state_dir}; run build_reference first")
    reference = pd.read_csv(ref_path)
    baseline = json.loads(base_path.read_text())

    backfilled = backfill_missing_labels(db_path, load_true_ratings() if ratings is None else ratings)
    end = now or datetime.now(timezone.utc)
    end = end if end.tzinfo else end.replace(tzinfo=timezone.utc)
    start = max(end - timedelta(hours=window_hours), datetime.fromisoformat(baseline["reference_until"]))
    frame = read_log_since(db_path, start.isoformat(), end.isoformat())
    out = {"window_start": start.isoformat(), "window_end": end.isoformat(), "rows": len(frame),
           "backfilled": backfilled, "reference_model_version": baseline.get("model_version")}
    if len(frame) < T.Thresholds().min_rows:
        return {**out, "status": "skipped", "fired": [], "notices": [], "metrics": {},
                "message": f"only {len(frame)} requests in the window; nothing to judge"}

    report = Path(state_dir) / "reports" / f"{end:%Y%m%dT%H%M}.html"
    res = run_monitoring(reference, frame, label=f"scheduled {end:%Y-%m-%d %H:%M}", baseline=baseline,
                         workspace=str(workspace) if workspace else None, timestamp=end.replace(tzinfo=None),
                         report_path=str(report), min_users=min_users)
    versions = sorted(set(frame["model_version"].dropna())) if "model_version" in frame else []
    return {**out, "status": "alert" if res.fired else "ok", "fired": sorted(res.fired),
            "notices": [{"signal": a.signal, "severity": a.severity, "message": a.message} for a in res.alerts],
            "metrics": {k: v for k, v in res.metrics.items() if isinstance(v, (int, float))},
            "model_versions_in_window": versions,
            "reference_matches_model": versions == [baseline.get("model_version")] if versions else None,
            "report": str(report)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default=str(DEFAULT_DB))
    ap.add_argument("--state-dir", type=Path, default=STATE_DIR)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build-reference")
    b.add_argument("--url", default="http://localhost:8000")
    b.add_argument("--n", type=int, default=3000)
    b.add_argument("--rebuild", action="store_true")
    sub.add_parser("backfill")
    c = sub.add_parser("check")
    c.add_argument("--window-hours", type=float, default=24.0)
    c.add_argument("--workspace", type=Path, default=WORKSPACE)
    a = ap.parse_args()

    if a.cmd == "build-reference":
        print(json.dumps(build_reference(a.url, a.db, a.state_dir, n=a.n, force=a.rebuild), indent=2))
    elif a.cmd == "backfill":
        print(json.dumps({"backfilled": backfill_missing_labels(a.db, load_true_ratings())}))
    else:
        result = run_check(a.db, a.state_dir, a.workspace, a.window_hours)
        print(json.dumps(result, indent=2))
        sys.exit(1 if result["status"] == "alert" else 0)


if __name__ == "__main__":
    main()
