"""Send a batch of requests through a running API and report latency and errors.

Default batch: the clean control from monitoring/drift_injector.py (the second random half of the clean test file,
the first half being the Evidently reference). Run it against the container or a local uvicorn:

    python -m serving.replay --url http://localhost:8000 --n 2000
    python -m serving.replay --url http://localhost:8000 --n 2000 --backfill --out docs/clean_replay.json

`--backfill` writes each held-out rating into request_log.true_rating by request_id, which simulates labels arriving
late. It writes to the SQLite file directly, so run it where that file is reachable (data/request_log.sqlite on the host).
`replay()` is generic: it takes any list of /predict bodies, so the drift scenarios can reuse it.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Optional

import httpx
import numpy as np

from . import request_log

ROOT = Path(__file__).resolve().parents[1]


def _pct(ms: list, q: float) -> float:
    return round(float(np.percentile(ms, q)), 2) if ms else float("nan")


def replay(payloads: list, base_url: str, labels: Optional[list] = None, timeout: float = 10.0,
           recommend_users: int = 0) -> dict:
    """POST every payload to /predict, one at a time (the latency is per request, not under load).

    Returns a summary plus `request_ids` (aligned with payloads, None where the call failed) for backfilling.
    """
    base_url = base_url.rstrip("/")
    lat, status, request_ids, preds, fb = [], {}, [], [], 0
    with httpx.Client(timeout=timeout) as client:
        health = client.get(f"{base_url}/health").json()
        t_all = time.perf_counter()
        for body in payloads:
            t0 = time.perf_counter()
            try:
                r = client.post(f"{base_url}/predict", json=body)
                code = r.status_code
            except httpx.HTTPError as e:   # connection refused, timeout...
                code, r = type(e).__name__, None
            lat.append((time.perf_counter() - t0) * 1000)
            status[str(code)] = status.get(str(code), 0) + 1
            if r is not None and code == 200:
                j = r.json()
                request_ids.append(j["request_id"])
                preds.append(j["predicted_rating"])
                fb += int(j["fallback"])
            else:
                request_ids.append(None)
                preds.append(None)
        wall = time.perf_counter() - t_all

        rec_lat, rec_bad = [], 0
        for uid in list(dict.fromkeys(b["user_id"] for b in payloads))[:recommend_users]:
            t0 = time.perf_counter()
            r = client.get(f"{base_url}/recommend/{uid}", params={"n": 10})
            rec_lat.append((time.perf_counter() - t0) * 1000)
            rec_bad += int(r.status_code != 200)

    ok = status.get("200", 0)
    out = {
        "url": base_url, "health": health, "requests": len(payloads), "ok": ok,
        "errors": len(payloads) - ok, "status_counts": status, "fallback_rate": round(fb / ok, 4) if ok else None,
        "predict_latency_ms": {"p50": _pct(lat, 50), "p95": _pct(lat, 95), "p99": _pct(lat, 99),
                               "max": round(max(lat), 2) if lat else None},
        "throughput_rps": round(len(payloads) / wall, 1) if wall else None,
        "request_ids": request_ids,
    }
    if recommend_users:
        out["recommend"] = {"requests": len(rec_lat), "errors": rec_bad,
                            "latency_ms": {"p50": _pct(rec_lat, 50), "p95": _pct(rec_lat, 95), "p99": _pct(rec_lat, 99)}}
    if labels is not None:
        pairs = [(p, y) for p, y in zip(preds, labels) if p is not None]
        if pairs:
            p, y = np.array(pairs).T
            out["rmse_vs_labels"] = round(float(np.sqrt(np.mean((p - y) ** 2))), 4)
    return out


def backfill(request_ids: list, labels: list, db_path) -> int:
    n = 0
    for rid, y in zip(request_ids, labels):
        if rid is not None:
            n += int(request_log.backfill_true_rating(rid, float(y), db_path=db_path))
    return n


def clean_payloads(n: int, seed: int = 0):
    """(payloads, labels) for the clean control batch, built exactly as the drift injector builds it."""
    from monitoring import drift_injector as D
    from monitoring.data_io import build_feature_frame, load_side_info, load_split
    users, movies = load_side_info()
    train, test = load_split("train"), load_split("test")   # both hash-checked against the manifest
    _, batch = D.split_reference_and_batch(build_feature_frame(test, train, users, movies), seed=seed)
    sc = D.clean_batch(batch, n, seed=seed)
    return sc.payloads, [float(y) for y in sc.labels]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--n", type=int, default=2000, help="number of /predict requests")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--recommend-users", type=int, default=100, help="also time /recommend for this many users")
    ap.add_argument("--backfill", action="store_true", help="write the true ratings into the request log afterwards")
    ap.add_argument("--db", default=str(request_log.DEFAULT_DB_PATH))
    ap.add_argument("--out", help="write the summary JSON here")
    a = ap.parse_args()

    payloads, labels = clean_payloads(a.n, a.seed)
    summary = replay(payloads, a.url, labels, recommend_users=a.recommend_users)
    ids = summary.pop("request_ids")
    if a.backfill:
        summary["backfilled"] = backfill(ids, labels, a.db)
    text = json.dumps(summary, indent=2)
    print(text)
    if a.out:
        Path(a.out).write_text(text + "\n")


if __name__ == "__main__":
    main()
