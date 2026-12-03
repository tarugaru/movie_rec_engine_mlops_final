"""Run every drift scenario through the LIVE API and check the monitor catches it (Weeks 3-4 evidence).

For each batch: send the /predict bodies with serving.replay.replay, backfill the true ratings into the request log,
read the batch back from the log (the features, prediction and fallback reason exactly as the API logged them), run
monitoring.evidently_wrapper.run_monitoring, and log the run to the Evidently dashboard. The clean reference half of
the test file is scored through the API first, so the reference and every batch share one vocabulary.

    python -m monitoring.run_scenarios --reset               # needs the API up with a model (see /health)
    evidently ui --workspace monitoring/workspace --port 8001

Outputs (default docs/evidence/): summary.md, summary.json, html/<scenario>.html. Exit code 1 if any scenario fails.

Two layers catch corrupted data, and the table shows both:
  * the API's strict validation answers HTTP 422 (out-of-range values, schema changes). Rejected requests are not
    logged, so the replay counts them and passes the rate to the monitor as the `http_422` alert;
  * the monitor reads what the API accepted and flags drift, unseen ids, RMSE rise, ...
When (almost) nothing is accepted, e.g. a renamed column that every request fails on, the monitor inspects the batch
as sent so the schema check still runs.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sqlite3
import sys
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path

import httpx
import pandas as pd

from . import drift_injector as D
from . import thresholds as T
from .evidently_wrapper import compute_baseline, run_monitoring
from .offline_demo import TIMELINE
from .schema import PREDICTION_COL, TARGET_COL

ROOT = Path(__file__).resolve().parents[1]

# What MUST fire for each scenario to count as caught. Other alerts may fire too (they are listed as "also fired").
# Feature drift (demographics, genres, swapped columns) is monitored on the logged inputs; the served MF model uses
# only user and movie ids, so those scenarios are not required to move the predictions.
MUST_FIRE = {
    "clean": [],
    "demographic_drift": [T.DATA_DRIFT],
    "genre_skew": [T.DATA_DRIFT],
    "concept_drift_flip_genre": [T.RMSE_RISE],
    "concept_drift_noise": [T.RMSE_RISE],
    "unseen_ids": [T.UNSEEN_IDS],
    "out_of_range": [T.HTTP_422],
    "swapped_columns": [T.DATA_DRIFT],
    "schema_rename_column": [T.HTTP_422, T.SCHEMA_MISMATCH],
    "schema_drop_column": [T.HTTP_422, T.SCHEMA_MISMATCH],
    "schema_dtype_change": [T.HTTP_422, T.SCHEMA_MISMATCH],
    "schema_extra_column": [T.HTTP_422, T.SCHEMA_MISMATCH],
}
# What must NOT fire. Concept drift changes labels only, so it must not look like input drift; the clean batch
# must raise nothing at all.
MUST_NOT_FIRE = {"concept_drift_flip_genre": [T.DATA_DRIFT], "concept_drift_noise": [T.DATA_DRIFT]}

LOG_COLUMNS = ["request_id", "timestamp", "inputs_json", "prediction", "model_version", "fallback",
               "fallback_reason", "true_rating"]


def read_log_frame(db_path, request_ids, chunk: int = 500) -> pd.DataFrame:
    """The logged rows for these request ids as one frame: the features from `inputs_json` (flattened), plus
    prediction, fallback_reason, true_rating, model_version, request_id and timestamp."""
    ids = [r for r in request_ids if r]
    rows = []
    with closing(sqlite3.connect(str(db_path), timeout=10)) as conn:
        for i in range(0, len(ids), chunk):
            part = ids[i:i + chunk]
            q = (f"SELECT {', '.join(LOG_COLUMNS)} FROM request_log "
                 f"WHERE request_id IN ({','.join('?' * len(part))})")
            rows += conn.execute(q, part).fetchall()
    df = pd.DataFrame(rows, columns=LOG_COLUMNS)
    if df.empty:
        return df
    feats = pd.json_normalize(df["inputs_json"].map(json.loads).tolist())
    return pd.concat([feats, df.drop(columns=["inputs_json"])], axis=1)


def judge(name: str, fired: set) -> dict:
    """Pass/fail for one scenario against MUST_FIRE / MUST_NOT_FIRE."""
    must = set(MUST_FIRE.get(name, []))
    forbidden_set = set(T.ALERT_SIGNALS) if name == "clean" else set(MUST_NOT_FIRE.get(name, []))
    missing, forbidden = sorted(must - fired), sorted(forbidden_set & fired)
    return {"passed": not missing and not forbidden, "missing": missing, "forbidden": forbidden,
            "also_fired": sorted(fired - must - forbidden_set)}


def render_markdown(records: list, health: dict, n_ref: int) -> str:
    lines = [f"# Drift scenario results (live API)", "",
             f"Model served: `{health.get('model_version')}` (model_loaded={health.get('model_loaded')}). "
             f"Reference: {n_ref} clean rows scored through the API. Thresholds: PSI alert 0.2, RMSE +15%, "
             "unseen ids 10%, HTTP 422 1%.", "",
             "| Batch | Sent | HTTP 200 / 422 | Monitored | Must fire | Fired | Result |", "|---|---|---|---|---|---|---|"]
    for r in records:
        must = ", ".join(MUST_FIRE.get(r["name"], [])) or "nothing"
        fired = ", ".join(r["fired"]) or "nothing"
        result = "PASS" if r["passed"] else "FAIL"
        if r["also_fired"]:
            fired += f" (also: {', '.join(r['also_fired'])})"
        if not r["passed"]:
            result += f" (missing: {', '.join(r['missing']) or '-'}; forbidden: {', '.join(r['forbidden']) or '-'})"
        lines.append(f"| {r['name']} | {r['n_sent']} | {r['http_200']} / {r['http_422']} | {r['mode']} | {must} "
                     f"| {fired} | {result} |")
    passed = sum(r["passed"] for r in records)
    lines += ["", f"**{passed} of {len(records)} batches behaved as expected.**"]
    return "\n".join(lines) + "\n"


def _load_clean_frame(synthetic: bool):
    from .data_io import build_feature_frame
    if synthetic:
        from .synthetic import make_raw, per_user_split
        users, movies, ratings = make_raw(n_users=400, per_user=120)
        tr, _, te = per_user_split(ratings)
    else:
        from .data_io import load_side_info, load_split
        users, movies = load_side_info()
        tr, te = load_split("train"), load_split("test")        # both hash-checked against the manifest
    return build_feature_frame(te, tr, users, movies)


def main() -> None:
    from serving import request_log
    from serving.replay import backfill, replay

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--db", default=str(request_log.DEFAULT_DB_PATH), help="request log SQLite file (host path)")
    ap.add_argument("--workspace", type=Path, default=ROOT / "monitoring" / "workspace")
    ap.add_argument("--out", type=Path, default=ROOT / "docs" / "evidence")
    ap.add_argument("--n", type=int, default=2000, help="requests per scenario batch")
    ap.add_argument("--ref-rows", type=int, default=3000, help="clean rows scored as the Evidently reference")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reset", action="store_true", help="delete the dashboard workspace first")
    ap.add_argument("--allow-stub", action="store_true", help="run even if the API reports model_loaded=false")
    ap.add_argument("--synthetic", action="store_true", help="synthetic data (for tests against a matching test API)")
    a = ap.parse_args()

    health = httpx.get(f"{a.url.rstrip('/')}/health", timeout=10).json()
    print("API health:", health)
    if not health.get("model_loaded") and not a.allow_stub:
        sys.exit("The API has no model loaded (every answer would be the global mean). "
                 "Fix /health first, or pass --allow-stub to run anyway.")
    if a.reset and a.workspace.exists():
        shutil.rmtree(a.workspace)
    (a.out / "html").mkdir(parents=True, exist_ok=True)

    clean = _load_clean_frame(a.synthetic)
    ref_half, batch = D.split_reference_and_batch(clean, seed=a.seed)
    ref = ref_half.sample(min(a.ref_rows, len(ref_half)), random_state=a.seed).reset_index(drop=True)

    print(f"Scoring {len(ref)} reference rows through the API...")
    ref_run = replay(D.to_payloads(ref), a.url)
    if ref_run["ok"] != len(ref):
        sys.exit(f"Reference rows must all succeed, got {ref_run['status_counts']}")
    backfill(ref_run["request_ids"], list(ref[TARGET_COL]), a.db)
    ref_frame = read_log_frame(a.db, ref_run["request_ids"])
    if len(ref_frame) < len(ref):
        sys.exit(f"The request log at {a.db} has {len(ref_frame)} of {len(ref)} reference rows. Is --db the file "
                 "the API writes (data/request_log.sqlite)? Restarting the api container can flush a stale view.")
    baseline = compute_baseline(ref_frame)
    print("Baseline RMSE on the reference:", round(baseline["rmse"], 4))

    scenarios = D.build_scenarios(batch, n=a.n, seed=a.seed)
    th = T.Thresholds()
    start = datetime.now() - timedelta(hours=6 * len(TIMELINE))
    records = []
    print(f"\n{'batch':26s} {'200/422':>11s}  {'monitored':9s} fired")
    for i, name in enumerate(TIMELINE):
        s = scenarios[name]
        run = replay(s.payloads, a.url)
        sc = run["status_counts"]
        http_200, http_422 = sc.get("200", 0), sc.get("422", 0)
        other = {k: v for k, v in sc.items() if k not in ("200", "422")}
        if other:
            print(f"  WARNING {name}: unexpected responses {other}")
        backfill(run["request_ids"], list(s.labels), a.db)
        log = read_log_frame(a.db, run["request_ids"])
        if len(log) < 0.95 * http_200:
            sys.exit(f"{name}: the API accepted {http_200} requests but the log at {a.db} has {len(log)}.")
        mode, frame = ("served", log) if len(log) >= th.min_rows else ("sent", s.frame)
        res = run_monitoring(ref_frame, frame, label=name, baseline=baseline, workspace=str(a.workspace),
                             timestamp=start + timedelta(hours=6 * i), report_path=str(a.out / "html" / f"{name}.html"),
                             http_422_rate=http_422 / len(s.payloads))
        verdict = judge(name, res.fired)
        psi = {c: round(v, 3) for c, v in sorted(res.psi.items(), key=lambda kv: -kv[1])
               if c != PREDICTION_COL}
        rec = {"name": name, "n_sent": len(s.payloads), "http_200": http_200, "http_422": http_422, "other": other,
               "mode": mode, "fired": sorted(res.fired), "alerts": [al.message for al in res.alerts],
               "top_psi": dict(list(psi.items())[:3]), "prediction_psi": res.psi.get(PREDICTION_COL),
               "rmse": res.metrics.get("rmse"), "rmse_rel_change": res.metrics.get("rmse_rel_change"),
               "unseen_id_rate": res.metrics.get("unseen_id_rate"), **verdict}
        records.append(rec)
        print(f"{name:26s} {http_200:5d}/{http_422:<5d}  {mode:9s} {rec['fired']}  "
              f"{'PASS' if rec['passed'] else 'FAIL ' + str(verdict)}")

    (a.out / "summary.json").write_text(json.dumps({"health": health, "baseline": baseline, "records": records}, indent=2))
    (a.out / "summary.md").write_text(render_markdown(records, health, len(ref)))
    failed = [r["name"] for r in records if not r["passed"]]
    print(f"\n{len(records) - len(failed)} of {len(records)} batches behaved as expected."
          + (f" FAILED: {failed}" if failed else ""))
    print(f"Evidence: {a.out}/summary.md   Dashboard: evidently ui --workspace {a.workspace} --port 8001")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
