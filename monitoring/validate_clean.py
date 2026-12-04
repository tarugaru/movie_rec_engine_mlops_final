"""Baseline validation: pass the CLEAN test data through the deployed API and validate it against the monitoring baseline.

The held-out test file is split into two random halves (drift_injector.split_reference_and_batch). A sample of half A
is scored through the API and becomes the Evidently reference plus the baseline RMSE. Half B is the clean data: it is
sent through the API in disjoint batches, each batch is read back from the request log (features, prediction, delayed
true rating) and checked by run_monitoring. Nothing is corrupted, so every check should stay quiet.

    python -m monitoring.validate_clean --reset                 # 4 batches of 2,000 requests (about 11,000 requests)
    python -m monitoring.validate_clean --reset --full          # ALL of half B in batches (about 51,000 requests)
    evidently ui --workspace monitoring/workspace_clean --port 8002   # clean-only dashboard

Outputs: docs/evidence/clean_validation.md and .json (the numbers), html reports under docs/evidence/clean_html/, and a
separate dashboard workspace (monitoring/workspace_clean) so the dashboard shows ONLY these clean batches.
Exit code 1 if any clean batch raises an alert (a false alarm).
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from . import drift_injector as D
from .evidently_wrapper import compute_baseline, run_monitoring
from .schema import PREDICTION_COL, TARGET_COL

ROOT = Path(__file__).resolve().parents[1]


def plan_batches(n_rows: int, batch_size: int, n_batches: int, full: bool, seed: int = 0) -> list:
    """Disjoint row-position batches over a random order of the rows. `full` covers every row (the last batch may be
    smaller); otherwise the first `n_batches` batches."""
    order = np.random.default_rng(seed).permutation(n_rows)
    chunks = [order[i:i + batch_size] for i in range(0, n_rows, batch_size)]
    return chunks if full else chunks[:n_batches]


def rmse(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def render_markdown(records: list, info: dict) -> str:
    lines = ["# Baseline validation: clean test data through the deployed API", "",
             f"Model served: `{info['model_version']}`. Reference: {info['ref_rows']:,} clean rows scored through the API "
             f"(baseline RMSE {info['baseline_rmse']:.4f}). Clean data validated: {info['n_requests']:,} requests in "
             f"{len(records)} disjoint batches from the other half of the held-out test file.", "",
             "| Batch | Requests | HTTP 200 / 422 | Largest feature PSI | Prediction PSI | RMSE (vs baseline) | Unseen ids | Alerts |",
             "|---|---|---|---|---|---|---|---|"]
    for r in records:
        rel = f" ({r['rmse_rel_change']:+.1%})" if r["rmse_rel_change"] is not None else ""
        rm = f"{r['rmse']:.4f}{rel}" if r["rmse"] is not None else "n/a"
        pp = f"{r['prediction_psi']:.4f}" if r["prediction_psi"] is not None else "n/a"
        lines.append(f"| {r['name']} | {r['n_sent']:,} | {r['http_200']:,} / {r['http_422']:,} | "
                     f"{r['max_psi']:.4f} ({r['max_psi_feature']}) | {pp} | {rm} | "
                     f"{r['unseen_id_rate']:.1%} | {', '.join(r['fired']) or 'none'} |")
    clean = sum(1 for r in records if not r["fired"])
    lines += ["", f"**{clean} of {len(records)} clean batches raised no alert.** Alert thresholds: PSI at least 0.2, "
              "RMSE more than 15% above baseline, unseen ids above 10%, HTTP 422 above 1%.", "",
              f"Largest PSI over all batches: {info['max_psi']:.4f} (alert level 0.2). "
              f"RMSE over all validated requests: {info['served_rmse']:.4f} (baseline {info['baseline_rmse']:.4f})."]
    if info.get("offline"):
        lines += ["", "Offline test RMSE from the single test evaluation (`artifacts/test_metrics.json`):"]
        lines += [f"- {name}: RMSE {m['rmse']:.4f}" for name, m in info["offline"].items()]
    return "\n".join(lines) + "\n"


def main() -> None:
    from serving import request_log
    from serving.replay import backfill, replay
    from .run_scenarios import _load_clean_frame, read_log_frame
    import httpx

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--db", default=str(request_log.DEFAULT_DB_PATH), help="request log SQLite file (host path)")
    ap.add_argument("--workspace", type=Path, default=ROOT / "monitoring" / "workspace_clean")
    ap.add_argument("--out", type=Path, default=ROOT / "docs" / "evidence")
    ap.add_argument("--batches", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=2000)
    ap.add_argument("--ref-rows", type=int, default=3000)
    ap.add_argument("--full", action="store_true", help="validate ALL of the clean half, not just --batches batches")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reset", action="store_true", help="delete the clean dashboard workspace first")
    ap.add_argument("--allow-stub", action="store_true")
    ap.add_argument("--synthetic", action="store_true", help="synthetic data (for tests against a matching test API)")
    a = ap.parse_args()

    health = httpx.get(f"{a.url.rstrip('/')}/health", timeout=10).json()
    print("API health:", health)
    if not health.get("model_loaded") and not a.allow_stub:
        sys.exit("The API has no model loaded. Fix /health first, or pass --allow-stub.")
    if a.reset and a.workspace.exists():
        shutil.rmtree(a.workspace)
    (a.out / "clean_html").mkdir(parents=True, exist_ok=True)

    ref_half, batch_half = D.split_reference_and_batch(_load_clean_frame(a.synthetic), seed=a.seed)
    ref = ref_half.sample(min(a.ref_rows, len(ref_half)), random_state=a.seed).reset_index(drop=True)
    print(f"Scoring {len(ref):,} reference rows through the API...")
    ref_run = replay(D.to_payloads(ref), a.url)
    if ref_run["ok"] != len(ref):
        sys.exit(f"Reference rows must all succeed, got {ref_run['status_counts']}")
    backfill(ref_run["request_ids"], list(ref[TARGET_COL]), a.db)
    ref_frame = read_log_frame(a.db, ref_run["request_ids"])
    if len(ref_frame) < len(ref):
        sys.exit(f"The request log at {a.db} has {len(ref_frame)} of {len(ref)} reference rows.")
    baseline = compute_baseline(ref_frame)
    print(f"Baseline RMSE on the reference: {baseline['rmse']:.4f}")

    plan = plan_batches(len(batch_half), a.batch_size, a.batches, a.full, a.seed)
    start = datetime.now() - timedelta(hours=len(plan))
    records, y_true, y_pred = [], [], []
    print(f"\n{'batch':16s} {'200/422':>13s}  {'max PSI':>8s}  {'RMSE':>7s}  fired")
    for k, idx in enumerate(plan):
        frame = batch_half.iloc[idx].reset_index(drop=True)
        run = replay(D.to_payloads(frame), a.url)
        sc = run["status_counts"]
        http_200, http_422 = sc.get("200", 0), sc.get("422", 0)
        backfill(run["request_ids"], list(frame[TARGET_COL]), a.db)
        log = read_log_frame(a.db, run["request_ids"])
        if len(log) < 0.95 * http_200:
            sys.exit(f"batch {k + 1}: the API accepted {http_200} requests but the log has {len(log)}.")
        name = f"clean batch {k + 1}"
        res = run_monitoring(ref_frame, log, label=name, baseline=baseline, workspace=str(a.workspace),
                             timestamp=start + timedelta(hours=k),
                             report_path=str(a.out / "clean_html" / f"clean_batch_{k + 1}.html"),
                             http_422_rate=http_422 / len(frame))
        feats = {c: v for c, v in res.psi.items() if c != PREDICTION_COL}
        top = max(feats.items(), key=lambda kv: kv[1]) if feats else ("n/a", float("nan"))
        lab = log.dropna(subset=[TARGET_COL, PREDICTION_COL])
        y_true += list(lab[TARGET_COL])
        y_pred += list(lab[PREDICTION_COL])
        records.append({"name": name, "n_sent": len(frame), "http_200": http_200, "http_422": http_422,
                        "max_psi": float(top[1]), "max_psi_feature": top[0],
                        "prediction_psi": res.psi.get(PREDICTION_COL), "rmse": res.metrics.get("rmse"),
                        "rmse_rel_change": res.metrics.get("rmse_rel_change"),
                        "unseen_id_rate": res.metrics.get("unseen_id_rate", 0.0) or 0.0, "fired": sorted(res.fired)})
        print(f"{name:16s} {http_200:6d}/{http_422:<6d}  {top[1]:8.4f}  {records[-1]['rmse'] or float('nan'):7.4f}  "
              f"{records[-1]['fired'] or 'none'}")

    offline = {}
    try:
        offline = json.loads((ROOT / "artifacts" / "test_metrics.json").read_text())["rating"]
    except (OSError, KeyError, ValueError):
        pass
    info = {"model_version": health.get("model_version"), "ref_rows": len(ref), "baseline_rmse": baseline["rmse"],
            "n_requests": sum(r["n_sent"] for r in records), "max_psi": max(r["max_psi"] for r in records),
            "served_rmse": rmse(y_true, y_pred), "offline": offline}
    (a.out / "clean_validation.json").write_text(json.dumps({"info": info, "records": records}, indent=2))
    (a.out / "clean_validation.md").write_text(render_markdown(records, info))
    false_alarms = [r["name"] for r in records if r["fired"]]
    print(f"\n{len(records) - len(false_alarms)} of {len(records)} clean batches raised no alert."
          + (f" FALSE ALARMS: {false_alarms}" if false_alarms else ""))
    print(f"Numbers: {a.out}/clean_validation.md   Dashboard: evidently ui --workspace {a.workspace} --port 8002")
    sys.exit(1 if false_alarms else 0)


if __name__ == "__main__":
    main()
