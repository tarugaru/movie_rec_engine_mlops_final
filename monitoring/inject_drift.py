"""Send ONE corrupted batch through the live API, for demonstrating the scheduled monitoring DAG.

The scheduled check judges ALL traffic logged since its reference was built. Run the whole scenario suite first and the
corruptions dilute each other (unseen ids fall under 10%, RMSE barely moves). One dominant bad batch makes the alert
unambiguous:

    python -m monitoring.inject_drift unseen_ids --n 1500      # then trigger `monitoring_pipeline` in Airflow
    python -m monitoring.inject_drift demographic_drift
    python -m monitoring.inject_drift concept_drift_noise

Do it AFTER the DAG has built its reference (its first run); only traffic logged after that counts. Concept-drift
labels are backfilled here, because the DAG's own backfill only fills labels that are still missing.
Schema and out-of-range scenarios are rejected by the API (HTTP 422) and never reach the log, so they cannot be
demonstrated this way; run_scenarios shows them.
"""
from __future__ import annotations

import argparse
import sys

from . import drift_injector as D

DEMO_SCENARIOS = ["unseen_ids", "demographic_drift", "genre_skew", "concept_drift_flip_genre",
                  "concept_drift_noise", "swapped_columns"]


def main() -> None:
    from serving import request_log
    from serving.replay import backfill, replay
    from .run_scenarios import _load_clean_frame

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scenario", choices=DEMO_SCENARIOS)
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--db", default=str(request_log.DEFAULT_DB_PATH), help="request log SQLite file (host path)")
    ap.add_argument("--n", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--synthetic", action="store_true", help="synthetic data (for tests against a matching test API)")
    a = ap.parse_args()

    _, batch = D.split_reference_and_batch(_load_clean_frame(a.synthetic), seed=a.seed)
    scenario = D.build_scenarios(batch, n=a.n, seed=a.seed)[a.scenario]
    run = replay(scenario.payloads, a.url)
    if run["ok"] == 0:
        sys.exit(f"The API accepted nothing: {run['status_counts']}")
    backfilled = backfill(run["request_ids"], list(scenario.labels), a.db)
    print(f"{a.scenario}: sent {len(scenario.payloads)}, accepted {run['ok']}, "
          f"fallback rate {run['fallback_rate']}, labels backfilled {backfilled}")
    print("Now trigger `monitoring_pipeline` in Airflow; `check` should go red.")


if __name__ == "__main__":
    main()
