"""Fill the monitoring dashboard from the real test split WITHOUT the API, to see the dashboard and sanity-check alerts.

The deployed model is not involved: predictions come from a transparent stand-in (the mean of the user's and the
movie's training-set averages). So prediction drift and RMSE here describe the stand-in, NOT the production model.
The real evidence (API replay, request log, production model) comes from monitoring/run_scenarios.py in Week 3-4.

    python -m monitoring.offline_demo --reset          # real data (needs data/ and ml-1m/)
    python -m monitoring.offline_demo --synthetic      # no dataset needed
    evidently ui --workspace monitoring/workspace      # then open http://localhost:8000
"""
from __future__ import annotations

import argparse
import shutil
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from . import drift_injector as D
from .evidently_wrapper import compute_baseline, run_monitoring
from .schema import PREDICTION_COL, TARGET_COL

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WORKSPACE = ROOT / "monitoring" / "workspace"
# order of the demo timeline: clean batches between corrupted ones so the dashboard shows alerts rising AND clearing
TIMELINE = ["clean", "demographic_drift", "genre_skew", "clean", "concept_drift_flip_genre", "concept_drift_noise",
            "clean", "unseen_ids", "out_of_range", "swapped_columns", "schema_rename_column", "schema_drop_column",
            "schema_dtype_change", "schema_extra_column", "clean"]


def standin_prediction(frame):
    return np.clip(0.5 * frame["user_mean_rating"] + 0.5 * frame["item_mean_rating"], 1.0, 5.0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--workspace", type=Path, default=DEFAULT_WORKSPACE)
    ap.add_argument("--n", type=int, default=2000, help="rows per scenario batch")
    ap.add_argument("--reset", action="store_true", help="delete the workspace first (removes earlier runs)")
    args = ap.parse_args()

    if args.reset and args.workspace.exists():
        shutil.rmtree(args.workspace)

    if args.synthetic:
        from .data_io import build_feature_frame
        from .synthetic import make_raw, per_user_split
        users, movies, ratings = make_raw(n_users=400, per_user=120)
        tr, _, te = per_user_split(ratings)
    else:
        from .data_io import build_feature_frame, load_side_info, load_split
        users, movies = load_side_info()
        tr, te = load_split("train"), load_split("test")        # both hash-checked against the manifest
    clean = build_feature_frame(te, tr, users, movies)
    clean[PREDICTION_COL] = standin_prediction(clean)

    ref, batch = D.split_reference_and_batch(clean, seed=0)
    baseline = compute_baseline(ref)
    scenarios = D.build_scenarios(batch, n=args.n, seed=0)
    for s in scenarios.values():        # scenario frames came from `batch`; keep the stand-in in step with the features
        if PREDICTION_COL in s.frame and s.name not in ("concept_drift_flip_genre", "concept_drift_noise"):
            s.frame[PREDICTION_COL] = standin_prediction(s.frame) if "user_mean_rating" in s.frame else s.frame[PREDICTION_COL]
    known_users, known_movies = set(tr.user_id), set(tr.movie_id)

    t0 = datetime(2026, 11, 29, 9, 0)
    print(f"{'batch':28s} {'expected':45s} fired")
    for i, name in enumerate(TIMELINE):
        s = scenarios[name]
        res = run_monitoring(ref, s.frame, label=name, baseline=baseline, known_users=known_users,
                             known_movies=known_movies, workspace=str(args.workspace),
                             timestamp=t0 + timedelta(hours=6 * i))
        expected = sorted(set(s.expected) - {"http_422", "prediction_drift", "ndcg_drop"})
        print(f"{name:28s} {str(expected):45s} {sorted(res.fired)}")
    print(f"\nDone. Open the dashboard with:\n  evidently ui --workspace {args.workspace}\n  http://localhost:8000")


if __name__ == "__main__":
    main()
