"""Measure NATURAL drift (PSI) so alert thresholds can sit above normal noise.

Three comparisons, none of which involve a corrupted batch:
  split_half   random halves of the clean test file (the Evidently reference vs clean-batch design). Repeated.
  month_to_month  consecutive calendar months of train+val ratings (realistic natural drift over time).
  split_pairs  train vs val, and train vs test (the test file is only hash-checked and read, never trained on).

Run:   python -m monitoring.noise_floor            # real data (needs data/ and ml-1m/)
       python -m monitoring.noise_floor --synthetic  # smoke test without the dataset
Writes docs/noise_floor.csv (every PSI) and docs/noise_floor_summary.json (max/p95 per comparison + threshold hint).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .psi import psi_table
from .schema import FEATURE_COLS, GENRE_COLS, TARGET_COL

ROOT = Path(__file__).resolve().parents[1]
MIN_WINDOW_ROWS = 2000      # smaller windows make PSI mostly sampling noise, so they are skipped
MIN_WINDOW_USERS = 300      # late ML-1M months come from a handful of users; their user mix is random, not drift
N_HALF_REPEATS = 20
COLUMNS = FEATURE_COLS + [TARGET_COL]


def _rows(name: str, comparison: str, table: pd.Series, n_ref: int, n_cur: int) -> list[dict]:
    return [{"comparison": name, "detail": comparison, "feature": f, "psi": v, "n_ref": n_ref, "n_cur": n_cur}
            for f, v in table.items()]


def split_half(test_frame: pd.DataFrame, repeats: int = N_HALF_REPEATS, seed: int = 0) -> list[dict]:
    rng = np.random.default_rng(seed)
    out = []
    for k in range(repeats):
        idx = rng.permutation(len(test_frame))
        a, b = test_frame.iloc[idx[: len(idx) // 2]], test_frame.iloc[idx[len(idx) // 2:]]
        out += _rows("split_half", f"repeat_{k}", psi_table(a, b, COLUMNS), len(a), len(b))
    return out


def month_to_month(frame: pd.DataFrame) -> list[dict]:
    """`frame` needs a unix `timestamp` column. Consecutive months, skipping months with fewer than
    MIN_WINDOW_ROWS rows or MIN_WINDOW_USERS distinct users (per-user attributes like occupation are meaningless
    when a window is dominated by a few users)."""
    month = pd.to_datetime(frame["timestamp"], unit="s").dt.to_period("M").astype(str)
    groups = {m: g for m, g in frame.groupby(month)
              if len(g) >= MIN_WINDOW_ROWS and g["user_id"].nunique() >= MIN_WINDOW_USERS}
    months = sorted(groups)
    out = []
    for m0, m1 in zip(months[:-1], months[1:]):
        out += _rows("month_to_month", f"{m0}->{m1}", psi_table(groups[m0], groups[m1], COLUMNS),
                     len(groups[m0]), len(groups[m1]))
    return out


def split_pairs(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame) -> list[dict]:
    return (_rows("split_pairs", "train->val", psi_table(train, val, COLUMNS), len(train), len(val))
            + _rows("split_pairs", "train->test", psi_table(train, test, COLUMNS), len(train), len(test)))


def summarize(df: pd.DataFrame) -> dict:
    """Max and 95th percentile PSI per comparison (all features pooled), plus a threshold suggestion.

    The suggestion uses split_half and split_pairs only: those match how the clean check is built (reference and
    clean batch come from the same test file). month_to_month is reported for information, since it measures a
    different question (drift of the live user population over calendar time).
    """
    summary = {}
    for name, g in df.groupby("comparison"):
        v = g.psi.dropna()
        if v.empty:
            continue
        worst = g.loc[v.idxmax()]
        summary[name] = {"max_psi": round(float(v.max()), 4), "p95_psi": round(float(v.quantile(.95)), 4),
                         "worst_feature": worst.feature, "worst_detail": worst.detail,
                         "n_values": int(len(v))}
    basis = [summary[k]["max_psi"] for k in ("split_half", "split_pairs") if k in summary]
    natural_max = max(basis)
    summary["threshold_hint"] = {
        "largest_natural_psi_split_half_and_pairs": round(natural_max, 4),
        "watch": 0.1,
        "alert": max(0.2, round(natural_max * 1.5, 2)),
        "note": "Alert must sit above the largest natural PSI; tune in Week 3 against injected scenarios. "
                "month_to_month is informational only.",
    }
    return summary


def run(train, val, test_frame_with_features, out_dir: Path) -> dict:
    """train/val/test are FEATURE FRAMES (data_io.build_feature_frame output)."""
    rows = split_half(test_frame_with_features)
    rows += month_to_month(pd.concat([train, val], ignore_index=True))
    rows += split_pairs(train, val, test_frame_with_features)
    df = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "noise_floor.csv", index=False)
    summary = summarize(df)
    (out_dir / "noise_floor_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--synthetic", action="store_true", help="use synthetic data instead of the real splits")
    ap.add_argument("--out", type=Path, default=ROOT / "docs")
    args = ap.parse_args()

    if args.synthetic:
        from .synthetic import make_raw, per_user_split
        from .data_io import build_feature_frame
        users, movies, ratings = make_raw(n_users=400, per_user=120)
        tr, va, te = per_user_split(ratings)
    else:
        from .data_io import build_feature_frame, load_side_info, load_split
        users, movies = load_side_info()
        tr, va, te = load_split("train"), load_split("val"), load_split("test")   # hash-checked
    # rating statistics always come from TRAIN rows only
    summary = run(build_feature_frame(tr, tr, users, movies), build_feature_frame(va, tr, users, movies),
                  build_feature_frame(te, tr, users, movies), args.out)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()