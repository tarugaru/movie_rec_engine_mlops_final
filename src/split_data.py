"""Create the train / validation / test split for MovieLens 1M.

Split rule (final): PER-USER CHRONOLOGICAL.
  For every user, sort ratings by (timestamp, movie_id). The oldest 80% -> train,
  the next 10% -> validation, the most recent 10% -> test.
  (floor-based, so every user with >= 20 ratings has >= 2 val and >= 2 test rows.)

Why: ratings come in short sessions, so a global time cut would make ~half of the test rows
cold users. A per-user cut keeps every user warm and still never trains on the future of a user.

Outputs
  data/processed/train.csv, data/processed/val.csv   (used for training / model selection / tuning)
  data/holdout/test.csv                              (ISOLATED: read-only, only the final evaluation may read it)
  data/split_manifest.json                           (parameters, row counts, sha256 of every file)

Usage: python src/split_data.py [--force]
"""
import argparse
import hashlib
import json
import os
import stat
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "ml-1m" / "ratings.dat"
OUT = ROOT / "data"
TRAIN_FRAC, VAL_FRAC = 0.80, 0.10  # remaining 10% is test
COLUMNS = ["user_id", "movie_id", "rating", "timestamp"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def split(ratings: pd.DataFrame):
    r = ratings.sort_values(["user_id", "timestamp", "movie_id"], kind="stable").reset_index(drop=True)
    pos = r.groupby("user_id").cumcount()          # 0-based position inside the user's history
    n = r.groupby("user_id")["user_id"].transform("size")
    train_end = np.floor(n * TRAIN_FRAC)
    val_end = np.floor(n * (TRAIN_FRAC + VAL_FRAC))
    is_train, is_val = pos < train_end, (pos >= train_end) & (pos < val_end)
    return r[is_train], r[is_val], r[~is_train & ~is_val]


def check_no_leakage(train, val, test):
    for a, b, name in [(train, val, "train<=val"), (val, test, "val<=test")]:
        last = a.groupby("user_id").timestamp.max()
        first = b.groupby("user_id").timestamp.min()
        assert (last.reindex(first.index) <= first).all(), f"time leakage: {name}"
    keys = lambda d: set(zip(d.user_id, d.movie_id))
    assert not (keys(train) & keys(val) or keys(train) & keys(test) or keys(val) & keys(test)), "row overlap"
    assert set(test.user_id) <= set(train.user_id), "test user without training history"


def main(force: bool):
    manifest_path = OUT / "split_manifest.json"
    if manifest_path.exists() and not force:
        raise SystemExit(f"{manifest_path} exists - the split is frozen. Use --force to regenerate (this invalidates all prior results).")

    ratings = pd.read_csv(RAW, sep="::", engine="python", names=COLUMNS)
    train, val, test = split(ratings)
    check_no_leakage(train, val, test)
    assert len(train) + len(val) + len(test) == len(ratings)

    (OUT / "processed").mkdir(parents=True, exist_ok=True)
    (OUT / "holdout").mkdir(parents=True, exist_ok=True)
    paths = {"train": OUT / "processed" / "train.csv", "val": OUT / "processed" / "val.csv",
             "test": OUT / "holdout" / "test.csv"}
    for p in paths.values():
        if p.exists():
            os.chmod(p, stat.S_IRUSR | stat.S_IWUSR)  # unlock so --force can overwrite
    for df, p in zip((train, val, test), paths.values()):
        df.to_csv(p, index=False)
    os.chmod(paths["test"], stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)  # read-only
    os.chmod(paths["test"].parent, stat.S_IRUSR | stat.S_IXUSR | stat.S_IRGRP | stat.S_IXGRP)

    manifest = {
        "dataset": "MovieLens 1M", "source_sha256": sha256(RAW),
        "rule": "per-user chronological (sort by timestamp, movie_id)",
        "fractions": {"train": TRAIN_FRAC, "val": VAL_FRAC, "test": round(1 - TRAIN_FRAC - VAL_FRAC, 10)},
        "positive_threshold": 4.0,
        "files": {k: {"path": str(p.relative_to(ROOT)), "rows": int(len(d)), "users": int(d.user_id.nunique()),
                      "sha256": sha256(p)}
                  for (k, p), d in zip(paths.items(), (train, val, test))},
        "test_movies_not_in_train_pct": round(100 * (~test.movie_id.isin(train.movie_id)).mean(), 3),
        "date_ranges": {k: [str(pd.to_datetime(d.timestamp.min(), unit="s")), str(pd.to_datetime(d.timestamp.max(), unit="s"))]
                        for k, d in zip(paths, (train, val, test))},
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    main(ap.parse_args().force)
