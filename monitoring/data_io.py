"""Load the project's splits (hash-checked) and build the monitoring feature frame.

* Splits are read through `load_split`, which verifies the file's sha256 against data/split_manifest.json first.
  The test file is only ever used here as the Evidently reference / clean batch. It is never used for training
  or tuning.
* Demographics and genres come from ml-1m/users.dat and movies.dat, parsed the same way src/train.py does.
* Rating-derived features (user/item mean and count) use TRAIN rows only, so there is no label leakage.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd


from .schema import GENRE_COLS, GENRES, TARGET_COL

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DAMP = 5.0   # same shrinkage pseudo-count as DAMP in src/train.py

def load_damp(config_path: Path = ROOT / "configs" / "best.json") -> float:
    """Shrinkage used for the user/item means. Read from the frozen training config so it cannot drift out of sync."""
    try:
        return float(json.loads(Path(config_path).read_text()).get("damp", DEFAULT_DAMP))
    except FileNotFoundError:
        return DEFAULT_DAMP

def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_split(name: str, manifest_path: Path = ROOT / "data" / "split_manifest.json") -> pd.DataFrame:
    """Read train/val/test after checking its hash against the manifest (raises if it changed)."""
    manifest = json.loads(Path(manifest_path).read_text())
    info = manifest["files"][name]
    path = ROOT / info["path"]
    actual = _sha256(path)
    if actual != info["sha256"]:
        raise RuntimeError(f"{name} hash mismatch: manifest {info['sha256'][:12]}..., file {actual[:12]}...")
    return pd.read_csv(path)


def load_side_info(root: Path = ROOT) -> tuple[pd.DataFrame, pd.DataFrame]:
    """users (user_id, gender, age, occupation) and movies (movie_id, movie_year, g_* flags)."""
    users = pd.read_csv(root / "ml-1m/users.dat", sep="::", engine="python",
                        names=["user_id", "gender", "age", "occupation", "zip"])[["user_id", "gender", "age", "occupation"]]
    movies = pd.read_csv(root / "ml-1m/movies.dat", sep="::", engine="python",
                         names=["movie_id", "title", "genres"], encoding="latin-1")
    return users, _prepare_movies(movies)


def _prepare_movies(movies: pd.DataFrame) -> pd.DataFrame:
    movies = movies.copy()
    movies["movie_year"] = movies.title.str.extract(r"\((\d{4})\)\s*$")[0].astype(int)
    for g in GENRES:
        movies[f"g_{g}"] = movies.genres.map(lambda s, g=g: int(g in s.split("|")))
    return movies.drop(columns=["title", "genres"])


def build_feature_frame(ratings: pd.DataFrame, train: pd.DataFrame, users: pd.DataFrame,
                        movies: pd.DataFrame, damp: float | None = None) -> pd.DataFrame:
    """One row per rating with the model-facing features, plus true_rating (the label).

    `ratings` is the rows to describe (e.g. test); `train` supplies the user/item rating statistics.
    Users/movies absent from train get the global mean and a count of 0 (same idea as the API fallback).
    Means are SHRUNK by default, (sum + damp * mu) / (n + damp) with damp from configs/best.json: that is exactly what
    the served MF predictor (serving/mf_predictor.py) writes to the request log, which is what gets monitored.
    tests/test_monitoring_parity.py enforces the match. Pass damp=0 for raw means.
    """
    damp = load_damp() if damp is None else damp
    mu = float(train.rating.mean())

    u = train.groupby("user_id").rating.agg(user_mean_rating="mean", user_rating_count="count").reset_index()
    i = train.groupby("movie_id").rating.agg(item_mean_rating="mean", item_rating_count="count").reset_index()
    df = (ratings[["user_id", "movie_id", "rating", "timestamp"]]
          .merge(users, on="user_id", how="left")
          .merge(movies, on="movie_id", how="left")
          .merge(u, on="user_id", how="left")
          .merge(i, on="movie_id", how="left"))
    for c in ("user_mean_rating", "item_mean_rating"):
        df[c] = df[c].fillna(mu)
    for c in ("user_rating_count", "item_rating_count"):
        df[c] = df[c].fillna(0).astype(int)
    df = df.rename(columns={"rating": TARGET_COL})
    # train.py shrinks label-derived means toward the global mean. mean * count recovers the sum, and unseen ids
    # (count 0) come out as exactly mu. this matches the API fallback behavior.
    if damp > 0:  # with damp == 0 an unseen id (n == 0) would divide 0 by 0; raw means need no conversion
        for prefix in ("user", "item"):
            n, m = df[f"{prefix}_rating_count"], df[f"{prefix}_mean_rating"]
            df[f"{prefix}_mean_rating"] = (m * n + damp * mu) / (n + damp)
    df[TARGET_COL] = df[TARGET_COL].astype(float)
    for c in ("age", "occupation", "movie_year"):
        df[c] = df[c].astype(int)
    return df.reset_index(drop=True)


def global_time_windows(df: pd.DataFrame, freq: str = "M") -> dict[str, pd.DataFrame]:
    """Split a frame with a unix `timestamp` column into calendar windows (used for natural-drift checks)."""
    period = pd.to_datetime(df["timestamp"], unit="s").dt.to_period(freq).astype(str)
    return {k: g.drop(columns=[]) for k, g in df.groupby(period)}
