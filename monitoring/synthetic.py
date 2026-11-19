"""Synthetic ML-1M-shaped data for unit tests and smoke runs only (real runs use data_io.load_split)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data_io import _prepare_movies, build_feature_frame
from .schema import GENRES, PREDICTION_COL, TARGET_COL


def make_raw(n_users: int = 300, n_movies: int = 400, per_user: int = 60, seed: int = 0):
    """Return (users, movies, ratings) in the same shape as the real ml-1m tables."""
    rng = np.random.default_rng(seed)
    users = pd.DataFrame({
        "user_id": np.arange(1, n_users + 1),
        "gender": rng.choice(["M", "F"], n_users, p=[.72, .28]),
        "age": rng.choice([1, 18, 25, 35, 45, 50, 56], n_users, p=[.04, .18, .35, .20, .09, .08, .06]),
        "occupation": rng.integers(0, 21, n_users),
    })
    titles = [f"Movie {i} ({y})" for i, y in zip(range(1, n_movies + 1), rng.integers(1919, 2001, n_movies))]
    genres = ["|".join(rng.choice(GENRES, rng.integers(1, 4), replace=False)) for _ in range(n_movies)]
    movies = _prepare_movies(pd.DataFrame({"movie_id": np.arange(1, n_movies + 1), "title": titles, "genres": genres}))
    rows = []
    for uid in users.user_id:
        mids = rng.choice(n_movies, per_user, replace=False) + 1
        ts = np.sort(rng.integers(956_000_000, 1_046_000_000, per_user))
        bias = rng.normal(0, .4)
        r = np.clip(np.round(3.6 + bias + rng.normal(0, 1.0, per_user)), 1, 5)
        rows.append(pd.DataFrame({"user_id": uid, "movie_id": mids, "rating": r.astype(int), "timestamp": ts}))
    return users, movies, pd.concat(rows, ignore_index=True)


def per_user_split(ratings: pd.DataFrame):
    """Per-user chronological 80/10/10, same rule as the real split."""
    r = ratings.sort_values(["user_id", "timestamp", "movie_id"]).copy()
    rank = r.groupby("user_id").cumcount()
    n = r.groupby("user_id").user_id.transform("size")
    frac = rank / n
    return r[frac < .8], r[(frac >= .8) & (frac < .9)], r[frac >= .9]


def make_feature_frames(seed: int = 0, noise: float = 0.5):
    """(train_frame_source, clean_test_frame_with_prediction, users, movies). Predictions are label + noise."""
    users, movies, ratings = make_raw(seed=seed)
    train, _, test = per_user_split(ratings)
    frame = build_feature_frame(test, train, users, movies)
    rng = np.random.default_rng(seed + 1)
    frame[PREDICTION_COL] = np.clip(frame[TARGET_COL] + rng.normal(0, noise, len(frame)), 1, 5)
    return train, frame, users, movies
