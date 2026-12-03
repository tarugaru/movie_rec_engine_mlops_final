"""Contract test: the monitoring frame must describe a request exactly as the SERVED predictor logs it.

The request log's `inputs_json` is what Evidently monitors in production, so monitoring/data_io.build_feature_frame
(which builds the Evidently reference and the drift-injector payloads) has to use the same names, units and shrinkage as
serving/mf_predictor.MFPredictor._features. If either side changes, this fails instead of the dashboard silently
reporting drift between two different definitions of "user_mean_rating".
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import pytest

from monitoring import data_io
from monitoring.schema import GENRE_COLS, GENRES

mfp = pytest.importorskip("serving.mf_predictor")

SHARED = ["gender", "age", "occupation", "movie_year", "user_mean_rating", "user_rating_count",
          "item_mean_rating", "item_rating_count"] + GENRE_COLS


def _tables(seed=0, n_users=40, n_movies=60, per_user=30):
    rng = np.random.default_rng(seed)
    users = pd.DataFrame({"user_id": np.arange(1, n_users + 1), "gender": rng.choice(["M", "F"], n_users),
                          "age": rng.choice([1, 18, 25, 35, 45, 50, 56], n_users),
                          "occupation": rng.integers(0, 21, n_users), "zip": "00000"})
    movies_raw = pd.DataFrame({
        "movie_id": np.arange(1, n_movies + 1),
        "title": [f"Movie {i} ({y})" for i, y in zip(range(1, n_movies + 1), rng.integers(1919, 2001, n_movies))],
        "genres": ["|".join(rng.choice(GENRES, rng.integers(1, 4), replace=False)) for _ in range(n_movies)]})
    rows = []
    for u in users.user_id:
        m = rng.choice(n_movies, per_user, replace=False) + 1
        rows.append(pd.DataFrame({"user_id": u, "movie_id": m, "rating": rng.integers(1, 6, per_user),
                                  "timestamp": np.sort(rng.integers(956_000_000, 1_046_000_000, per_user))}))
    ratings = pd.concat(rows, ignore_index=True).sort_values(["user_id", "timestamp", "movie_id"])
    rank, n = ratings.groupby("user_id").cumcount(), ratings.groupby("user_id").user_id.transform("size")
    frac = rank / n
    return users, movies_raw, ratings[frac < .8], ratings[(frac >= .8) & (frac < .9)], ratings[frac >= .9]


def test_monitoring_frame_matches_served_mf_features_row_by_row():
    users, movies_raw, train, val, test = _tables()
    damp = data_io.load_damp()
    frame = data_io.build_feature_frame(test, train, users.drop(columns="zip"), data_io._prepare_movies(movies_raw))
    lookups = mfp.lookups_from_frames(train, val, users, movies_raw, damp)
    predictor = mfp.MFPredictor(None, lookups, "test")
    for _, row in frame.head(80).iterrows():
        served = predictor._features(int(row.user_id), int(row.movie_id), None)
        for col in SHARED:
            if isinstance(row[col], str):
                assert served[col] == row[col], col
            else:
                assert served[col] == pytest.approx(float(row[col])), f"{col}: served {served[col]} vs frame {row[col]}"
