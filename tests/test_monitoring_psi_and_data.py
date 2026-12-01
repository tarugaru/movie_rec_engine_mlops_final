"""Tests for monitoring/psi.py and monitoring/data_io.py (Ellie)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import pytest

from monitoring import data_io
from monitoring.psi import psi, psi_table
from monitoring.synthetic import make_raw, per_user_split


def test_psi_identical_is_zero():
    x = pd.Series(np.random.default_rng(0).normal(size=5000))
    assert psi(x, x) == pytest.approx(0.0, abs=1e-9)


def test_psi_detects_numeric_shift():
    rng = np.random.default_rng(0)
    assert psi(pd.Series(rng.normal(0, 1, 5000)), pd.Series(rng.normal(1.5, 1, 5000))) > 0.2


def test_psi_small_for_same_distribution_samples():
    rng = np.random.default_rng(1)
    assert psi(pd.Series(rng.normal(size=20000)), pd.Series(rng.normal(size=20000))) < 0.01


def test_psi_categorical_and_binary():
    ref = pd.Series(["M"] * 700 + ["F"] * 300)
    assert psi(ref, pd.Series(["M"] * 300 + ["F"] * 700)) > 0.2
    assert psi(pd.Series([0] * 900 + [1] * 100), pd.Series([0] * 900 + [1] * 100)) == pytest.approx(0.0, abs=1e-9)


def test_psi_handles_new_category_and_out_of_range_values():
    assert psi(pd.Series(["a"] * 100), pd.Series(["a"] * 50 + ["zzz"] * 50)) > 0.2     # unseen category
    ref = pd.Series(np.arange(1000) % 80 + 1919)                                      # years 1919-1998
    assert psi(ref, pd.Series([3025] * 500 + list(ref[:500]))) > 0.2                  # values beyond reference range


def test_psi_table_missing_column_is_nan_not_error():
    a = pd.DataFrame({"x": [1, 2, 3]})
    assert np.isnan(psi_table(a, a, ["x", "nope"])["nope"])


def test_psi_empty_input_is_nan():
    assert np.isnan(psi(pd.Series([], dtype=float), pd.Series([1.0])))


# ------------------------------------------------------------------------------------------------ data_io
def test_feature_frame_uses_damped_train_statistics_only():
    """Means are shrunk like src/train.py: (sum + damp * mu) / (n + damp), from TRAIN rows only."""
    users, movies, ratings = make_raw(n_users=50, per_user=40, seed=3)
    train, _, test = per_user_split(ratings)
    frame = data_io.build_feature_frame(test, train, users, movies, damp=5.0)
    uid = int(frame.user_id.iloc[0])
    mu = train.rating.mean()
    rows = train[train.user_id == uid]
    expected = (rows.rating.sum() + 5.0 * mu) / (len(rows) + 5.0)
    assert frame.loc[frame.user_id == uid, "user_mean_rating"].iloc[0] == pytest.approx(expected)
    assert frame.loc[frame.user_id == uid, "user_rating_count"].iloc[0] == len(rows)


def test_damp_zero_gives_raw_means_and_damping_pulls_toward_global_mean():
    users, movies, ratings = make_raw(n_users=50, per_user=40, seed=3)
    train, _, test = per_user_split(ratings)
    raw = data_io.build_feature_frame(test, train, users, movies, damp=0.0)
    damped = data_io.build_feature_frame(test, train, users, movies, damp=50.0)
    mu = train.rating.mean()
    assert (abs(damped.user_mean_rating - mu) <= abs(raw.user_mean_rating - mu) + 1e-9).all()


def test_load_damp_reads_the_training_config(tmp_path):
    cfg = tmp_path / "best.json"
    cfg.write_text(json.dumps({"damp": 7.5}))
    assert data_io.load_damp(cfg) == 7.5
    assert data_io.load_damp(tmp_path / "missing.json") == data_io.DEFAULT_DAMP

def test_unseen_ids_get_global_mean_and_zero_count():
    users, movies, ratings = make_raw(n_users=30, per_user=30, seed=4)
    train, _, test = per_user_split(ratings)
    extra = pd.DataFrame({"user_id": [1], "movie_id": [int(movies.movie_id.max())], "rating": [4], "timestamp": [1]})
    train_wo = train[train.movie_id != extra.movie_id.iloc[0]]
    frame = data_io.build_feature_frame(extra, train_wo, users, movies)
    assert frame.item_rating_count.iloc[0] == 0
    assert frame.item_mean_rating.iloc[0] == pytest.approx(train_wo.rating.mean())


def test_load_split_rejects_modified_file(tmp_path, monkeypatch):
    (tmp_path / "data").mkdir()
    f = tmp_path / "data" / "test.csv"
    f.write_text("user_id,movie_id,rating,timestamp\n1,1,5,1\n")
    manifest = {"files": {"test": {"path": "data/test.csv", "sha256": data_io._sha256(f)}}}
    (tmp_path / "m.json").write_text(json.dumps(manifest))
    monkeypatch.setattr(data_io, "ROOT", tmp_path)
    assert len(data_io.load_split("test", tmp_path / "m.json")) == 1
    f.write_text("user_id,movie_id,rating,timestamp\n1,1,1,1\n")        # tamper
    with pytest.raises(RuntimeError, match="hash mismatch"):
        data_io.load_split("test", tmp_path / "m.json")


# ------------------------------------------------------------------------------------------- noise floor
def test_month_windows_with_few_users_are_skipped():
    from monitoring import noise_floor as nf
    rng = np.random.default_rng(0)
    base = 1_000_000_000
    month = 30 * 86400
    def window(users, offset):
        return pd.DataFrame({"user_id": rng.integers(1, users + 1, 3000), "timestamp": base + offset + rng.integers(0, month - 1, 3000),
                             **{c: rng.integers(0, 5, 3000) for c in nf.COLUMNS if c not in ("user_id", "timestamp")}})
    few = pd.concat([window(20, 0), window(20, month)], ignore_index=True)     # 3000 rows each, only 20 users
    assert nf.month_to_month(few) == []
    many = pd.concat([window(900, 0), window(900, month)], ignore_index=True)
    assert len(nf.month_to_month(many)) > 0


def test_threshold_hint_ignores_month_to_month():
    from monitoring import noise_floor as nf
    df = pd.DataFrame([
        {"comparison": "split_half", "detail": "r0", "feature": "age", "psi": 0.001, "n_ref": 1, "n_cur": 1},
        {"comparison": "split_pairs", "detail": "train->test", "feature": "age", "psi": 0.11, "n_ref": 1, "n_cur": 1},
        {"comparison": "month_to_month", "detail": "a->b", "feature": "occupation", "psi": 2.4, "n_ref": 1, "n_cur": 1}])
    hint = nf.summarize(df)["threshold_hint"]
    assert hint["largest_natural_psi_split_half_and_pairs"] == 0.11 and hint["alert"] == 0.2


def test_default_feature_frame_uses_raw_means_like_the_api_vocabulary():
    """serving/predictor.py logs RAW means in inputs_json and shrinks them internally, so monitoring frames
    (and the /predict overrides built from them) must be raw too, or the model would shrink them twice."""
    users, movies, ratings = make_raw(n_users=50, per_user=40, seed=3)
    train, _, test = per_user_split(ratings)
    frame = data_io.build_feature_frame(test, train, users, movies)          # default damp
    uid = int(frame.user_id.iloc[0])
    rows = train[train.user_id == uid]
    assert frame.loc[frame.user_id == uid, "user_mean_rating"].iloc[0] == pytest.approx(rows.rating.mean())