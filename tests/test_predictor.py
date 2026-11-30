"""LightGBMPredictor: serving/training feature parity, global-mean fallback, overrides, /recommend, API wiring.

Everything runs on small synthetic data (no data/ folder, no trained artifacts needed).
"""
import json
import sqlite3

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import train  # src/train.py: imported before lightgbm (see the OpenMP note there)
import lightgbm as lgb  # noqa: E402

from monitoring.schema import FEATURE_COLS
from serving import app as app_module
from serving import predictor as P
from serving.app import StubPredictor, create_app
from serving.schemas import GENRES

RNG = np.random.default_rng(0)
N_USERS, N_MOVIES = 40, 30


def _movies():
    rows = []
    for m in range(1, N_MOVIES + 1):
        gs = list(RNG.choice(GENRES, size=int(RNG.integers(1, 4)), replace=False))
        rows.append({"movie_id": m, "title": f"Movie {m} ({1980 + m})", "genres": "|".join(gs)})
    return pd.DataFrame(rows)


def _split_ratings():
    # ratings carry signal (user and item biases) so the tiny model learns to respond to the mean features
    ub, ib = RNG.normal(0, 0.7, N_USERS + 1), RNG.normal(0, 0.7, N_MOVIES + 1)
    rows = []
    for u in range(1, N_USERS + 1):
        for m in RNG.choice(np.arange(1, N_MOVIES + 1), size=int(RNG.integers(8, 20)), replace=False):
            r = int(np.clip(np.round(3.5 + ub[u] + ib[m] + RNG.normal(0, 0.4)), 1, 5))
            rows.append((u, int(m), r, 950_000_000 + int(RNG.integers(0, 60_000_000))))
    df = pd.DataFrame(rows, columns=["user_id", "movie_id", "rating", "timestamp"])
    df = df.sort_values(["user_id", "timestamp"]).reset_index(drop=True)
    val_mask = df.groupby("user_id").cumcount(ascending=False) < 3  # each user's 3 newest ratings
    return df[~val_mask].reset_index(drop=True), df[val_mask].reset_index(drop=True)


@pytest.fixture(scope="module")
def world():
    raw_movies = _movies()
    users = pd.DataFrame({"user_id": np.arange(1, N_USERS + 1),
                          "gender": RNG.choice(["F", "M"], N_USERS),
                          "age": RNG.choice([1, 18, 25, 35, 45, 50, 56], N_USERS),
                          "occupation": RNG.integers(0, 21, N_USERS)})
    # serving format (what load_side_info returns)
    movies = raw_movies.copy()
    movies["movie_year"] = movies.title.str.extract(r"\((\d{4})\)\s*$")[0].astype(float)
    for g in GENRES:
        movies[f"g_{g}"] = movies.genres.str.split("|").map(lambda gs, g=g: int(g in gs))
    movies_serving = movies.drop(columns=["genres"])
    # training format (what train.load_side_info returns)
    users_train = users.assign(gender=(users.gender == "M").astype(int))
    movies_train = movies.rename(columns={"movie_year": "year"}).rename(columns={f"g_{g}": f"g_{g}" for g in GENRES})

    tr, va = _split_ratings()
    Xtr = train.build_features(tr, tr, users_train, movies_train, is_train=True)
    booster = lgb.train({**train.LGB_PARAMS, "num_leaves": 7, "min_data_in_leaf": 5}, lgb.Dataset(Xtr, tr.rating.astype(float)),
                        num_boost_round=25)
    pred = P.LightGBMPredictor(booster, tr, users, movies_serving, model_version="test-v0")
    return dict(train=tr, val=va, users=users, users_train=users_train, movies_train=movies_train,
                booster=booster, predictor=pred)


@pytest.fixture
def pred(world):
    return world["predictor"]


# ------------------------------------------------------------------------------- serving == training features
def test_constants_match_training():
    import metrics
    assert P.DAMP == train.DAMP
    assert P.POS_THRESHOLD == metrics.POS_THRESHOLD
    assert P.GENRES == train.GENRES


def test_serving_features_reproduce_train_build_features(world, pred):
    tr, va = world["train"], world["val"]
    last_year = pd.to_datetime(tr.groupby("user_id").timestamp.max(), unit="s").dt.year
    expected = train.build_features(va, tr, world["users_train"], world["movies_train"], is_train=False,
                                    ts_year=va.user_id.map(last_year).to_numpy())
    got = pd.concat([pred.model_matrix(r.user_id, [r.movie_id])[0] for r in va.itertuples()], ignore_index=True)
    assert list(got.columns) == list(expected[pred.feature_names].columns)
    pd.testing.assert_frame_equal(got.astype(float), expected[pred.feature_names].astype(float), check_dtype=False,
                                  rtol=1e-9, atol=1e-9)


def test_predict_matches_booster_on_training_features(world, pred):
    tr, va = world["train"], world["val"]
    last_year = pd.to_datetime(tr.groupby("user_id").timestamp.max(), unit="s").dt.year
    X = train.build_features(va, tr, world["users_train"], world["movies_train"], is_train=False,
                             ts_year=va.user_id.map(last_year).to_numpy())
    want = np.clip(world["booster"].predict(X[pred.feature_names], num_threads=1), 1, 5)  # 1 thread: torch+lgbm OpenMP clash
    got = [pred.predict(r.user_id, r.movie_id, None).rating for r in va.itertuples()]
    np.testing.assert_allclose(got, want, rtol=1e-9)


# ------------------------------------------------------------------------------------------------- fallback
class CountingBooster:
    """Wraps a booster and counts predict calls, to prove the model is not consulted for unknown IDs."""
    def __init__(self, b):
        self.b, self.calls, self.best_iteration = b, 0, b.best_iteration

    def feature_name(self):
        return self.b.feature_name()

    def predict(self, *a, **k):
        self.calls += 1
        return self.b.predict(*a, **k)


@pytest.mark.parametrize("user,movie,reason", [(999_999, 1, "unknown_user"), (1, 888_888, "unknown_movie"),
                                               (999_999, 888_888, "unknown_user_and_movie")])
def test_unknown_ids_get_global_mean_without_calling_the_model(world, user, movie, reason):
    b = CountingBooster(world["booster"])
    p = P.LightGBMPredictor(b, world["train"], world["users"], world["predictor"]._movies.reset_index())
    r = p.predict(user, movie, None)
    assert r.fallback and r.fallback_reason == reason
    assert r.rating == pytest.approx(world["train"].rating.mean())
    assert b.calls == 0


def test_known_ids_do_not_fall_back(pred, world):
    row = world["val"].iloc[0]
    r = pred.predict(int(row.user_id), int(row.movie_id), None)
    assert not r.fallback and r.fallback_reason is None and r.model_version == "test-v0"
    assert 1.0 <= r.rating <= 5.0


# ------------------------------------------------------------------------------------------------- logged features
def test_logged_features_use_monitoring_vocabulary(pred, world):
    row = world["val"].iloc[0]
    r = pred.predict(int(row.user_id), int(row.movie_id), None)
    assert set(r.features) == set(FEATURE_COLS)
    json.dumps(r.features)  # plain JSON types only
    u = world["train"][world["train"].user_id == row.user_id].rating
    assert r.features["user_mean_rating"] == pytest.approx(u.mean())      # raw mean, as monitoring/data_io does
    assert r.features["user_rating_count"] == len(u)
    assert r.features["gender"] in ("F", "M")
    assert isinstance(r.features["movie_year"], int) and all(isinstance(r.features[c], int) for c in FEATURE_COLS if c.startswith("g_"))


def test_fallback_features_for_unseen_user_are_filled_like_monitoring(pred):
    r = pred.predict(999_999, 1, None)
    assert r.features["user_mean_rating"] == pytest.approx(pred.global_mean)
    assert r.features["user_rating_count"] == 0
    assert "age" not in r.features  # no demographics for an unknown user unless the request overrides them


# --------------------------------------------------------------------------------------------------- overrides
def test_overrides_change_the_prediction_and_are_logged(pred, world):
    u, m = int(world["val"].iloc[0].user_id), int(world["val"].iloc[0].movie_id)
    base = pred.predict(u, m, None)
    lo = pred.predict(u, m, {"user_mean_rating": 1.0, "item_mean_rating": 1.0})
    hi = pred.predict(u, m, {"user_mean_rating": 5.0, "item_mean_rating": 5.0})
    assert lo.rating < hi.rating
    assert lo.features["user_mean_rating"] == 1.0 and hi.features["item_mean_rating"] == 5.0
    assert base.features["user_mean_rating"] not in (1.0, 5.0) or base.rating == base.rating


def test_overriding_a_feature_with_its_own_value_is_a_no_op(pred, world):
    u, m = int(world["val"].iloc[3].user_id), int(world["val"].iloc[3].movie_id)
    base = pred.predict(u, m, None)
    same = {k: base.features[k] for k in ("age", "gender", "occupation", "movie_year", "user_mean_rating",
                                          "user_rating_count", "item_mean_rating", "item_rating_count")}
    same["genres"] = [g for g in GENRES if base.features[f"g_{g}"]]
    assert pred.predict(u, m, same).rating == pytest.approx(base.rating)


def test_genre_override_sets_flags(pred, world):
    u, m = int(world["val"].iloc[0].user_id), int(world["val"].iloc[0].movie_id)
    r = pred.predict(u, m, {"genres": ["Horror"]})
    assert [g for g in GENRES if r.features[f"g_{g}"]] == ["Horror"]
    empty = pred.predict(u, m, {"genres": []})  # no genres: still a valid prediction
    assert 1.0 <= empty.rating <= 5.0


def test_override_on_unknown_id_still_falls_back(pred):
    r = pred.predict(999_999, 1, {"age": 25, "gender": "F"})
    assert r.fallback and r.rating == pytest.approx(pred.global_mean)
    assert r.features["age"] == 25 and r.features["gender"] == "F"


# -------------------------------------------------------------------------------------------------- recommend
def test_recommend_excludes_seen_ranks_by_score_and_has_titles(pred, world):
    tr = world["train"]
    u = 1
    rec = pred.recommend(u, 5)
    ids = [r.movie_id for r in rec.items]
    seen = set(tr[tr.user_id == u].movie_id)
    assert rec.strategy == "popular_rerank" and not rec.fallback
    assert len(ids) == 5 and len(set(ids)) == 5 and not (set(ids) & seen)
    scores = [r.predicted_rating for r in rec.items]
    assert scores == sorted(scores, reverse=True) and all(1.0 <= s <= 5.0 for s in scores)
    assert all(r.title and r.title.startswith("Movie") for r in rec.items)


def test_recommend_scores_agree_with_predict(pred):
    rec = pred.recommend(2, 3)
    for r in rec.items:
        assert r.predicted_rating == pytest.approx(pred.predict(2, r.movie_id, None).rating)


def test_recommend_unknown_user_gets_popular_list_with_fallback(pred, world):
    rec = pred.recommend(999_999, 4)
    most_popular = world["train"].groupby("movie_id").size().sort_values(ascending=False, kind="stable").index[:4]
    assert [r.movie_id for r in rec.items] == [int(m) for m in most_popular]
    assert rec.strategy == "popular" and rec.fallback and rec.fallback_reason == "unknown_user"
    assert all(1.0 <= r.predicted_rating <= 5.0 for r in rec.items)


# ------------------------------------------------------------------------------------------------ API wiring
@pytest.fixture
def api(pred, tmp_path):
    db = tmp_path / "log.sqlite"
    return TestClient(create_app(pred, log_db_path=db)), db


def _rows(db):
    conn = sqlite3.connect(db)
    conn.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in conn.execute("SELECT * FROM request_log ORDER BY id")]
    finally:
        conn.close()


def test_api_health_reports_loaded_model(api):
    client, _ = api
    assert client.get("/health").json() == {"status": "ok", "model_loaded": True, "model_version": "test-v0"}


def test_api_predict_known_and_unseen_logged_with_fallback_flags(api, world):
    client, db = api
    row = world["val"].iloc[0]
    ok = client.post("/predict", json={"user_id": int(row.user_id), "movie_id": int(row.movie_id)}).json()
    assert ok["fallback"] is False and ok["fallback_reason"] is None
    bad = client.post("/predict", json={"user_id": 999_999, "movie_id": int(row.movie_id)}).json()
    assert bad["fallback"] is True and bad["fallback_reason"] == "unknown_user"
    both = client.post("/predict", json={"user_id": 999_999, "movie_id": 888_888}).json()
    assert both["fallback_reason"] == "unknown_user_and_movie"
    r = _rows(db)
    assert [x["fallback"] for x in r] == [0, 1, 1]
    assert r[0]["true_rating"] is None and json.loads(r[0]["inputs_json"])["user_rating_count"] > 0
    rate = sqlite3.connect(db).execute("SELECT AVG(COALESCE(fallback_reason LIKE 'unknown_%', 0)) FROM request_log").fetchone()[0]
    assert rate == pytest.approx(2 / 3)


def test_api_recommend_real_and_fallback(api):
    client, db = api
    body = client.get("/recommend/1?n=4").json()
    assert body["strategy"] == "popular_rerank" and len(body["recommendations"]) == 4 and not body["fallback"]
    cold = client.get("/recommend/999999?n=4").json()
    assert cold["strategy"] == "popular" and cold["fallback"] and cold["fallback_reason"] == "unknown_user"
    assert [x["fallback"] for x in _rows(db)] == [0, 1]


def test_api_overrides_move_the_prediction(api, world):
    client, _ = api
    u, m = int(world["val"].iloc[0].user_id), int(world["val"].iloc[0].movie_id)
    lo = client.post("/predict", json={"user_id": u, "movie_id": m, "overrides": {"item_mean_rating": 1.0}}).json()
    hi = client.post("/predict", json={"user_id": u, "movie_id": m, "overrides": {"item_mean_rating": 5.0}}).json()
    assert lo["predicted_rating"] < hi["predicted_rating"]


# -------------------------------------------------------------------------------------------------- loading
def test_default_predictor_falls_back_to_stub_when_artifacts_missing(monkeypatch):
    def boom(*a, **k):
        raise FileNotFoundError("no model")
    monkeypatch.setattr(P, "load_default_predictor", boom)
    assert isinstance(app_module.default_predictor(), StubPredictor)


def test_load_train_ratings_never_opens_test_and_checks_the_hash(tmp_path):
    with pytest.raises(ValueError):
        P.load_train_ratings(tmp_path, "test")
    (tmp_path / "data" / "processed").mkdir(parents=True)
    f = tmp_path / "data" / "processed" / "train.csv"
    f.write_text("user_id,movie_id,rating,timestamp\n1,1,5,1\n")
    manifest = {"files": {"train": {"path": "data/processed/train.csv", "sha256": P.sha256_file(f)}}}
    (tmp_path / "data" / "split_manifest.json").write_text(json.dumps(manifest))
    assert len(P.load_train_ratings(tmp_path)) == 1
    f.write_text("user_id,movie_id,rating,timestamp\n1,1,1,1\n")  # file changed after the manifest was written
    with pytest.raises(RuntimeError, match="manifest"):
        P.load_train_ratings(tmp_path)
