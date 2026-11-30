"""serving/mf_predictor.py: MFPredictor on a tiny synthetic model: scoring, the global-mean fallback, features, recommend strategies, and the
app wired to it (logging, 422s). The real-checkpoint test at the bottom skips when artifacts/final/mf.pt is absent."""
import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from serving.app import create_app
from serving.mf_predictor import (STRATEGIES, MFPredictor, MFWeights, load_checkpoint, load_predictor,
                               lookups_from_frames)
from serving.schemas import GENRES

MU = 3.5


@pytest.fixture(scope="module")
def parts():
    train = pd.DataFrame({"user_id": [1, 1, 1, 2, 2, 3], "movie_id": [10, 20, 30, 10, 20, 10],
                          "rating": [5, 4, 3, 2, 4, 3]})
    val = pd.DataFrame({"user_id": [1, 2], "movie_id": [40, 30], "rating": [4, 5]})
    users = pd.DataFrame({"user_id": [1, 2, 3], "gender": ["F", "M", "M"], "age": [25, 56, 1],
                          "occupation": [3, 0, 20], "zip": ["a", "b", "c"]})
    movies = pd.DataFrame({"movie_id": [10, 20, 30, 40, 50],
                           "title": ["A (1990)", "B (1995)", "C (2000)", "D (1999)", "E (1980)"],
                           "genres": ["Drama", "Comedy|Romance", "Action", "Drama|War", "Horror"]})
    lookups = lookups_from_frames(train, val, users, movies, damp=5.0)
    rng = np.random.default_rng(0)
    # model knows users 1-3 and movies 10-40 (50 was never in training); row 0 is the unseen-id slot
    w = MFWeights(P=np.vstack([np.zeros(2), rng.normal(0, .3, (3, 2))]), Q=np.vstack([np.zeros(2), rng.normal(0, .3, (4, 2))]),
                  bu=np.array([0, .3, -.2, .1]), bi=np.array([0, .2, -.1, .4, 0]), mu=MU,
                  users={1: 1, 2: 2, 3: 3}, movies={10: 1, 20: 2, 30: 3, 40: 4})
    return w, lookups


def make(parts, **kw):
    return MFPredictor(parts[0], parts[1], "v1.0.0", **kw)


def manual(w, u, m):
    ur, mr = w.users[u], w.movies[m]
    return float(np.clip(w.mu + w.bu[ur] + w.bi[mr] + w.P[ur] @ w.Q[mr], 1, 5))


def test_known_pair_matches_the_mf_formula(parts):
    p = make(parts).predict(1, 20, None)
    assert p.rating == pytest.approx(manual(parts[0], 1, 20), abs=1e-4)
    assert not p.fallback and p.fallback_reason is None and p.model_version == "v1.0.0"


@pytest.mark.parametrize("u,m,reason", [(999, 10, "unknown_user"), (1, 999, "unknown_movie"),
                                        (999, 999, "unknown_user_and_movie"),
                                        (1, 50, "unknown_movie")])   # in movies.dat but never in the trained model
def test_unknown_ids_fall_back_to_the_global_mean(parts, u, m, reason):
    p = make(parts).predict(u, m, None)
    assert p.rating == MU and p.fallback and p.fallback_reason == reason


def test_prediction_is_clipped_to_the_rating_range(parts):
    w = parts[0]
    big = MFWeights(w.P, w.Q, w.bu + 10, w.bi, w.mu, w.users, w.movies)
    assert MFPredictor(big, parts[1], "v").predict(1, 10, None).rating == 5.0


def test_features_are_looked_up_with_monitoring_column_names(parts):
    f = make(parts).predict(1, 20, None).features
    assert (f["user_id"], f["movie_id"]) == (1, 20)
    assert (f["gender"], f["age"], f["occupation"], f["movie_year"]) == ("F", 25, 3, 1995)
    assert f["user_rating_count"] == 3 and f["item_rating_count"] == 2
    mu_train = 21 / 6
    assert f["user_mean_rating"] == pytest.approx((12 + 5 * mu_train) / (3 + 5))   # shrunk like monitoring/data_io.py
    assert {g: f[f"g_{g}"] for g in GENRES if f[f"g_{g}"]} == {"Comedy": 1, "Romance": 1}
    assert all(isinstance(v, (int, float, str)) for v in f.values())
    json.dumps(f)   # plain python types only, so it can go in the request log


def test_overrides_replace_looked_up_values_but_the_model_still_uses_ids(parts):
    pr = make(parts)
    base = pr.predict(1, 20, None)
    p = pr.predict(1, 20, {"age": 56, "gender": "M", "genres": ["Horror"], "user_rating_count": 99999})
    f = p.features
    assert (f["age"], f["gender"], f["user_rating_count"]) == (56, "M", 99999)
    assert f["g_Horror"] == 1 and f["g_Comedy"] == 0
    assert p.rating == base.rating   # MF is id-only: overrides change the logged features, not the prediction


def test_unseen_user_features_use_mu_and_zero_count(parts):
    f = make(parts).predict(999, 10, None).features
    assert f["user_rating_count"] == 0 and f["user_mean_rating"] == pytest.approx(21 / 6)
    assert "age" not in f and "gender" not in f


def test_recommend_excludes_seen_and_ranks_by_score(parts):
    rec = make(parts, strategy="popular_rerank").recommend(1, 10)
    assert rec.items == [] and not rec.fallback   # user 1 has rated 10, 20, 30, 40: every movie the model knows
    rec = make(parts, strategy="popular_rerank").recommend(3, 10)
    ids = [r.movie_id for r in rec.items]
    assert set(ids) == {20, 30, 40} and 10 not in ids
    scores = [r.predicted_rating for r in rec.items]
    assert scores == sorted(scores, reverse=True)
    assert rec.strategy == "popular_rerank" and not rec.fallback
    assert rec.items[0].title and rec.items[0].title.endswith(")")


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_every_strategy_respects_n_and_seen(parts, strategy):
    rec = make(parts, strategy=strategy).recommend(3, 2)
    assert len(rec.items) == 2 and rec.strategy == strategy
    assert all(r.movie_id not in {10} for r in rec.items)


def test_popular_strategy_keeps_popularity_order(parts):
    ids = [r.movie_id for r in make(parts, strategy="popular").recommend(3, 3).items]
    assert ids == [20, 30, 40]   # 20 and 30 have 2 ratings (tie, stable), 40 has 1


def test_unknown_user_gets_popular_list_flagged_as_fallback(parts):
    rec = make(parts).recommend(999, 2)
    assert rec.fallback and rec.fallback_reason == "unknown_user" and rec.strategy == "popular"
    assert [r.movie_id for r in rec.items] == [10, 20]   # 10 has 3 ratings, then 20 and 30 with 2 (tie: stable)
    assert all(1.0 <= r.predicted_rating <= 5.0 for r in rec.items)


def test_bad_strategy_rejected(parts):
    with pytest.raises(ValueError):
        make(parts, strategy="nope")


# ------------------------------------------------------------------------------------------ app + request log
@pytest.fixture
def client(parts, tmp_path):
    return TestClient(create_app(make(parts), log_db_path=tmp_path / "log.sqlite")), tmp_path / "log.sqlite"


def test_app_health_and_predict_log_the_real_model(client):
    c, db = client
    assert c.get("/health").json() == {"status": "ok", "model_loaded": True, "model_version": "v1.0.0"}
    body = c.post("/predict", json={"user_id": 1, "movie_id": 20}).json()
    assert body["fallback"] is False and body["model_version"] == "v1.0.0"
    body2 = c.post("/predict", json={"user_id": 999, "movie_id": 20}).json()
    assert body2["fallback"] is True and body2["fallback_reason"] == "unknown_user" and body2["predicted_rating"] == MU
    con = sqlite3.connect(db)
    rows = con.execute("SELECT fallback, fallback_reason, true_rating FROM request_log ORDER BY id").fetchall()
    assert rows == [(0, None, None), (1, "unknown_user", None)]


def test_app_recommend_and_bad_input(client):
    c, _ = client
    r = c.get("/recommend/3?n=2")
    assert r.status_code == 200 and len(r.json()["recommendations"]) == 2
    assert c.get("/recommend/999").json()["fallback_reason"] == "unknown_user"
    assert c.post("/predict", json={"user_id": 1, "movie_id": 20, "overrides": {"age": 200}}).status_code == 422
    assert c.post("/predict", json={"user_id": 1, "movie_id": 20, "device": "x"}).status_code == 422


# ------------------------------------------------------------------------------------------ loading
def test_load_predictor_falls_back_to_stub_when_nothing_is_available(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_LOCAL_PATH", str(tmp_path / "missing.pt"))
    pr = load_predictor(source="local", root=tmp_path)
    assert pr.model_loaded is False and pr.model_version == "stub"


def test_load_predictor_survives_an_unreachable_registry(tmp_path, monkeypatch):
    pytest.importorskip("mlflow")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:9")   # nothing listens here
    monkeypatch.setenv("MODEL_LOCAL_PATH", str(tmp_path / "missing.pt"))
    assert load_predictor(source="registry", root=tmp_path).model_version == "stub"


REAL = Path(__file__).resolve().parents[1] / "artifacts" / "final" / "mf.pt"


@pytest.mark.skipif(not REAL.exists(), reason="artifacts/final/mf.pt not present (gitignored)")
def test_real_checkpoint_loads_and_predicts(monkeypatch):
    monkeypatch.setenv("MODEL_LOCAL_PATH", str(REAL))
    pr = load_predictor(source="local")
    assert pr.model_loaded and pr.model_version == "local"
    p = pr.predict(1, 1193, None)
    assert not p.fallback and 1 <= p.rating <= 5
    assert len(pr.recommend(1, 10).items) == 10
