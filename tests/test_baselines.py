import numpy as np
import pandas as pd
import pytest

import baselines
import metrics

TRAIN = pd.DataFrame({"user_id": [1, 1, 2, 2, 3], "movie_id": [1, 2, 1, 3, 1], "rating": [5, 3, 4, 2, 5]})
NEW = pd.DataFrame({"user_id": [1, 9, 1, 9], "movie_id": [1, 1, 99, 99]})  # known/unknown user x movie


def test_global_user_item_means_and_fallbacks():
    mu = TRAIN.rating.mean()
    assert np.allclose(baselines.GlobalMean().fit(TRAIN).predict(NEW), mu)
    u = baselines.UserMean().fit(TRAIN).predict(NEW)
    assert u[0] == 4.0 and u[1] == mu                       # user 1 mean; unseen user -> global
    i = baselines.ItemMean().fit(TRAIN).predict(NEW)
    assert i[0] == pytest.approx(14 / 3) and i[2] == mu     # movie 1 mean; unseen movie -> global


def test_damped_bias_shrinks_to_global_for_unseen_and_is_finite():
    m = baselines.DampedBias().fit(TRAIN)
    p = m.predict(NEW)
    assert np.isfinite(p).all() and p[3] == pytest.approx(m.mu)   # unseen user & movie -> mu
    # heavy damping -> close to the global mean
    heavy = baselines.DampedBias(1e9, 1e9).fit(TRAIN).predict(NEW)
    assert np.allclose(heavy, TRAIN.rating.mean(), atol=1e-3)


def test_better_models_beat_global_mean_on_structured_data():
    rng = np.random.default_rng(0)
    users, movies = rng.integers(0, 50, 5000), rng.integers(0, 40, 5000)
    ub, ib = rng.normal(0, .7, 50), rng.normal(0, .7, 40)
    r = np.clip(np.round(3.5 + ub[users] + ib[movies] + rng.normal(0, .3, 5000)), 1, 5)
    df = pd.DataFrame({"user_id": users, "movie_id": movies, "rating": r})
    tr, va = df.iloc[:4000], df.iloc[4000:]
    score = lambda M: metrics.rmse(va.rating, M().fit(tr).predict(va))
    assert score(baselines.DampedBias) < score(baselines.ItemMean) < score(baselines.GlobalMean)


def test_popularity_recommender_orders_and_excludes():
    tr = pd.DataFrame({"user_id": range(6), "movie_id": [1, 1, 1, 2, 2, 3], "rating": [5, 5, 1, 5, 5, 5]})
    assert baselines.popularity_recommender(tr)(0, 3, set()) == [1, 2, 3]
    assert baselines.popularity_recommender(tr)(0, 2, {1}) == [2, 3]
    # positives only: movie 1 has 2 positives, 2 has 2 (tie broken stably), 3 has 1
    assert baselines.popularity_recommender(tr, positives_only=True)(0, 3, set())[-1] == 3
