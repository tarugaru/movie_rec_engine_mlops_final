import numpy as np
import pandas as pd
import pytest

import metrics


def test_rmse_mae_basic():
    assert metrics.rmse([3, 4], [3, 4]) == 0
    assert metrics.rmse([1, 5], [3, 3]) == pytest.approx(2.0)
    assert metrics.mae([1, 5], [2, 3]) == pytest.approx(1.5)
    assert metrics.rating_metrics([2], [4]) == {"rmse": 2.0, "mae": 2.0}


def test_predictions_are_clipped():
    assert metrics.rmse([5], [9]) == 0          # 9 -> 5
    assert metrics.rmse([1], [-3]) == 0         # -3 -> 1
    assert list(metrics.clip([0, 3, 6])) == [1, 3, 5]


def test_ndcg_known_values():
    assert metrics.ndcg_at_k([1, 2, 3], {1, 2}) == 1.0
    assert metrics.ndcg_at_k([7, 8, 9], {1}) == 0.0
    assert metrics.ndcg_at_k([9, 1, 8], {1}) == pytest.approx(1 / np.log2(3))
    # relevant at ranks 1 and 3, two relevant in total
    assert metrics.ndcg_at_k([1, 9, 2], {1, 2}) == pytest.approx((1 + 1 / np.log2(4)) / (1 + 1 / np.log2(3)))


def test_ndcg_edge_cases():
    assert metrics.ndcg_at_k([1], set()) == 0.0
    assert metrics.ndcg_at_k(list(range(20)), {15}) == 0.0           # hit beyond k ignored
    assert metrics.ndcg_at_k(list(range(20)), set(range(20))) == 1.0  # ideal capped at k


def test_ranking_metrics():
    m = metrics.ranking_metrics(list(range(10)), {0, 5, 50}, k=10)
    assert m["recall"] == pytest.approx(2 / 3) and m["precision"] == pytest.approx(0.2) and m["hit_rate"] == 1.0


def test_evaluate_ranking_excludes_history_and_skips_users_without_positives():
    history = pd.DataFrame({"user_id": [1, 1, 2, 3], "movie_id": [10, 11, 10, 10]})
    held = pd.DataFrame({"user_id": [1, 2, 3], "movie_id": [12, 13, 14], "rating": [5, 4, 2]})  # user 3: no positive
    seen_args = {}

    def recommend(u, k, exclude):
        seen_args[u] = set(exclude)
        return [12, 13][:k]

    out = metrics.evaluate_ranking(recommend, history, held, k=2)
    assert out["users_evaluated"] == 2 and set(seen_args) == {1, 2}
    assert seen_args[1] == {10, 11} and seen_args[2] == {10}
    # user1 relevant {12} ranked first -> 1.0; user2 relevant {13} ranked second -> 1/log2(3)
    assert out["ndcg@2"] == pytest.approx((1.0 + 1 / np.log2(3)) / 2)


def test_coverage_report():
    tr = pd.DataFrame({"user_id": [1, 2], "movie_id": [1, 2]})
    ev = pd.DataFrame({"user_id": [1, 3], "movie_id": [2, 9]})
    assert metrics.coverage_report(tr, ev) == {"unseen_user_pct": 50.0, "unseen_movie_pct": 50.0}
