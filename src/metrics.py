"""Final evaluation metrics (fixed for the whole project).

Rating prediction (the /predict endpoint)
  PRIMARY   RMSE  - sqrt(mean((pred - rating)^2)), predictions clipped to [1, 5]
  SECONDARY MAE
  Rows whose user or movie is unseen in training are still scored (the model must fall back to a prior);
  report their share with `coverage_report`.

Top-N ranking (the /recommend endpoint)
  PRIMARY   NDCG@10   binary relevance, relevant = held-out rating >= 4
  SECONDARY Recall@10, Precision@10, HitRate@10
  Candidates for a user = every catalog movie the user has NOT rated in the history given
  (train for validation, train+val for the final test). Users with no relevant held-out item are skipped.

Monitoring reuses the same RMSE/MAE on live labelled data, so the numbers stay comparable.
"""
from typing import Callable, Iterable

import numpy as np
import pandas as pd

RATING_MIN, RATING_MAX = 1.0, 5.0
POS_THRESHOLD = 4.0
K = 10


# ---- rating prediction -------------------------------------------------------------------------
def clip(pred) -> np.ndarray:
    return np.clip(np.asarray(pred, dtype=float), RATING_MIN, RATING_MAX)


def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(np.mean((clip(y_pred) - np.asarray(y_true, dtype=float)) ** 2)))


def mae(y_true, y_pred) -> float:
    return float(np.mean(np.abs(clip(y_pred) - np.asarray(y_true, dtype=float))))


def rating_metrics(y_true, y_pred) -> dict:
    return {"rmse": rmse(y_true, y_pred), "mae": mae(y_true, y_pred)}


def coverage_report(train: pd.DataFrame, eval_df: pd.DataFrame) -> dict:
    return {"unseen_user_pct": 100 * float((~eval_df.user_id.isin(train.user_id)).mean()),
            "unseen_movie_pct": 100 * float((~eval_df.movie_id.isin(train.movie_id)).mean())}


# ---- top-N ranking -------------------------------------------------------------------------------
def ndcg_at_k(ranked: list, relevant: set, k: int = K) -> float:
    dcg = sum(1.0 / np.log2(i + 2) for i, it in enumerate(ranked[:k]) if it in relevant)
    ideal = sum(1.0 / np.log2(i + 2) for i in range(min(len(relevant), k)))
    return dcg / ideal if ideal else 0.0


def ranking_metrics(ranked: list, relevant: set, k: int = K) -> dict:
    hits = len(set(ranked[:k]) & relevant)
    return {"ndcg": ndcg_at_k(ranked, relevant, k), "recall": hits / len(relevant),
            "precision": hits / k, "hit_rate": float(hits > 0)}


def evaluate_ranking(recommend: Callable[[int, int, set], Iterable[int]], history: pd.DataFrame,
                     heldout: pd.DataFrame, k: int = K, threshold: float = POS_THRESHOLD) -> dict:
    """recommend(user_id, k, exclude_movie_ids) -> ranked movie ids (best first).
    `history` = ratings the model may see (already used as exclusions); `heldout` = val or test rows."""
    seen = history.groupby("user_id")["movie_id"].apply(set)
    relevant = heldout[heldout.rating >= threshold].groupby("user_id")["movie_id"].apply(set)
    rows = [ranking_metrics(list(recommend(u, k, seen.get(u, set())))[:k], rel, k) for u, rel in relevant.items()]
    out = pd.DataFrame(rows).mean().to_dict()
    return {f"{m}@{k}": float(v) for m, v in out.items()} | {"users_evaluated": len(rows)}
