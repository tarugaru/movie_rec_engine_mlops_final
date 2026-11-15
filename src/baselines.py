"""Simple baselines every real model must beat. Fit on train, score on val (never test while tuning).

Rating prediction: GlobalMean, UserMean, ItemMean, DampedBias (mu + b_i + b_u with shrinkage).
Top-N ranking:     popularity_recommender (plugs into metrics.evaluate_ranking).
Every rating model has fit(train) -> self and predict(df) -> np.ndarray, and falls back to a prior for unseen ids.
"""
import numpy as np
import pandas as pd


class GlobalMean:
    def fit(self, train: pd.DataFrame):
        self.mu = float(train.rating.mean())
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return np.full(len(df), self.mu)


class UserMean(GlobalMean):
    def fit(self, train):
        super().fit(train)
        self.means = train.groupby("user_id").rating.mean()
        return self

    def predict(self, df):
        return df.user_id.map(self.means).fillna(self.mu).to_numpy()


class ItemMean(GlobalMean):
    def fit(self, train):
        super().fit(train)
        self.means = train.groupby("movie_id").rating.mean()
        return self

    def predict(self, df):
        return df.movie_id.map(self.means).fillna(self.mu).to_numpy()


class DampedBias(GlobalMean):
    """r_hat = mu + b_i + b_u, each bias shrunk toward 0 by lam / (n + lam)."""

    def __init__(self, lam_item: float = 10, lam_user: float = 15):
        self.lam_item, self.lam_user = lam_item, lam_user

    def fit(self, train):
        super().fit(train)
        gi = train.groupby("movie_id").rating.agg(["sum", "count"])
        self.b_i = (gi["sum"] - self.mu * gi["count"]) / (gi["count"] + self.lam_item)
        resid = train.rating - self.mu - train.movie_id.map(self.b_i)
        gu = resid.groupby(train.user_id).agg(["sum", "count"])
        self.b_u = gu["sum"] / (gu["count"] + self.lam_user)
        return self

    def predict(self, df):
        return (self.mu + df.movie_id.map(self.b_i).fillna(0) + df.user_id.map(self.b_u).fillna(0)).to_numpy()


def popularity_recommender(train: pd.DataFrame, positives_only: bool = False):
    """Return recommend(user_id, k, exclude) -> top-k most-rated movies the user hasn't seen."""
    d = train[train.rating >= 4] if positives_only else train
    order = d.groupby("movie_id").size().sort_values(ascending=False, kind="stable").index.to_numpy()

    def recommend(user_id, k, exclude):
        out = []
        for m in order:
            if m not in exclude:
                out.append(int(m))
                if len(out) == k:
                    break
        return out

    return recommend
