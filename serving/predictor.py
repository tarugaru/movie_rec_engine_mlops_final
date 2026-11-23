"""Real predictor for the API: LightGBM rating model + train-only feature lookups + global-mean fallback.

No torch import here, so the serving image stays small. Only `lightgbm`, `numpy` and `pandas` are needed.

How a request is answered
  1. Unknown user and/or movie (never seen in the ratings the model was fit on) -> global mean, `fallback=True`,
     reason `unknown_user` / `unknown_movie` / `unknown_user_and_movie`. The model is not called.
  2. Otherwise the features are resolved by lookup (demographics from users.dat, genres and year from movies.dat,
     rating statistics from the train ratings), the request's `overrides` are applied on top, and the booster scores
     them.

`serve_features` is what the monitoring code sees in `request_log.inputs_json`. It uses the same names and units as
`monitoring/schema.py` (raw mean ratings, "F"/"M" gender, `g_<Genre>` flags). The booster wants the shrunk means and
the integer gender that `src/train.py` builds, so `_model_matrix` converts between the two. A parity test
(tests/test_predictor.py) checks that this reproduces `train.build_features` row for row, so serving cannot drift away
from training.

/recommend: the `n_cand` most popular movies the user has not rated, re-ranked by the model (strategy
`popular_rerank`). That is the better of the two model-based strategies on validation NDCG@10 (see the plan, notes).
Unknown users get the most-popular list (strategy `popular`, fallback).
"""
import json
import hashlib
import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from .app_types import Prediction, Recommendations
from .schemas import GENRES, Recommendation

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
DAMP = 5.0           # must equal src/train.py DAMP (parity test enforces this)
POS_THRESHOLD = 4    # a rating >= this is a "positive" (src/metrics.py POS_THRESHOLD; parity test enforces this)
N_CANDIDATES = 300   # same candidate pool size as src/train.py lgbm_recommender
GENRE_COLS = [f"g_{g}" for g in GENRES]


# ------------------------------------------------------------------------------------------------ data loading
def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_side_info(root: Path = ROOT):
    """users (user_id, gender 'F'/'M', age, occupation) and movies (movie_id, title, movie_year, g_* flags)."""
    users = pd.read_csv(root / "ml-1m/users.dat", sep="::", engine="python",
                        names=["user_id", "gender", "age", "occupation", "zip"])[
        ["user_id", "gender", "age", "occupation"]]
    movies = pd.read_csv(root / "ml-1m/movies.dat", sep="::", engine="python",
                         names=["movie_id", "title", "genres"], encoding="latin-1")
    movies["movie_year"] = movies.title.str.extract(r"\((\d{4})\)\s*$")[0].astype(float)
    for g in GENRES:
        movies[f"g_{g}"] = movies.genres.str.split("|").map(lambda gs, g=g: int(g in gs))
    return users, movies.drop(columns=["genres"])


def load_train_ratings(root: Path = ROOT, name: str = "train") -> pd.DataFrame:
    """Ratings the model was fit on, hash-checked against the split manifest. Never opens the test file."""
    if name == "test":
        raise ValueError("serving must not read the held-out test file")
    manifest = json.loads((root / "data" / "split_manifest.json").read_text())
    info = manifest["files"][name]
    path = root / info["path"]
    if sha256_file(path) != info["sha256"]:
        raise RuntimeError(f"{name} does not match the frozen split manifest hash")
    return pd.read_csv(path)


# ------------------------------------------------------------------------------------------------- the predictor
class LightGBMPredictor:
    model_loaded = True

    def __init__(self, booster, ratings: pd.DataFrame, users: pd.DataFrame, movies: pd.DataFrame,
                 model_version: str = "local", n_candidates: int = N_CANDIDATES):
        """`ratings` must be exactly the rows the booster's label-derived features were computed from."""
        self.booster = booster
        self.model_version = model_version
        self.n_candidates = n_candidates
        self.feature_names = list(booster.feature_name())

        r = ratings
        self.global_mean = float(r.rating.mean())
        self._pos_mu = float((r.rating >= POS_THRESHOLD).mean())

        # per-user and per-item sums -> raw mean, shrunk mean, shrunk positive rate, std, count
        self._user = self._stats(r, "user_id")
        self._item = self._stats(r, "movie_id")

        # user x genre shrunk means, dense (users x 18); an unseen (user, genre) pair shrinks to the global value
        self._uidx = {int(u): k for k, u in enumerate(self._user.index)}
        self._ug_mean, self._ug_pos = self._user_genre_tables(r, movies)

        users = users.drop_duplicates("user_id").set_index("user_id")
        movies = movies.drop_duplicates("movie_id").set_index("movie_id")
        self._users, self._movies = users, movies
        self._titles = movies["title"].to_dict() if "title" in movies else {}
        self._user_year = pd.to_datetime(r.groupby("user_id").timestamp.max(), unit="s").dt.year.to_dict()

        counts = r.groupby("movie_id").size().sort_values(ascending=False, kind="stable")
        self._popular_ids = [int(m) for m in counts.index]
        self._seen = r.groupby("user_id")["movie_id"].apply(set).to_dict()

    # -- statistics ---------------------------------------------------------------------------------------
    def _stats(self, r: pd.DataFrame, key: str) -> pd.DataFrame:
        d = pd.DataFrame({key: r[key], "s": r.rating.astype(float), "ss": r.rating.astype(float) ** 2,
                          "p": (r.rating >= POS_THRESHOLD).astype(float)})
        t = d.groupby(key).agg(s=("s", "sum"), ss=("ss", "sum"), p=("p", "sum"), n=("s", "size"))
        mean = t.s / t.n
        var = (t.ss / t.n - mean ** 2).where(t.n > 1)  # NaN for a single rating, like train.finish
        t["raw_mean"] = mean
        t["std"] = np.sqrt(var.clip(lower=0))
        t["pos"] = (t.p + DAMP * self._pos_mu) / (t.n + DAMP)
        return t

    def _user_genre_tables(self, r: pd.DataFrame, movies: pd.DataFrame):
        mu, pos_mu = self.global_mean, self._pos_mu
        flags = movies.drop_duplicates("movie_id").set_index("movie_id")[GENRE_COLS]
        m = r[["user_id", "movie_id", "rating"]].join(flags, on="movie_id")
        m = m.dropna(subset=GENRE_COLS[:1])  # ratings of movies missing from movies.dat carry no genre
        pos = (m.rating >= POS_THRESHOLD).astype(float)
        n_u = len(self._uidx)
        mean = np.full((n_u, len(GENRES)), mu)
        posr = np.full((n_u, len(GENRES)), pos_mu)
        rows = m.user_id.map(self._uidx).to_numpy()
        for j, col in enumerate(GENRE_COLS):
            f = m[col].to_numpy(dtype=float)
            s = np.bincount(rows, weights=f * m.rating.to_numpy(float), minlength=n_u)
            p = np.bincount(rows, weights=f * pos.to_numpy(), minlength=n_u)
            n = np.bincount(rows, weights=f, minlength=n_u)
            mean[:, j] = (s + DAMP * mu) / (n + DAMP)
            posr[:, j] = (p + DAMP * pos_mu) / (n + DAMP)
        return mean, posr

    # -- features -----------------------------------------------------------------------------------------
    def knows_user(self, user_id: int) -> bool:
        return int(user_id) in self._uidx

    def knows_movie(self, movie_id: int) -> bool:
        return int(movie_id) in self._item.index

    def serve_features(self, user_id: int, movie_ids, overrides: Optional[dict] = None) -> pd.DataFrame:
        """One row per movie in the monitoring/API vocabulary (raw means, 'F'/'M', g_* flags), overrides applied.
        Columns the lookup cannot fill (user not in users.dat, ...) are left out unless an override supplies them."""
        movie_ids = [int(m) for m in movie_ids]
        out = pd.DataFrame(index=range(len(movie_ids)))
        mv = self._movies.reindex(movie_ids)
        known = mv.index.isin(self._movies.index)
        u = self._users.loc[user_id] if user_id in self._users.index else None
        if u is not None:
            out["gender"], out["age"], out["occupation"] = u.gender, int(u.age), int(u.occupation)
        if known.any():
            out["movie_year"] = mv.movie_year.to_numpy()
            for c in GENRE_COLS:
                out[c] = mv[c].to_numpy()
        if self.knows_user(user_id):
            ur = self._user.loc[user_id]
            out["user_mean_rating"], out["user_rating_count"] = float(ur.raw_mean), int(ur.n)
        else:
            out["user_mean_rating"], out["user_rating_count"] = self.global_mean, 0
        it = self._item.reindex(movie_ids)
        out["item_mean_rating"] = it.raw_mean.fillna(self.global_mean).to_numpy()
        out["item_rating_count"] = it.n.fillna(0).astype(int).to_numpy()

        for key, value in (overrides or {}).items():
            if key == "genres":
                for g in GENRES:
                    out[f"g_{g}"] = int(g in value)
            else:
                out[key] = value
        return out

    def _model_matrix(self, user_id: int, f: pd.DataFrame, item_pos, item_std) -> pd.DataFrame:
        """serve_features -> the exact columns src/train.py build_features(is_train=False) gives the booster.
        The shrunk positive rate and std of an item are not overridable, so they come in separately."""
        mu = self.global_mean
        X = pd.DataFrame(index=f.index)
        ur = self._user.loc[user_id]
        n_u = f.user_rating_count.to_numpy(float)
        X["u_mean"] = (f.user_mean_rating.to_numpy(float) * n_u + DAMP * mu) / (n_u + DAMP)
        X["u_pos"], X["u_std"] = float(ur["pos"]), float(ur["std"])
        n_i = f.item_rating_count.to_numpy(float)
        X["i_mean"] = (f.item_mean_rating.to_numpy(float) * n_i + DAMP * mu) / (n_i + DAMP)
        X["i_pos"], X["i_std"] = item_pos, item_std
        X["u_cnt"], X["i_cnt"] = n_u, n_i

        flags = f[GENRE_COLS].to_numpy(float)
        k = flags.sum(1)
        ui = self._uidx[user_id]
        with np.errstate(invalid="ignore", divide="ignore"):
            X["ug_mean"] = np.where(k > 0, flags @ self._ug_mean[ui] / k, np.nan)
            X["ug_pos"] = np.where(k > 0, flags @ self._ug_pos[ui] / k, np.nan)

        X["gender"] = (f.gender == "M").astype(int).to_numpy()
        X["age"], X["occupation"], X["year"] = f.age.to_numpy(), f.occupation.to_numpy(), f.movie_year.to_numpy(float)
        for c in GENRE_COLS:
            X[c] = f[c].to_numpy()
        X["movie_age"] = self._user_year[user_id] - X["year"]
        return X[self.feature_names]

    def model_matrix(self, user_id: int, movie_ids, overrides: Optional[dict] = None):
        """(booster input, serve_features) for one known user and a list of known movies."""
        f = self.serve_features(user_id, movie_ids, overrides)
        it = self._item.reindex([int(m) for m in movie_ids])
        return self._model_matrix(int(user_id), f, it.pos.to_numpy(), it["std"].to_numpy()), f

    def _score(self, user_id: int, movie_ids, overrides=None):
        X, f = self.model_matrix(user_id, movie_ids, overrides)
        raw = self.booster.predict(X, num_iteration=self.booster.best_iteration or None, num_threads=1)
        return np.clip(raw, 1.0, 5.0), f

    # -- the Predictor protocol ----------------------------------------------------------------------------
    def predict(self, user_id: int, movie_id: int, overrides: Optional[dict]) -> Prediction:
        reason = self._fallback_reason(self.knows_user(user_id), self.knows_movie(movie_id))
        if reason:
            f = self.serve_features(user_id, [movie_id], overrides).iloc[0].to_dict()
            return Prediction(self.global_mean, self.model_version, _jsonable(f), fallback=True,
                              fallback_reason=reason)
        score, f = self._score(user_id, [movie_id], overrides)
        return Prediction(float(score[0]), self.model_version, _jsonable(f.iloc[0].to_dict()))

    def recommend(self, user_id: int, n: int) -> Recommendations:
        if not self.knows_user(user_id):
            return self._popular(user_id, n, "unknown_user")
        seen = self._seen.get(user_id, set())
        cands = [m for m in self._popular_ids if m not in seen][:self.n_candidates]
        score, _ = self._score(user_id, cands)
        top = np.argsort(-score, kind="stable")[:n]
        items = [Recommendation(movie_id=cands[j], predicted_rating=float(score[j]), title=self._titles.get(cands[j]))
                 for j in top]
        return Recommendations(items, self.model_version, "popular_rerank",
                               {"user_id": user_id, "n": n, "n_candidates": len(cands)})

    def _popular(self, user_id: int, n: int, reason: str) -> Recommendations:
        top = self._popular_ids[:n]
        mean = self._item.raw_mean
        items = [Recommendation(movie_id=m, predicted_rating=float(np.clip(mean[m], 1.0, 5.0)),
                                title=self._titles.get(m)) for m in top]
        return Recommendations(items, self.model_version, "popular", {"user_id": user_id, "n": n},
                               fallback=True, fallback_reason=reason)

    @staticmethod
    def _fallback_reason(knows_user: bool, knows_movie: bool) -> Optional[str]:
        if knows_user and knows_movie:
            return None
        return "unknown_user_and_movie" if not (knows_user or knows_movie) else (
            "unknown_movie" if knows_user else "unknown_user")


_INT_KEYS = {"age", "occupation", "movie_year", "user_rating_count", "item_rating_count", *GENRE_COLS}


def _jsonable(d: dict) -> dict:
    """numpy scalars -> plain JSON values; NaN -> None; integer-valued features back to int (pandas made them float)."""
    out = {}
    for k, v in d.items():
        if isinstance(v, np.generic):
            v = v.item()
        if isinstance(v, float):
            v = None if np.isnan(v) else (int(v) if k in _INT_KEYS else v)
        out[k] = v
    return out


# ----------------------------------------------------------------------------------------------- default loader
def load_default_predictor(artifacts_dir=None, root: Path = ROOT) -> LightGBMPredictor:
    """Load artifacts/lgbm.txt plus the train ratings. Raises FileNotFoundError when the model is missing."""
    import lightgbm as lgb
    artifacts_dir = Path(artifacts_dir or ROOT / "artifacts")
    model_path = artifacts_dir / "lgbm.txt"
    if not model_path.exists():
        raise FileNotFoundError(f"{model_path} not found - run `python src/train.py` first")
    booster = lgb.Booster(model_file=str(model_path))
    users, movies = load_side_info(root)
    return LightGBMPredictor(booster, load_train_ratings(root), users, movies, model_version="local-lgbm")
