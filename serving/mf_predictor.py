"""Matrix-factorization predictor and the model loader (MLflow registry, local file, stub) used by the container.

The LightGBM predictor from Week 2 is in serving/predictor.py; this one serves the selected model (MF, see
configs/best.json). Both implement the Predictor protocol in serving/app_types.py.

Model:    biased MF, r_hat = mu + b_u + b_i + p_u . q_i, trained by src/final_train.py on train+val and saved as
          `mf.pt` (state dict + user/movie id maps). We read it once at startup and score with numpy, so the API
          does not need a PyTorch forward pass.
Source:   the MLflow registry (`models:/movie-rating@production`), or a local `mf.pt` if the registry is down or
          nothing is registered yet. See `load_predictor`.
Fallback: a user or movie the model never saw gets the global mean with `fallback=True` (docs/api_contract.md),
          instead of the zero-embedding prediction src/train.py would produce.
Features: the model itself only uses the IDs. We still resolve the full feature row (demographics, genres, year,
          shrunk user/item rating stats, overrides applied) because that row is what gets written to the request
          log and what Evidently monitors. Column names and the shrinkage match monitoring/data_io.py.
"""
from __future__ import annotations

import json
import logging
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from .app import StubPredictor
from .app_types import Prediction, Recommendations
from .schemas import GENRES, RATING_RANGE, Recommendation

log = logging.getLogger("serving.predictor")

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_URI = "models:/movie-rating@production"
SEMVER_TAG = "semver"                      # tag on the registered model version, e.g. "v1.0.0"
CHECKPOINT_NAME = "mf.pt"
STRATEGIES = ("popular_rerank", "mf_rank", "popular")
N_CANDIDATES = 300                         # popular_rerank scores this many most-popular unseen movies


# ---------------------------------------------------------------------------------------------- lookups
@dataclass
class Lookups:
    users: dict          # user_id -> {"gender", "age", "occupation"}
    movies: dict         # movie_id -> {"title", "movie_year", "genres"}
    user_stats: dict     # user_id -> (shrunk mean rating, rating count), from train only (as the monitor does)
    item_stats: dict     # movie_id -> (shrunk mean rating, rating count)
    seen: dict           # user_id -> set of movie_ids already rated (train + val); never recommended again
    popular: list        # movie_ids by rating count, most popular first (train + val)
    mu: float            # train mean rating, the shrinkage target and the stats value for unseen ids


def _sha256(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_split(name: str, root: Path) -> pd.DataFrame:
    path = root / "data" / "processed" / f"{name}.csv"
    manifest = root / "data" / "split_manifest.json"
    if manifest.exists():  # same hash check as training: refuse a split that no longer matches the manifest
        expected = json.loads(manifest.read_text())["files"][name]["sha256"]
        if _sha256(path) != expected:
            raise RuntimeError(f"{path} does not match the split manifest hash")
    return pd.read_csv(path)


def load_damp(root: Path = ROOT) -> float:
    try:
        return float(json.loads((root / "configs" / "best.json").read_text()).get("damp", 5.0))
    except FileNotFoundError:
        return 5.0


def build_lookups(root: Path = ROOT, damp: Optional[float] = None) -> Lookups:
    damp = load_damp(root) if damp is None else damp
    train, val = _read_split("train", root), _read_split("val", root)
    users = pd.read_csv(root / "ml-1m/users.dat", sep="::", engine="python",
                        names=["user_id", "gender", "age", "occupation", "zip"])
    movies = pd.read_csv(root / "ml-1m/movies.dat", sep="::", engine="python", encoding="latin-1",
                         names=["movie_id", "title", "genres"])
    return lookups_from_frames(train, val, users, movies, damp)


def lookups_from_frames(train: pd.DataFrame, val: pd.DataFrame, users: pd.DataFrame, movies: pd.DataFrame,
                        damp: float) -> Lookups:
    mu = float(train.rating.mean())

    def stats(key):  # shrunk mean toward mu: (sum + damp * mu) / (n + damp), same formula as monitoring/data_io.py
        g = train.groupby(key).rating.agg(["sum", "count"])
        mean = (g["sum"] + damp * mu) / (g["count"] + damp)
        return {int(k): (float(m), int(c)) for k, m, c in zip(g.index, mean, g["count"])}

    movie_year = movies.title.str.extract(r"\((\d{4})\)\s*$")[0]
    movie_info = {int(r.movie_id): {"title": r.title, "movie_year": None if pd.isna(y) else int(y),
                                    "genres": [g for g in r.genres.split("|") if g in GENRES]}
                  for r, y in zip(movies.itertuples(), movie_year)}
    user_info = {int(r.user_id): {"gender": r.gender, "age": int(r.age), "occupation": int(r.occupation)}
                 for r in users.itertuples()}
    both = pd.concat([train[["user_id", "movie_id"]], val[["user_id", "movie_id"]]])
    seen = {int(u): set(map(int, m)) for u, m in both.groupby("user_id").movie_id}
    popular = [int(m) for m in both.movie_id.value_counts().index]  # value_counts is count-desc, ties stable
    return Lookups(user_info, movie_info, stats("user_id"), stats("movie_id"), seen, popular, mu)


# ------------------------------------------------------------------------------------------------ model
@dataclass
class MFWeights:
    P: np.ndarray        # (n_users + 1, dim); row 0 is the unseen-id slot
    Q: np.ndarray
    bu: np.ndarray       # (n_users + 1,)
    bi: np.ndarray
    mu: float
    users: dict          # user_id -> row
    movies: dict


def load_checkpoint(path) -> MFWeights:
    import torch
    ck = torch.load(path, map_location="cpu", weights_only=True)
    s = {k: v.detach().cpu().numpy() for k, v in ck["state"].items()}
    return MFWeights(P=s["P.weight"], Q=s["Q.weight"], bu=s["bu.weight"][:, 0], bi=s["bi.weight"][:, 0],
                     mu=float(s["mu"]), users={int(k): int(v) for k, v in ck["users"].items()},
                     movies={int(k): int(v) for k, v in ck["movies"].items()})


class MFPredictor:
    model_loaded = True

    def __init__(self, weights: MFWeights, lookups: Lookups, model_version: str,
                 strategy: str = "popular_rerank", n_candidates: int = N_CANDIDATES):
        if strategy not in STRATEGIES:
            raise ValueError(f"strategy must be one of {STRATEGIES}")
        self.w, self.lk, self.model_version = weights, lookups, model_version
        self.strategy, self.n_candidates = strategy, n_candidates

    # -- scoring
    def _score(self, user_row: int, movie_rows: np.ndarray) -> np.ndarray:
        w = self.w
        raw = w.mu + w.bu[user_row] + w.bi[movie_rows] + w.Q[movie_rows] @ w.P[user_row]
        return np.clip(raw, *RATING_RANGE)

    # -- features (what the model "saw": looked-up values with the overrides applied)
    def _features(self, user_id: int, movie_id: int, overrides: Optional[dict]) -> dict:
        lk = self.lk
        f: dict = {"user_id": user_id, "movie_id": movie_id}
        f.update(lk.users.get(user_id, {}))
        movie = lk.movies.get(movie_id)
        if movie:
            f["movie_year"] = movie["movie_year"]
        u_mean, u_n = lk.user_stats.get(user_id, (lk.mu, 0))      # unseen ids: mu / count 0, as in the monitor
        i_mean, i_n = lk.item_stats.get(movie_id, (lk.mu, 0))
        f.update(user_mean_rating=u_mean, user_rating_count=u_n, item_mean_rating=i_mean, item_rating_count=i_n)
        genres = movie["genres"] if movie else None
        ov = dict(overrides or {})
        if "genres" in ov:
            genres = ov.pop("genres")
        f.update(ov)
        if genres is not None:
            f.update({f"g_{g}": int(g in genres) for g in GENRES})
        return f

    def predict(self, user_id: int, movie_id: int, overrides: Optional[dict]) -> Prediction:
        features = self._features(user_id, movie_id, overrides)
        u, m = self.w.users.get(user_id), self.w.movies.get(movie_id)
        if u is None or m is None:
            reason = ("unknown_user_and_movie" if u is None and m is None
                      else "unknown_user" if u is None else "unknown_movie")
            return Prediction(round(self.w.mu, 4), self.model_version, features, fallback=True, fallback_reason=reason)
        rating = float(self._score(u, np.array([m]))[0])
        return Prediction(round(rating, 4), self.model_version, features)

    def _recommendation(self, movie_id: int, rating: float) -> Recommendation:
        title = (self.lk.movies.get(movie_id) or {}).get("title")
        return Recommendation(movie_id=movie_id, predicted_rating=round(float(rating), 4), title=title)

    def recommend(self, user_id: int, n: int) -> Recommendations:
        u = self.w.users.get(user_id)
        features = {"user_id": user_id, "n": n}
        if u is None:  # cold start: most popular movies, shown with their shrunk mean rating
            top = [m for m in self.lk.popular if m in self.w.movies][:n]
            items = [self._recommendation(m, self.lk.item_stats.get(m, (self.lk.mu, 0))[0]) for m in top]
            return Recommendations(items, self.model_version, "popular", features,
                                   fallback=True, fallback_reason="unknown_user")
        seen = self.lk.seen.get(user_id, set())
        if self.strategy == "mf_rank":
            cands = [m for m in self.w.movies if m not in seen]
        else:
            cands = [m for m in self.lk.popular if m in self.w.movies and m not in seen]
            if self.strategy == "popular_rerank":
                cands = cands[:self.n_candidates]
        if not cands:  # the user has already rated everything we would consider
            return Recommendations([], self.model_version, self.strategy, features)
        scores = self._score(u, np.array([self.w.movies[m] for m in cands], dtype=int))
        if self.strategy == "popular":
            order = np.arange(len(cands))[:n]            # keep popularity order; MF score is just displayed
        else:
            order = np.argsort(-scores, kind="stable")[:n]
        items = [self._recommendation(cands[i], scores[i]) for i in order]
        return Recommendations(items, self.model_version, self.strategy, features)


# ------------------------------------------------------------------------------------------------ loading
def fetch_registry_checkpoint(model_uri: str, dest: str) -> tuple[Path, str]:
    """Download the registered model and return (path to mf.pt, model version string).

    Contract with the registering side: the model version's artifacts contain `mf.pt` exactly as written by
    src/final_train.py (at any depth, so a pyfunc `artifacts/` folder works), and the version carries a `semver`
    tag such as "v1.0.0". Without the tag the version is reported as "v<registry version number>".
    """
    import mlflow
    from mlflow.tracking import MlflowClient

    m = re.fullmatch(r"models:/([^@/]+)@([^@/]+)", model_uri)
    if not m:
        raise ValueError(f"expected models:/<name>@<alias>, got {model_uri!r}")
    mv = MlflowClient().get_model_version_by_alias(*m.groups())
    version = mv.tags.get(SEMVER_TAG) or f"v{mv.version}"
    local = Path(mlflow.artifacts.download_artifacts(artifact_uri=model_uri, dst_path=dest))
    found = sorted(local.rglob(CHECKPOINT_NAME))
    if not found:
        raise FileNotFoundError(f"{CHECKPOINT_NAME} not found in registered model {model_uri} (downloaded to {local})")
    return found[0], version


def load_predictor(source: Optional[str] = None, model_uri: Optional[str] = None, root: Path = ROOT):
    """Build the predictor for the app. Never raises: if nothing loads, returns the stub, which answers with the
    global mean, `fallback_reason=model_unavailable`, and `model_loaded=false` on /health.

    MODEL_SOURCE  registry: only the registry.   local: only a local mf.pt (MODEL_LOCAL_PATH).
                  auto (default): the registry, else the local file.
    MODEL_URI     default models:/movie-rating@production
    RECOMMEND_STRATEGY  popular_rerank (default) | mf_rank | popular
    """
    source = source or os.environ.get("MODEL_SOURCE", "auto")
    model_uri = model_uri or os.environ.get("MODEL_URI", DEFAULT_MODEL_URI)
    strategy = os.environ.get("RECOMMEND_STRATEGY", "popular_rerank")
    local_path = Path(os.environ.get("MODEL_LOCAL_PATH", root / "artifacts" / "final" / CHECKPOINT_NAME))

    resolved = None  # (checkpoint path, version)
    if source in ("registry", "auto"):
        try:
            tmp = tempfile.mkdtemp(prefix="registry-model-")
            resolved = fetch_registry_checkpoint(model_uri, tmp)
            log.info("loaded %s as %s", model_uri, resolved[1])
        except Exception as e:  # registry down, nothing registered yet, bad artifact...
            log.warning("could not load %s from the registry: %s", model_uri, e)
    if resolved is None and source in ("local", "auto") and local_path.exists():
        resolved = (local_path, "local")
        log.warning("serving the local checkpoint %s (model_version='local'), not a registered model", local_path)
    if resolved is None:
        log.error("no model available; serving the stub (every answer is a fallback)")
        return StubPredictor()
    try:
        return MFPredictor(load_checkpoint(resolved[0]), build_lookups(root), resolved[1], strategy=strategy)
    except Exception:
        log.exception("model files found but the predictor could not be built; serving the stub")
        return StubPredictor()
