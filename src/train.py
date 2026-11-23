"""Train a PyTorch matrix-factorisation model and a LightGBM model; compare both with the baselines on VALIDATION.

Data discipline
  * Reads only data/processed/{train,val}.csv (hashes checked against data/split_manifest.json).
    data/holdout/test.csv is never opened here - it is for the final evaluation only.
  * Every feature is computed from TRAIN rows only. Label-derived features (user/item/user-genre rating stats) use
    out-of-fold statistics for the training rows (a row never sees its own rating or its fold's ratings) and
    full-train statistics for validation rows. Static side info (users.dat / movies.dat) is not label-derived.
  * Validation is used for early stopping / model selection, as intended by the split.

Usage: python src/train.py [--out artifacts] [--skip-mf] [--skip-lgbm] [--epochs 40] [--no-require-beat]
Exit code is 1 when a trained rating model does not beat the best validation baseline RMSE
(that is the acceptance criterion), so the script can gate CI.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch  # keep torch BEFORE lightgbm: the reverse order loads two OpenMP runtimes and segfaults on macOS
import lightgbm as lgb  # noqa: E402
from torch import nn

import baselines
import metrics
import split_data

ROOT = Path(__file__).resolve().parents[1]
GENRES = ["Action", "Adventure", "Animation", "Children's", "Comedy", "Crime", "Documentary", "Drama", "Fantasy",
          "Film-Noir", "Horror", "Musical", "Mystery", "Romance", "Sci-Fi", "Thriller", "War", "Western"]
DAMP = 5.0       # shrinkage (pseudo-count) for label-derived means
N_FOLDS = 5
SEED = 0


# ---------------------------------------------------------------------------------------------------- data
def load_splits(manifest_path: Path = ROOT / "data" / "split_manifest.json"):
    man = json.loads(manifest_path.read_text())
    out = {}
    for name in ("train", "val"):  # test is deliberately not loaded
        f = man["files"][name]
        p = ROOT / f["path"]
        if split_data.sha256(p) != f["sha256"]:
            raise SystemExit(f"{name} does not match the frozen manifest hash - refusing to train.")
        out[name] = pd.read_csv(p)
    return out["train"], out["val"], man


def load_side_info():
    users = pd.read_csv(ROOT / "ml-1m/users.dat", sep="::", engine="python",
                        names=["user_id", "gender", "age", "occupation", "zip"])
    movies = pd.read_csv(ROOT / "ml-1m/movies.dat", sep="::", engine="python",
                         names=["movie_id", "title", "genres"], encoding="latin-1")
    movies["year"] = movies.title.str.extract(r"\((\d{4})\)\s*$")[0].astype(float)
    for g in GENRES:
        movies[f"g_{g}"] = movies.genres.str.split("|").map(lambda gs, g=g: int(g in gs))
    users["gender"] = (users.gender == "M").astype(int)
    return users[["user_id", "gender", "age", "occupation"]], movies


# ---------------------------------------------------------------------------------------------------- features
def _agg_cols(d: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({"s": d.rating.astype(float), "ss": d.rating.astype(float) ** 2,
                         "p": (d.rating >= metrics.POS_THRESHOLD).astype(float)})


def oof_stats(df: pd.DataFrame, keys: list, fold: np.ndarray) -> pd.DataFrame:
    """Per-row sums over the rows sharing `keys` that are NOT in the row's own fold (so never its own label)."""
    d = pd.concat([df[keys].reset_index(drop=True), _agg_cols(df).reset_index(drop=True)], axis=1)
    d["fold"] = fold
    out = pd.DataFrame(index=d.index)
    for c in ("s", "ss", "p"):
        out[c] = d.groupby(keys)[c].transform("sum") - d.groupby(keys + ["fold"])[c].transform("sum")
    out["n"] = d.groupby(keys)["s"].transform("size") - d.groupby(keys + ["fold"])["s"].transform("size")
    return out


def full_stats(df: pd.DataFrame, train: pd.DataFrame, keys: list) -> pd.DataFrame:
    """Per-row sums over ALL train rows sharing `keys` (for rows that are not part of train)."""
    t = pd.concat([train[keys].reset_index(drop=True), _agg_cols(train).reset_index(drop=True)], axis=1)
    tbl = t.groupby(keys).agg(s=("s", "sum"), ss=("ss", "sum"), p=("p", "sum"), n=("s", "size")).reset_index()
    m = df[keys].reset_index(drop=True).merge(tbl, on=keys, how="left").fillna(0.0)
    return m[["s", "ss", "p", "n"]]


def finish(stats: pd.DataFrame, mu: float, pos_mu: float, prefix: str) -> pd.DataFrame:
    n = stats.n.to_numpy()
    raw_mean = np.divide(stats.s, n, out=np.full(len(n), np.nan), where=n > 0)
    var = np.divide(stats.ss, n, out=np.full(len(n), np.nan), where=n > 1) - raw_mean ** 2
    return pd.DataFrame({f"{prefix}_mean": (stats.s + DAMP * mu) / (n + DAMP),
                         f"{prefix}_pos": (stats.p + DAMP * pos_mu) / (n + DAMP),
                         f"{prefix}_std": np.sqrt(np.clip(var, 0, None))})


def genre_long(df: pd.DataFrame, movies: pd.DataFrame) -> pd.DataFrame:
    """One row per (rating row, genre). `rid` is the position of the rating row in `df`."""
    g = movies[["movie_id", "genres"]].assign(genre=movies.genres.str.split("|")).explode("genre")[["movie_id", "genre"]]
    d = df[["user_id", "movie_id"] + (["rating"] if "rating" in df else [])].reset_index(drop=True)
    d["rid"] = np.arange(len(d))
    return d.merge(g, on="movie_id", how="left")


def build_features(df: pd.DataFrame, train: pd.DataFrame, users, movies, *, is_train: bool, ts_year=None):
    """Feature matrix for `df`. is_train=True -> out-of-fold label stats (df must be `train`); else full-train stats.
    ts_year: optional per-row year used for movie_age (defaults to the row's own timestamp year)."""
    mu, pos_mu = float(train.rating.mean()), float((train.rating >= metrics.POS_THRESHOLD).mean())
    rng = np.random.default_rng(SEED)
    fold = rng.integers(0, N_FOLDS, size=len(train)) if is_train else None
    feats = []
    for prefix, keys in (("u", ["user_id"]), ("i", ["movie_id"])):
        st = oof_stats(df, keys, fold) if is_train else full_stats(df, train, keys)
        feats.append(finish(st, mu, pos_mu, prefix))

    # label-free popularity counts (full train; counts carry no rating information)
    cnt_u, cnt_i = train.groupby("user_id").size(), train.groupby("movie_id").size()
    feats.append(pd.DataFrame({"u_cnt": df.user_id.map(cnt_u).fillna(0).to_numpy(),
                               "i_cnt": df.movie_id.map(cnt_i).fillna(0).to_numpy()}))

    # user x genre affinity: mean over the movie's genres of the user's (shrunk) mean rating in that genre
    gl = genre_long(df, movies)
    if is_train:
        gst = oof_stats(gl, ["user_id", "genre"], fold[gl.rid.to_numpy()])
    else:
        gst = full_stats(gl, genre_long(train, movies), ["user_id", "genre"])
    gf = finish(gst, mu, pos_mu, "ug")
    gf["rid"] = gl.rid.to_numpy()
    ug = gf.groupby("rid").agg(ug_mean=("ug_mean", "mean"), ug_pos=("ug_pos", "mean"))
    feats.append(ug.reindex(range(len(df))).reset_index(drop=True))

    side = df[["user_id", "movie_id"]].reset_index(drop=True)
    side = side.merge(users, on="user_id", how="left").merge(movies.drop(columns=["title", "genres"]), on="movie_id", how="left")
    year = (pd.to_datetime(df.timestamp, unit="s").dt.year.to_numpy() if ts_year is None else ts_year)
    side["movie_age"] = year - side.year
    feats.append(side.drop(columns=["user_id", "movie_id"]))
    return pd.concat(feats, axis=1)


# ---------------------------------------------------------------------------------------------------- MF (PyTorch)
class BiasedMF(nn.Module):
    """r_hat = mu + b_u + b_i + p_u . q_i ; index 0 is the 'unseen id' slot (frozen at zero)."""

    def __init__(self, n_users, n_items, dim, mu):
        super().__init__()
        self.P = nn.Embedding(n_users + 1, dim, padding_idx=0)
        self.Q = nn.Embedding(n_items + 1, dim, padding_idx=0)
        self.bu = nn.Embedding(n_users + 1, 1, padding_idx=0)
        self.bi = nn.Embedding(n_items + 1, 1, padding_idx=0)
        self.register_buffer("mu", torch.tensor(float(mu)))
        for e in (self.P, self.Q):
            nn.init.normal_(e.weight, 0, 0.05)
            e.weight.data[0].zero_()
        for e in (self.bu, self.bi):
            nn.init.zeros_(e.weight)

    def forward(self, u, i):
        return self.mu + self.bu(u).squeeze(-1) + self.bi(i).squeeze(-1) + (self.P(u) * self.Q(i)).sum(-1)

    def reg(self, u, i):
        return (self.P(u).pow(2).sum(-1) + self.Q(i).pow(2).sum(-1)).mean() * 1.0, \
               (self.bu(u).pow(2) + self.bi(i).pow(2)).mean()


class IdIndex:
    def __init__(self, ids):
        self.map = {int(v): k + 1 for k, v in enumerate(sorted(set(ids)))}

    def __len__(self):
        return len(self.map)

    def __call__(self, s: pd.Series) -> torch.Tensor:
        return torch.as_tensor(s.map(self.map).fillna(0).astype(int).to_numpy(), dtype=torch.long)


def train_mf(train, val, dim=48, lr=3e-3, lam=0.05, lam_b=0.01, epochs=40, batch=2048, patience=4, log=print,
             on_epoch=None):
    torch.manual_seed(SEED)
    uidx, midx = IdIndex(train.user_id), IdIndex(train.movie_id)
    u, i, y = uidx(train.user_id), midx(train.movie_id), torch.tensor(train.rating.to_numpy(), dtype=torch.float32)
    vu, vi = (uidx(val.user_id), midx(val.movie_id)) if val is not None else (None, None)
    model = BiasedMF(len(uidx), len(midx), dim, train.rating.mean())
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best, best_state, bad, history, best_epoch = (1e9, None, 0, [], 0)
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(y))
        for s in range(0, len(y), batch):
            b = perm[s:s + batch]
            pred = model(u[b], i[b])
            r_f, r_b = model.reg(u[b], i[b])
            loss = ((pred - y[b]) ** 2).mean() + lam * r_f + lam_b * r_b
            opt.zero_grad()
            loss.backward()
            opt.step()
        if val is None:  # fixed-epoch mode (retrain on train+val): no validation signal, no early stopping
            history.append(float("nan"))
            continue
        model.eval()
        with torch.no_grad():
            v = metrics.rmse(val.rating, model(vu, vi).numpy())
        history.append(v)
        log(f"  MF epoch {ep:2d}  val RMSE {v:.4f}")
        if on_epoch:
            on_epoch(ep, v)  # e.g. Optuna pruning hook
        if v < best - 1e-4:
            best, bad, best_epoch = v, 0, ep
            best_state = {k: t.clone() for k, t in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, uidx, midx, {"dim": dim, "lr": lr, "lam": lam, "lam_b": lam_b, "batch": batch, "best_val_rmse": best if val is not None else None,
                               "best_epoch": best_epoch if val is not None else epochs, "epochs_run": len(history)}


def mf_predict(model, uidx, midx, df):
    with torch.no_grad():
        return model(uidx(df.user_id), midx(df.movie_id)).numpy()


def mf_recommender(model, uidx, midx):
    items = np.array(sorted(midx.map, key=midx.map.get))      # movie ids in embedding order (index = pos + 1)
    with torch.no_grad():
        Q, bi = model.Q.weight[1:].numpy(), model.bi.weight[1:, 0].numpy()
    pos = {m: k for k, m in enumerate(items)}

    def recommend(user_id, k, exclude):
        ui = uidx.map.get(int(user_id), 0)
        with torch.no_grad():
            score = Q @ model.P.weight[ui].numpy() + bi
        score[[pos[m] for m in exclude if m in pos]] = -np.inf
        top = np.argpartition(-score, k)[:k]
        return [int(items[j]) for j in top[np.argsort(-score[top])]]

    return recommend


# ---------------------------------------------------------------------------------------------------- LightGBM
LGB_PARAMS = dict(objective="regression", metric="rmse", learning_rate=0.05, num_leaves=63, min_data_in_leaf=100,
                  feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, verbose=-1, seed=SEED,
                  num_threads=1)  # torch + multi-threaded LightGBM in one process segfaults (OpenMP clash); 1 thread is also deterministic


def lgbm_matrices(train, val, users, movies):
    """Feature matrices are independent of the model hyperparameters, so tuning builds them once."""
    return (build_features(train, train, users, movies, is_train=True),
            build_features(val, train, users, movies, is_train=False))


def train_lgbm(train, val, users, movies, params=None, rounds=3000, mats=None, log=print):
    """val=None -> train exactly `rounds` rounds (retrain on train+val); mats is then (Xtr, None)."""
    Xtr, Xva = mats if mats is not None else lgbm_matrices(train, val, users, movies)
    p = {**LGB_PARAMS, **(params or {})}
    dtr = lgb.Dataset(Xtr, train.rating.to_numpy(float))
    if val is None:
        booster = lgb.train(p, dtr, num_boost_round=rounds)
        info = {**{k: v for k, v in p.items() if k != "verbose"}, "best_iteration": rounds,
                "features": list(Xtr.columns)}
        return booster, None, info
    dva = lgb.Dataset(Xva, val.rating.to_numpy(float), reference=dtr)
    booster = lgb.train(p, dtr, num_boost_round=rounds, valid_sets=[dva],
                        callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(100)])
    pred = booster.predict(Xva, num_iteration=booster.best_iteration, num_threads=1)
    info = {**{k: v for k, v in p.items() if k != "verbose"}, "best_iteration": booster.best_iteration,
            "features": list(Xtr.columns)}
    return booster, pred, info


def lgbm_recommender(booster, train, val, users, movies, n_cand=300):
    """Re-rank the n_cand most popular unseen movies per user (scoring the full catalogue per user is wasteful)."""
    pop = train.groupby("movie_id").size().sort_values(ascending=False, kind="stable").index.to_numpy()
    seen = train.groupby("user_id")["movie_id"].apply(set)
    relevant_users = val[val.rating >= metrics.POS_THRESHOLD].user_id.unique()
    last_year = pd.to_datetime(train.groupby("user_id").timestamp.max(), unit="s").dt.year
    pairs = []
    for u in relevant_users:
        s = seen.get(u, set())
        pairs.append(pd.DataFrame({"user_id": u, "movie_id": [m for m in pop if m not in s][:n_cand]}))
    pairs = pd.concat(pairs, ignore_index=True)
    X = build_features(pairs.assign(timestamp=0), train, users, movies, is_train=False,
                       ts_year=pairs.user_id.map(last_year).to_numpy())
    pairs["score"] = booster.predict(X, num_iteration=booster.best_iteration, num_threads=1)
    ranked = {u: g.sort_values("score", ascending=False).movie_id.tolist() for u, g in pairs.groupby("user_id")}
    return lambda user_id, k, exclude: ranked.get(user_id, [])[:k]


# ---------------------------------------------------------------------------------------------------- main
def main():
    global DAMP
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "artifacts"))
    ap.add_argument("--skip-mf", action="store_true")
    ap.add_argument("--skip-lgbm", action="store_true")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--no-require-beat", action="store_true")
    ap.add_argument("--config", default=str(ROOT / "configs" / "best.json"),
                    help="tuned hyperparameters written by tune.py (ignored if the file does not exist)")
    a = ap.parse_args()
    cfg_path = Path(a.config)
    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
    print(f"hyperparameters: {cfg_path.name if cfg else 'defaults'}")
    DAMP = cfg.get("damp", DAMP)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    train, val, man = load_splits()
    users, movies = load_side_info()
    print(f"train {len(train):,} rows | val {len(val):,} rows")

    # baselines (the bar to beat)
    rating = {}
    for name, M in (("global mean", baselines.GlobalMean), ("user mean", baselines.UserMean),
                    ("item mean", baselines.ItemMean), ("user+item bias (damped)", baselines.DampedBias)):
        rating[name] = metrics.rating_metrics(val.rating, M().fit(train).predict(val))
    ranking = {"most popular": metrics.evaluate_ranking(baselines.popularity_recommender(train), train, val),
               "most popular (positives)": metrics.evaluate_ranking(
                   baselines.popularity_recommender(train, positives_only=True), train, val)}
    best_name = min(rating, key=lambda k: rating[k]["rmse"])
    bar = rating[best_name]["rmse"]
    print(f"best baseline RMSE: {bar:.4f} ({best_name})")

    models, hparams = {}, {}
    if not a.skip_mf:
        print("training MF (PyTorch)")
        mf, uidx, midx, hparams["mf"] = train_mf(train, val, epochs=a.epochs, **cfg.get("mf", {}))
        rating["MF (PyTorch)"] = metrics.rating_metrics(val.rating, mf_predict(mf, uidx, midx, val))
        ranking["MF (PyTorch)"] = metrics.evaluate_ranking(mf_recommender(mf, uidx, midx), train, val)
        torch.save({"state": mf.state_dict(), "users": uidx.map, "movies": midx.map, "hparams": hparams["mf"]},
                   out / "mf.pt")
        models["MF (PyTorch)"] = None
    if not a.skip_lgbm:
        print("training LightGBM")
        booster, pred, hparams["lgbm"] = train_lgbm(train, val, users, movies, **cfg.get("lgbm", {}))
        rating["LightGBM"] = metrics.rating_metrics(val.rating, pred)
        ranking["LightGBM (re-rank top-300 popular)"] = metrics.evaluate_ranking(
            lgbm_recommender(booster, train, val, users, movies), train, val)
        booster.save_model(str(out / "lgbm.txt"), num_iteration=booster.best_iteration)
        models["LightGBM"] = None

    report = {"split_manifest_sha256": {k: man["files"][k]["sha256"] for k in ("train", "val")},
              "evaluated_on": "val", "rating": rating, "ranking": ranking, "hyperparameters": hparams,
              "best_baseline": {"name": best_name, "rmse": bar}}
    (out / "metrics.json").write_text(json.dumps(report, indent=2))

    print("\nvalidation RMSE / MAE")
    print(pd.DataFrame(rating).T.round(4).to_string())
    print("\nvalidation ranking")
    print(pd.DataFrame(ranking).T.round(4).to_string())

    failed = [m for m in models if rating[m]["rmse"] >= bar]
    for m in models:
        print(f"{'PASS' if m not in failed else 'FAIL'}: {m} RMSE {rating[m]['rmse']:.4f} vs baseline {bar:.4f}")
    print(f"done in {time.time() - t0:.0f}s -> {out}")
    if failed and not a.no_require_beat:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
