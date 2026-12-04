"""RMSE and NDCG@10 under (natural) temporal drift, using TRAIN + VALIDATION only. The test set is never opened.

Rolling-origin backtest over each user's chronological history (train+val = the first 90% of every user's ratings):
  windows   W1..W4 = per-user history fractions [0.6,0.7) [0.7,0.8) [0.8,0.9) [0.9,1.0]
  STALE     fit once on fraction < 0.6, score every window  -> how performance decays with distance from the cutoff
  REFRESHED refit on everything before each window          -> what retraining recovers
  Models    MF (frozen hyperparameters, fixed epochs), damped user+item bias, global mean, most popular.
Also reports, per window, the mean rating / positive rate, share of unseen movies, and the prediction bias
(mean predicted - mean actual), which is the signature of concept drift: the model's mean stays put while ratings move.

Then a within-user regression separates the two things that move together over a user's history:
  position  (how far into a user's own sequence a rating is)  vs  calendar time (when it was made).

Usage: python src/drift_analysis.py [--out artifacts/drift] [--epochs 10]
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")   # torch + LightGBM OpenMP clash on macOS (see train.py)
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import train as T                               # imports torch before lightgbm
import baselines
import metrics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = T.ROOT
WINDOWS = [(0.6, 0.7), (0.7, 0.8), (0.8, 0.9), (0.9, 1.0001)]
LABELS = ["W1 60-70%", "W2 70-80%", "W3 80-90%", "W4 90-100%"]
COL = {"MF": "#2a78d6", "Bias": "#eb6834", "Popular": "#1baf7a", "Global": "#8a8985"}


def load_full():
    tr, va, _ = T.load_splits()                 # hash-checked; test not loaded
    full = pd.concat([tr, va], ignore_index=True).sort_values(["user_id", "timestamp", "movie_id"], kind="stable")
    full = full.reset_index(drop=True)
    n = full.groupby("user_id").user_id.transform("size")
    full["r"] = (full.groupby("user_id").cumcount() + 0.5) / n          # position within the user's history, 0..1
    return full


def boot_rmse_ci(sq_err, users, n=1000, seed=0):
    """95% CI of RMSE, resampling users."""
    g = pd.Series(sq_err).groupby(users.to_numpy())
    s, c = g.sum().to_numpy(), g.size().to_numpy()
    idx = np.random.default_rng(seed).integers(0, len(s), size=(n, len(s)))
    r = np.sqrt(s[idx].sum(1) / c[idx].sum(1))
    return [float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))]


def rating_row(y, pred, users):
    p = metrics.clip(pred)
    se = (p - y) ** 2
    return {"rmse": float(np.sqrt(se.mean())), "rmse_ci95": boot_rmse_ci(se, users),
            "mae": float(np.abs(p - y).mean()), "bias": float((p - y).mean())}


def fit_models(fit, cfg, epochs):
    mf, uidx, midx, _ = T.train_mf(fit, None, epochs=epochs, log=lambda *_: None, **cfg["mf"])
    return {"mf": (mf, uidx, midx), "bias": baselines.DampedBias().fit(fit), "global": baselines.GlobalMean().fit(fit),
            "pop": baselines.popularity_recommender(fit), "fit": fit}


def predict(models, name, df):
    if name == "MF":
        return T.mf_predict(*models["mf"], df)
    return {"Bias": models["bias"], "Global": models["global"]}[name].predict(df)


def evaluate_window(models, window, history):
    y, u = window.rating.to_numpy(float), window.user_id
    seen_movies = set(models["fit"].movie_id)
    out = {"rating": {k: rating_row(y, predict(models, k, window), u) for k in ("MF", "Bias", "Global")},
           "unseen_movie_pct": float(100 * (~window.movie_id.isin(seen_movies)).mean()),
           "ranking": {"MF": metrics.evaluate_ranking(T.mf_recommender(*models["mf"]), history, window),
                       "Popular": metrics.evaluate_ranking(models["pop"], history, window)}}
    return out


def within_user_regression(full, n_boot=500, seed=0):
    """rating ~ position + calendar time, within user (user fixed effects by demeaning). Cluster bootstrap over users."""
    d = full[["user_id", "rating", "r", "timestamp"]].copy()
    d["days100"] = (d.timestamp - d.timestamp.min()) / 86400 / 100.0
    cols = ["r", "days100"]
    g = d.groupby("user_id")
    xd = d[cols] - g[cols].transform("mean")
    yd = d.rating - g.rating.transform("mean")
    # per-user sufficient statistics X'X (2x2) and X'y (2), so the user bootstrap is a weighted sum
    z = pd.DataFrame({"u": d.user_id.to_numpy(), "rr": xd.r ** 2, "rd": xd.r * xd.days100, "dd": xd.days100 ** 2,
                      "ry": xd.r * yd, "dy": xd.days100 * yd}).groupby("u").sum()
    sxx = np.stack([z.rr, z.rd, z.rd, z.dd], axis=1).reshape(-1, 2, 2)
    sxy = np.stack([z.ry, z.dy], axis=1)
    beta = np.linalg.solve(sxx.sum(0), sxy.sum(0))
    rng = np.random.default_rng(seed)
    w = rng.multinomial(len(sxy), np.ones(len(sxy)) / len(sxy), size=n_boot)
    boots = np.array([np.linalg.solve(np.tensordot(wi, sxx, 1), wi @ sxy) for wi in w])
    ci = np.percentile(boots, [2.5, 97.5], axis=0)
    span = (g.timestamp.max() - g.timestamp.min()) / 86400
    return {"per_unit": {"position_0_to_1": {"coef": float(beta[0]), "ci95": [float(ci[0, 0]), float(ci[1, 0])]},
                         "per_100_days": {"coef": float(beta[1]), "ci95": [float(ci[0, 1]), float(ci[1, 1])]}},
            "users_with_span_over_30_days_pct": float(100 * (span > 30).mean()),
            "users_within_one_day_pct": float(100 * (span <= 1).mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "artifacts" / "drift"))
    ap.add_argument("--epochs", type=int, default=10)
    a = ap.parse_args()
    t0, out = time.time(), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((ROOT / "configs" / "best.json").read_text())
    T.DAMP = cfg.get("damp", T.DAMP)
    full = load_full()
    print(f"train+val {len(full):,} rows, {full.user_id.nunique():,} users (test not loaded)")

    # ---- position profile (descriptive)
    full["decile"] = np.minimum((full.r * 10).astype(int), 9)
    prof = full.groupby("decile").agg(mean_rating=("rating", "mean"),
                                      positive_rate=("rating", lambda s: (s >= 4).mean()), rows=("rating", "size"))
    print("\nrating by position decile\n", prof.round(3).to_string())

    # ---- rolling-origin backtest
    cache, results = {}, {"windows": {}}
    for k, (lo, hi) in enumerate(WINDOWS):
        if lo not in cache:
            print(f"fitting models at origin {lo}"); cache[lo] = fit_models(full[full.r < lo], cfg, a.epochs)
    stale = cache[0.6]
    for k, (lo, hi) in enumerate(WINDOWS):
        window, history = full[(full.r >= lo) & (full.r < hi)], full[full.r < lo]
        print(f"scoring {LABELS[k]} ({len(window):,} rows)")
        res = {"rows": len(window), "users": int(window.user_id.nunique()), "mean_rating": float(window.rating.mean()),
               "positive_rate": float((window.rating >= 4).mean()),
               "positives_per_user": float((window.rating >= 4).groupby(window.user_id).sum().mean()),
               "stale": evaluate_window(stale, window, history), "refreshed": evaluate_window(cache[lo], window, history)}
        results["windows"][LABELS[k]] = res
    results["position_profile"] = prof.round(4).reset_index().to_dict(orient="records")
    results["within_user_regression"] = within_user_regression(full)
    results["config"] = {"mf": cfg["mf"], "epochs": a.epochs, "origins": [w[0] for w in WINDOWS],
                         "data": "train+val only (first 90% of each user's history); test never opened"}
    (out / "results.json").write_text(json.dumps(results, indent=2))

    # ---- table
    rows = []
    for lab, r in results["windows"].items():
        for mode in ("stale", "refreshed"):
            rows.append({"window": lab, "model": mode, "mean_rating": r["mean_rating"], "pos_rate": r["positive_rate"],
                         "MF_rmse": r[mode]["rating"]["MF"]["rmse"], "Bias_rmse": r[mode]["rating"]["Bias"]["rmse"],
                         "MF_bias": r[mode]["rating"]["MF"]["bias"], "unseen_%": r[mode]["unseen_movie_pct"],
                         "MF_ndcg": r[mode]["ranking"]["MF"]["ndcg@10"], "Pop_ndcg": r[mode]["ranking"]["Popular"]["ndcg@10"]})
    table = pd.DataFrame(rows)
    print("\n", table.round(4).to_string(index=False))
    print("\nwithin-user regression:", json.dumps(results["within_user_regression"], indent=1))

    # ---- figure
    fig, ax = plt.subplots(1, 4, figsize=(17, 3.8))
    x = np.arange(len(LABELS))
    for k, (name, key) in enumerate((("MF", "MF"), ("Bias", "Bias"), ("Global", "Global"))):
        for mode, ls in (("stale", "-"), ("refreshed", "--")):
            ax[0].plot(x, [results["windows"][l][mode]["rating"][key]["rmse"] for l in LABELS], ls, marker="o",
                       color=COL[name], lw=2, label=f"{name} ({mode})" if name != "Global" or mode == "stale" else None)
    ax[0].set(title="RMSE by window (solid = stale, dashed = refit)", xticks=x, xticklabels=LABELS, ylabel="RMSE")
    ax[0].legend(fontsize=7, frameon=False)
    for name in ("MF", "Popular"):
        for mode, ls in (("stale", "-"), ("refreshed", "--")):
            ax[1].plot(x, [results["windows"][l][mode]["ranking"][name]["ndcg@10"] for l in LABELS], ls, marker="o",
                       color=COL[name], lw=2, label=f"{name} ({mode})")
    ax[1].set(title="NDCG@10 by window", xticks=x, xticklabels=LABELS, ylabel="NDCG@10"); ax[1].legend(fontsize=7, frameon=False)
    for mode, ls in (("stale", "-"), ("refreshed", "--")):
        ax[2].plot(x, [results["windows"][l][mode]["rating"]["MF"]["bias"] for l in LABELS], ls, marker="o", color=COL["MF"], lw=2, label=f"MF bias ({mode})")
    ax[2].axhline(0, color="#8a8985", lw=.8); ax[2].set(title="MF prediction bias (pred - actual)", xticks=x, xticklabels=LABELS)
    ax[2].legend(fontsize=7, frameon=False)
    ax[3].plot(prof.index * 10 + 5, prof.mean_rating, marker="o", color=COL["MF"], lw=2, label="mean rating")
    ax2 = ax[3].twinx(); ax2.plot(prof.index * 10 + 5, prof.positive_rate, marker="s", color=COL["Bias"], lw=2, label="positive rate")
    ax[3].set(title="Rating by position in user's history", xlabel="% through user's history", ylabel="mean rating")
    ax2.set_ylabel("share >= 4")
    for a_ in (*ax, ax2):
        a_.spines["top"].set_visible(False); a_.grid(alpha=.25)
    plt.tight_layout(); plt.savefig(out / "drift.png", dpi=130)
    print(f"\nwrote {out} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
