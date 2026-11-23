"""The ONE test-set evaluation. Scores the final (train+val) models and the baselines on data/holdout/test.csv.

Safeguards
  * Aborts unless the frozen config, the final-model manifest, train/val and test.csv all match their recorded hashes.
    The test file's hash is checked BEFORE its contents are read.
  * Single shot: results go to artifacts/test_metrics.json, created exclusively. A second run is refused unless --force
    (and a forced run is recorded as such in the file). Anything changed after looking at these numbers is tuning on test.
  * --rehearsal exercises the whole pipeline on VALIDATION (history = train) and writes to a scratch path.
    The test file is never opened in rehearsal. The numbers are meaningless (final models saw val) - it only catches bugs.

Usage: python src/evaluate_test.py [--rehearsal] [--force] [--out artifacts/test_metrics.json]
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")  # must precede importing torch/lightgbm: loading a LightGBM model after
#                                                torch segfaults with multi-threaded OpenMP (macOS runtime clash)
import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import train as T          # imports torch before lightgbm (required)
import baselines
import metrics
import split_data
import tune
from final_train import verify_frozen, combine

import lightgbm as lgb
import torch

ROOT = T.ROOT
RESULT = ROOT / "artifacts" / "test_metrics.json"
FINAL = ROOT / "artifacts" / "final"


def verify_test_file(man: dict) -> Path:
    """Hash-check test.csv against the manifest before anything reads it."""
    f = man["files"]["test"]
    path = ROOT / f["path"]
    if split_data.sha256(path) != f["sha256"]:
        raise SystemExit("test.csv does not match the frozen manifest hash - refusing to evaluate.")
    return path


def verify_final_manifest(fm: dict, cfg: dict, man: dict) -> None:
    if fm["config_sha256"] != cfg["meta"]["config_sha256"]:
        raise SystemExit("final models were trained with a different config than the frozen one.")
    if fm["source_hashes"] != {k: man["files"][k]["sha256"] for k in ("train", "val")}:
        raise SystemExit("final models were trained on different train/val files than the manifest.")


def load_mf():
    ck = torch.load(FINAL / "mf.pt", weights_only=False)
    uidx, midx = T.IdIndex([]), T.IdIndex([])
    uidx.map, midx.map = ck["users"], ck["movies"]
    model = T.BiasedMF(len(uidx), len(midx), ck["hparams"]["dim"], 0.0)
    model.load_state_dict(ck["state"])
    model.eval()
    return model, uidx, midx


def user_bootstrap_rmse_diff(heldout, pred_a, pred_b, n=2000, seed=0):
    """95% CI of RMSE(a) - RMSE(b), resampling USERS (ratings of one user are not independent)."""
    ya = (metrics.clip(pred_a) - heldout.rating.to_numpy(float)) ** 2
    yb = (metrics.clip(pred_b) - heldout.rating.to_numpy(float)) ** 2
    g = heldout.reset_index(drop=True).groupby("user_id").indices
    sa = np.array([ya[ix].sum() for ix in g.values()])
    sb = np.array([yb[ix].sum() for ix in g.values()])
    cnt = np.array([len(ix) for ix in g.values()])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(cnt), size=(n, len(cnt)))
    d = np.sqrt(sa[idx].sum(1) / cnt[idx].sum(1)) - np.sqrt(sb[idx].sum(1) / cnt[idx].sum(1))
    return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


def evaluate(heldout, history, hist_train, hist_val, users, movies, cfg, selected):
    """history = rows the models may see for exclusions/baseline fitting; heldout = rows being scored."""
    T.DAMP = cfg.get("damp", T.DAMP)
    mf, uidx, midx = load_mf()
    booster = lgb.Booster(model_file=str(FINAL / "lgbm.txt"))

    X = T.build_features(heldout, history, users, movies, is_train=False)
    preds = {"global mean": baselines.GlobalMean().fit(history).predict(heldout),
             "user mean": baselines.UserMean().fit(history).predict(heldout),
             "item mean": baselines.ItemMean().fit(history).predict(heldout),
             "user+item bias (damped)": baselines.DampedBias().fit(history).predict(heldout),
             "MF (PyTorch)": T.mf_predict(mf, uidx, midx, heldout),
             "LightGBM": booster.predict(X, num_threads=1)}
    rating = {k: metrics.rating_metrics(heldout.rating, p) for k, p in preds.items()}

    ranking = {"most popular": metrics.evaluate_ranking(baselines.popularity_recommender(history), history, heldout),
               "most popular (positives)": metrics.evaluate_ranking(
                   baselines.popularity_recommender(history, positives_only=True), history, heldout),
               "MF (PyTorch)": metrics.evaluate_ranking(T.mf_recommender(mf, uidx, midx), history, heldout),
               "LightGBM (re-rank top-300 popular)": metrics.evaluate_ranking(
                   T.lgbm_recommender(booster, history, heldout, users, movies), history, heldout)}

    base = min(("global mean", "user mean", "item mean", "user+item bias (damped)"), key=lambda k: rating[k]["rmse"])
    name = {"mf": "MF (PyTorch)", "lgbm": "LightGBM"}[selected]
    return {"rating": rating, "ranking": ranking, "coverage": metrics.coverage_report(history, heldout),
            "best_baseline": {"name": base, "rmse": rating[base]["rmse"]},
            "shipped_model": {"name": name, "rmse": rating[name]["rmse"],
                              "beats_best_baseline": rating[name]["rmse"] < rating[base]["rmse"],
                              "rmse_diff_vs_baseline_ci95": user_bootstrap_rmse_diff(heldout, preds[name], preds[base])},
            "rows": len(heldout), "users": int(heldout.user_id.nunique()),
            "heldout_mean_rating": float(heldout.rating.mean()),
            "heldout_positive_rate": float((heldout.rating >= metrics.POS_THRESHOLD).mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rehearsal", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    t0 = time.time()

    out = Path(a.out) if a.out else (RESULT if not a.rehearsal else FINAL / "rehearsal_on_val.json")
    if not a.rehearsal and out.exists() and not a.force:
        raise SystemExit(f"{out} exists: the test set has already been evaluated. This is a single-shot evaluation "
                         "(use --force only if you accept that it is no longer an untouched holdout).")

    cfg = json.loads((ROOT / "configs" / "best.json").read_text())
    verify_frozen(cfg)
    fm = json.loads((FINAL / "final_manifest.json").read_text())
    train, val, man = T.load_splits()             # train/val hash-checked
    verify_final_manifest(fm, cfg, man)
    users, movies = T.load_side_info()
    selected = cfg["meta"]["selected_model"]

    if a.rehearsal:
        print("REHEARSAL on validation - test.csv is not opened")
        heldout, history, test_sha = val, train, None
    else:
        test_path = verify_test_file(man)          # hash first ...
        heldout = pd.read_csv(test_path)           # ... then read
        history, test_sha = combine(train, val), man["files"]["test"]["sha256"]
        assert set(heldout.user_id) <= set(history.user_id), "test user without history"

    res = evaluate(heldout, history, train, val, users, movies, cfg, selected)
    record = {"evaluated_on": "validation (REHEARSAL, meaningless)" if a.rehearsal else "test",
              "evaluated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "forced_rerun": bool(a.force and not a.rehearsal), "test_sha256": test_sha,
              "config_sha256": cfg["meta"]["config_sha256"], "final_manifest": fm["trained_at"],
              "history": "train" if a.rehearsal else "train+val", **res}
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w" if (a.force or a.rehearsal) else "x") as f:   # "x": fail rather than overwrite
        json.dump(record, f, indent=2)

    print("\nRMSE / MAE"); print(pd.DataFrame(res["rating"]).T.round(4).to_string())
    print("\nranking"); print(pd.DataFrame(res["ranking"]).T.round(4).to_string())
    s = res["shipped_model"]
    print(f"\ncoverage: {res['coverage']}")
    print(f"{s['name']} RMSE {s['rmse']:.4f} vs best baseline {res['best_baseline']['name']} "
          f"{res['best_baseline']['rmse']:.4f}; RMSE diff 95% CI {np.round(s['rmse_diff_vs_baseline_ci95'], 4).tolist()}")
    print(f"wrote {out} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
