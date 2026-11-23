"""Retrain the tuned models on TRAIN + VALIDATION with the frozen hyperparameters, for the final test evaluation.

Procedure
  1. Verify configs/best.json is the frozen one (config_sha256 matches) and the train/val files match the manifest.
  2. DERIVE the stopping point on train only, with validation early stopping (exactly what tuning used):
       MF best epoch, LightGBM best iteration. This also re-checks that the frozen config still reproduces its val RMSE.
  3. REFIT on train+val for a FIXED number of epochs/rounds = derived value x (rows_train+val / rows_train),
     because there is no held-out set left to early-stop on. Label-derived LightGBM features are rebuilt out-of-fold
     on the combined rows.
  4. Save artifacts/final/{mf.pt,lgbm.txt,final_manifest.json} (hashes, config hash, epochs/rounds, timestamp).

data/holdout/test.csv is NOT read here. Only evaluate_test.py may read it, once.

Usage: python src/final_train.py [--model selected|both] [--out artifacts/final]
  both (default) trains MF and LightGBM so the test report can show both; the frozen config names which one ships.
"""
import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

import train as T          # torch is imported before lightgbm inside train.py (required)
import tune
import metrics

ROOT = T.ROOT


def verify_frozen(cfg: dict) -> None:
    meta = cfg.get("meta", {})
    if not meta.get("frozen_at") or not meta.get("config_sha256"):
        raise SystemExit("configs/best.json is not frozen (run: python src/tune.py --trials 0 --freeze)")
    if tune.config_hash(cfg) != meta["config_sha256"]:
        raise SystemExit("configs/best.json was modified after it was frozen - refusing to retrain.")


def combine(train: pd.DataFrame, val: pd.DataFrame) -> pd.DataFrame:
    """train + val as one frame. They must be disjoint (user, movie) pairs and val must come after train per user."""
    key = lambda d: set(zip(d.user_id, d.movie_id))
    if key(train) & key(val):
        raise ValueError("train and val share (user, movie) pairs")
    last = train.groupby("user_id").timestamp.max()
    first = val.groupby("user_id").timestamp.min()
    if not (last.reindex(first.index) <= first).all():
        raise ValueError("val has ratings older than a user's train ratings")
    return pd.concat([train, val], ignore_index=True)


def scaled(n: float, factor: float) -> int:
    return max(1, int(round(n * factor)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["selected", "both"], default="both")
    ap.add_argument("--out", default=str(ROOT / "artifacts" / "final"))
    ap.add_argument("--config", default=str(ROOT / "configs" / "best.json"))
    a = ap.parse_args()
    t0 = time.time()

    cfg = json.loads(Path(a.config).read_text())
    verify_frozen(cfg)
    T.DAMP = cfg.get("damp", T.DAMP)
    selected = cfg["meta"]["selected_model"]
    todo = ["mf", "lgbm"] if a.model == "both" else [selected]

    train, val, man = T.load_splits()            # hash-checked; test is never loaded
    users, movies = T.load_side_info()
    full = combine(train, val)
    factor = len(full) / len(train)
    print(f"train {len(train):,} + val {len(val):,} = {len(full):,} rows (x{factor:.3f}); shipping: {selected}")

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    record = {"trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "selected_model": selected,
              "config_sha256": cfg["meta"]["config_sha256"], "trained_on": "train+val",
              "rows": {"train": len(train), "val": len(val), "combined": len(full)}, "damp": T.DAMP,
              "source_hashes": {k: man["files"][k]["sha256"] for k in ("train", "val")},
              "stopping_scale": factor, "models": {}}

    if "mf" in todo:
        print("MF: derive epoch on train only")
        *_, info = T.train_mf(train, val, epochs=tune.MF_MAX_EPOCHS, patience=3, log=lambda *_: None, **cfg["mf"])
        expected = cfg["meta"]["mf_best_val_rmse"]
        assert abs(info["best_val_rmse"] - expected) < 5e-4, \
            f"frozen config no longer reproduces MF val RMSE ({info['best_val_rmse']:.4f} vs {expected:.4f})"
        epochs = scaled(info["best_epoch"], factor)
        print(f"  best epoch {info['best_epoch']} (val RMSE {info['best_val_rmse']:.4f}) -> refit {epochs} epochs")
        mf, uidx, midx, mf_info = T.train_mf(full, None, epochs=epochs, log=lambda *_: None, **cfg["mf"])
        import torch
        torch.save({"state": mf.state_dict(), "users": uidx.map, "movies": midx.map, "hparams": mf_info},
                   out / "mf.pt")
        record["models"]["mf"] = {"derived_best_epoch": info["best_epoch"], "train_only_val_rmse": info["best_val_rmse"],
                                  "final_epochs": epochs, "hparams": cfg["mf"], "n_users": len(uidx), "n_movies": len(midx)}

    if "lgbm" in todo:
        print("LightGBM: derive iteration on train only")
        lg = cfg["lgbm"]
        _, pred, info = T.train_lgbm(train, val, users, movies, params=lg["params"], rounds=lg["rounds"],
                                     log=lambda *_: None)
        derived = info["best_iteration"]
        val_rmse = metrics.rmse(val.rating, pred)
        rounds = scaled(derived, factor)
        print(f"  best iteration {derived} (val RMSE {val_rmse:.4f}) -> refit {rounds} rounds")
        Xfull = T.build_features(full, full, users, movies, is_train=True)
        booster, _, final_info = T.train_lgbm(full, None, users, movies, params=lg["params"], rounds=rounds,
                                              mats=(Xfull, None))
        booster.save_model(str(out / "lgbm.txt"), num_iteration=rounds)
        record["models"]["lgbm"] = {"derived_best_iteration": derived, "train_only_val_rmse": val_rmse,
                                    "final_rounds": rounds, "params": lg["params"],
                                    "features": final_info["features"]}

    (out / "final_manifest.json").write_text(json.dumps(record, indent=2))
    print(f"done in {time.time() - t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
