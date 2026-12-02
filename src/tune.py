"""Hyperparameter search (Optuna, TPE) for the MF and LightGBM rating models. Objective: validation RMSE.

  * Only train/val are loaded (hash-checked); data/holdout/test.csv is never opened.
  * Studies are stored in artifacts/tuning/study.db, so an interrupted run resumes and more trials can be added.
  * Output: configs/best.json (read by `python src/train.py`) + artifacts/tuning/{mf,lgbm}_trials.csv.
  * Because the search selects on val, the tuned val RMSE is slightly optimistic; the unbiased number is the
    final test evaluation.

Usage: python src/tune.py [--model mf|lgbm|both] [--trials 25] [--seed 0] [--damp-sweep] [--freeze]
  --trials 0     adds no trials; just re-reads the stored studies (use with --damp-sweep / --freeze)
  --damp-sweep   pick the label-stat shrinkage (train.DAMP) by val RMSE with the best LightGBM params
  --freeze       choose the model to ship (lowest val RMSE), stamp + hash the config; final scripts must verify it
"""
import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import optuna

import train as T  # imports torch before lightgbm (required, see train.py)
import metrics
import mlflow_trials

LGB_SEARCH_LR = 0.1      # fast learning rate while searching; the final config is refit at LGB_FINAL_LR
LGB_FINAL_LR = 0.05
LGB_SEARCH_ROUNDS = 1500
LGB_FINAL_ROUNDS = 5000
MF_MAX_EPOCHS = 25


def tune_mf(train, val, trials, seed, storage):
    def objective(trial):
        params = dict(dim=trial.suggest_int("dim", 16, 128, step=16),
                      lr=trial.suggest_float("lr", 1e-3, 1e-2, log=True),
                      lam=trial.suggest_float("lam", 5e-3, 0.2, log=True),
                      lam_b=trial.suggest_float("lam_b", 1e-3, 0.1, log=True),
                      batch=trial.suggest_categorical("batch", [1024, 2048, 4096, 8192]))

        def prune(epoch, value):
            trial.report(value, epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

        model, uidx, midx, info = T.train_mf(train, val, epochs=MF_MAX_EPOCHS, patience=3, log=lambda *_: None,
                                             on_epoch=prune, **params)
        trial.set_user_attr("epochs_run", info["epochs_run"])
        trial.set_user_attr("best_epoch", info["best_epoch"])
        mlflow_trials.log_mf_trial(trial, params, info, model, uidx, midx, train, val)
        return info["best_val_rmse"]

    study = optuna.create_study(study_name="mf", storage=storage, load_if_exists=True, direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=seed),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=3))
    study.optimize(objective, n_trials=trials, callbacks=[mlflow_trials.log_pruned])
    return study


def tune_lgbm(train, val, users, movies, trials, seed, storage):
    mats = T.lgbm_matrices(train, val, users, movies)  # built once: features don't depend on these params

    def objective(trial):
        params = dict(learning_rate=LGB_SEARCH_LR,
                      num_leaves=trial.suggest_int("num_leaves", 15, 255, log=True),
                      min_data_in_leaf=trial.suggest_int("min_data_in_leaf", 20, 500, log=True),
                      feature_fraction=trial.suggest_float("feature_fraction", 0.5, 1.0),
                      bagging_fraction=trial.suggest_float("bagging_fraction", 0.5, 1.0),
                      lambda_l2=trial.suggest_float("lambda_l2", 1e-2, 100.0, log=True),
                      lambda_l1=trial.suggest_float("lambda_l1", 1e-3, 10.0, log=True),
                      seed=T.SEED + trial.number)
        booster, pred, info = T.train_lgbm(train, val, None, None, params=params, rounds=LGB_SEARCH_ROUNDS,
                                           mats=mats, log=lambda *_: None)
        trial.set_user_attr("best_iteration", info["best_iteration"])
        rmse = metrics.rmse(val.rating, pred)
        mlflow_trials.log_lgbm_trial(trial, params, info, booster, rmse, train, val, users, movies)
        return rmse

    study = optuna.create_study(study_name="lgbm", storage=storage, load_if_exists=True, direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=trials)
    return study


DAMP_GRID = (2.0, 5.0, 10.0, 20.0)


def sweep_damp(train, val, users, movies, params, grid=DAMP_GRID):
    """Val RMSE of LightGBM (fixed best params, search lr) for each shrinkage value. Rebuilds features per value."""
    default, out = T.DAMP, {}
    try:
        for d in grid:
            T.DAMP = d
            mats = T.lgbm_matrices(train, val, users, movies)
            _, pred, _ = T.train_lgbm(train, val, None, None, params={**params, "learning_rate": LGB_SEARCH_LR},
                                      rounds=LGB_SEARCH_ROUNDS, mats=mats, log=lambda *_: None)
            out[d] = metrics.rmse(val.rating, pred)
            print(f"DAMP {d:>5}: val RMSE {out[d]:.4f}")
    finally:
        T.DAMP = default
    best = min(out, key=out.get)
    # prefer the current default unless another value is a real (>1e-4) improvement
    return (default if out.get(default, 9) - out[best] <= 1e-4 else best), out


def config_hash(cfg: dict) -> str:
    """sha256 of the tuned hyperparameters only (mf, lgbm, damp) - what final training must not change."""
    core = {k: cfg[k] for k in ("mf", "lgbm", "damp") if k in cfg}
    return hashlib.sha256(json.dumps(core, sort_keys=True).encode()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["mf", "lgbm", "both"], default="both")
    ap.add_argument("--trials", type=int, default=25, help="trials to ADD per model in this run")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--damp-sweep", action="store_true")
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--mlflow", action="store_true", help="log every trial to MLflow")
    ap.add_argument("--out-config", default=str(T.ROOT / "configs" / "best.json"))
    ap.add_argument("--study-dir", default=str(T.ROOT / "artifacts" / "tuning"))
    a = ap.parse_args()

    optuna.logging.set_verbosity(optuna.logging.INFO)
    mlflow_trials.ENABLED = a.mlflow
    tdir = Path(a.study_dir)
    tdir.mkdir(parents=True, exist_ok=True)
    cfg_path = Path(a.out_config)
    cfg_path.parent.mkdir(exist_ok=True)
    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
    storage = f"sqlite:///{tdir / 'study.db'}"
    t0 = time.time()

    train, val, man = T.load_splits()
    users, movies = T.load_side_info()
    cfg["meta"] = {"objective": "val RMSE", "selected_on": "val",
                   "split_manifest_sha256": {k: man["files"][k]["sha256"] for k in ("train", "val")}}

    if a.model in ("mf", "both"):
        s = tune_mf(train, val, a.trials, a.seed, storage)
        s.trials_dataframe().to_csv(tdir / "mf_trials.csv", index=False)
        cfg["mf"] = {k: v for k, v in s.best_params.items()}
        cfg["meta"]["mf_best_val_rmse"] = s.best_value
        cfg["meta"]["mf_search"] = {"best_trial": s.best_trial.number, "n_trials": len(s.trials),
                                    "n_pruned": sum(t.state.name == "PRUNED" for t in s.trials), "seed": a.seed}
        be = s.best_trial.user_attrs.get("best_epoch")
        if be is None:  # trial predates best_epoch logging: refit once with the winning params (deterministic seed)
            *_, info = T.train_mf(train, val, epochs=MF_MAX_EPOCHS, patience=3, log=lambda *_: None, **s.best_params)
            be = info["best_epoch"]
        cfg["meta"]["mf_best_epoch"] = be
        print(f"MF best val RMSE {s.best_value:.4f}  {s.best_params}")

    if a.model in ("lgbm", "both"):
        s = tune_lgbm(train, val, users, movies, a.trials, a.seed, storage)
        s.trials_dataframe().to_csv(tdir / "lgbm_trials.csv", index=False)
        cfg["lgbm"] = {"params": {**s.best_params, "learning_rate": LGB_FINAL_LR}, "rounds": LGB_FINAL_ROUNDS}
        cfg["meta"]["lgbm_best_val_rmse_at_search_lr"] = s.best_value
        cfg["meta"]["lgbm_search"] = {"best_trial": s.best_trial.number, "n_trials": len(s.trials), "seed": a.seed}
        print(f"LightGBM best val RMSE {s.best_value:.4f} (lr {LGB_SEARCH_LR})  {s.best_params}")

    if a.damp_sweep:
        if "lgbm" not in cfg:
            raise SystemExit("run the LightGBM search first (need best params for the DAMP sweep)")
        best_damp, res = sweep_damp(train, val, users, movies, cfg["lgbm"]["params"])
        cfg["damp"] = best_damp
        cfg["meta"]["damp_sweep_val_rmse"] = {str(k): v for k, v in res.items()}
        print(f"chosen DAMP: {best_damp}")

    if a.freeze:
        mf_r, lg_r = cfg["meta"].get("mf_best_val_rmse"), cfg["meta"].get("lgbm_best_val_rmse_at_search_lr")
        if mf_r is None or lg_r is None:
            raise SystemExit("freeze needs both MF and LightGBM results in the config")
        cfg["meta"]["selected_model"] = "mf" if mf_r <= lg_r else "lgbm"
        cfg["meta"]["selection_rule"] = "lowest validation RMSE (LightGBM compared at its search lr, a conservative bound)"
        cfg["meta"]["frozen_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        cfg["meta"]["config_sha256"] = config_hash(cfg)
        print(f"FROZEN: ship {cfg['meta']['selected_model']}  config_sha256 {cfg['meta']['config_sha256'][:12]}")

    cfg_path.write_text(json.dumps(cfg, indent=2))
    print(f"wrote {cfg_path} in {time.time() - t0:.0f}s. Now run: python src/train.py")


if __name__ == "__main__":
    main()
