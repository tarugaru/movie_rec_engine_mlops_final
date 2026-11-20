"""Hyperparameter search (Optuna, TPE) for the MF and LightGBM rating models. Objective: validation RMSE.

  * Only train/val are loaded (hash-checked); data/holdout/test.csv is never opened.
  * Studies are stored in artifacts/tuning/study.db, so an interrupted run resumes and more trials can be added.
  * Output: configs/best.json (read by `python src/train.py`) + artifacts/tuning/{mf,lgbm}_trials.csv.
  * Because the search selects on val, the tuned val RMSE is slightly optimistic; the unbiased number is the
    final test evaluation.

Usage: python src/tune.py [--model mf|lgbm|both] [--trials 25] [--seed 0]
"""
import argparse
import json
import time

import optuna

import train as T  # imports torch before lightgbm (required, see train.py)
import metrics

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

        *_, info = T.train_mf(train, val, epochs=MF_MAX_EPOCHS, patience=3, log=lambda *_: None, on_epoch=prune,
                              **params)
        trial.set_user_attr("epochs_run", info["epochs_run"])
        return info["best_val_rmse"]

    study = optuna.create_study(study_name="mf", storage=storage, load_if_exists=True, direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=seed),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=3))
    study.optimize(objective, n_trials=trials)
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
        return metrics.rmse(val.rating, pred)

    study = optuna.create_study(study_name="lgbm", storage=storage, load_if_exists=True, direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=trials)
    return study


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["mf", "lgbm", "both"], default="both")
    ap.add_argument("--trials", type=int, default=25, help="trials to ADD per model in this run")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    optuna.logging.set_verbosity(optuna.logging.INFO)
    tdir = T.ROOT / "artifacts" / "tuning"
    tdir.mkdir(parents=True, exist_ok=True)
    cfg_path = T.ROOT / "configs" / "best.json"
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
        print(f"MF best val RMSE {s.best_value:.4f}  {s.best_params}")

    if a.model in ("lgbm", "both"):
        s = tune_lgbm(train, val, users, movies, a.trials, a.seed, storage)
        s.trials_dataframe().to_csv(tdir / "lgbm_trials.csv", index=False)
        cfg["lgbm"] = {"params": {**s.best_params, "learning_rate": LGB_FINAL_LR}, "rounds": LGB_FINAL_ROUNDS}
        cfg["meta"]["lgbm_best_val_rmse_at_search_lr"] = s.best_value
        print(f"LightGBM best val RMSE {s.best_value:.4f} (lr {LGB_SEARCH_LR})  {s.best_params}")

    cfg_path.write_text(json.dumps(cfg, indent=2))
    print(f"wrote {cfg_path} in {time.time() - t0:.0f}s. Now run: python src/train.py")


if __name__ == "__main__":
    main()
