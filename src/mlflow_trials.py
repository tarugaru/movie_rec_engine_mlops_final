"""Log every Optuna trial to MLflow: params, val RMSE, NDCG@10, and the model artifact.

Off unless tune.py is run with --mlflow. A logging failure prints a warning and never stops a trial.
Imports of train/metrics are lazy so torch is always imported before lightgbm (see train.py).
"""
import os
import tempfile
from pathlib import Path

ENABLED = False
EXPERIMENT = "movie-rating-tuning"


def _run(family, number):
    import mlflow
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://mlflow:5000"))
    mlflow.set_experiment(EXPERIMENT)
    return mlflow.start_run(run_name=f"{family}-trial-{number:03d}")


def _ndcg(report: dict):
    return next((v for k, v in report.items() if k.lower().startswith("ndcg")), None)


def log_mf_trial(trial, params, info, model, uidx, midx, tr, va):
    if not ENABLED:
        return
    try:
        import mlflow
        import torch
        import metrics
        import train as T
        ndcg = _ndcg(metrics.evaluate_ranking(T.mf_recommender(model, uidx, midx), tr, va))
        with _run("mf", trial.number):
            mlflow.set_tags({"family": "mf", "state": "COMPLETE", "trial": str(trial.number)})
            mlflow.log_params(params)
            mlflow.log_metric("val_rmse", info["best_val_rmse"])
            if ndcg is not None:
                mlflow.log_metric("val_ndcg_at_10", ndcg)
            mlflow.log_metric("best_epoch", info["best_epoch"])
            with tempfile.TemporaryDirectory() as d:
                p = Path(d) / "mf.pt"
                torch.save({"state": model.state_dict(), "users": uidx.map, "movies": midx.map,
                            "hparams": info}, p)
                mlflow.log_artifact(str(p), artifact_path="model")
    except Exception as e:
        print(f"WARNING: MLflow logging failed for MF trial {trial.number}: {e}")


def log_lgbm_trial(trial, params, info, booster, rmse, tr, va, users, movies):
    if not ENABLED:
        return
    try:
        import mlflow
        import metrics
        import train as T
        ndcg = _ndcg(metrics.evaluate_ranking(T.lgbm_recommender(booster, tr, va, users, movies), tr, va))
        with _run("lgbm", trial.number):
            mlflow.set_tags({"family": "lgbm", "state": "COMPLETE", "trial": str(trial.number)})
            mlflow.log_params({k: v for k, v in params.items()})
            mlflow.log_metric("val_rmse", rmse)
            if ndcg is not None:
                mlflow.log_metric("val_ndcg_at_10", ndcg)
            mlflow.log_metric("best_iteration", info["best_iteration"])
            with tempfile.TemporaryDirectory() as d:
                p = Path(d) / "lgbm.txt"
                booster.save_model(str(p), num_iteration=booster.best_iteration)
                mlflow.log_artifact(str(p), artifact_path="model")
    except Exception as e:
        print(f"WARNING: MLflow logging failed for LightGBM trial {trial.number}: {e}")


def log_pruned(study, frozen):
    """Optuna callback: pruned trials never finish, so log their params and last RMSE here."""
    if not ENABLED or frozen.state.name != "PRUNED":
        return
    try:
        import mlflow
        with _run(study.study_name, frozen.number):
            mlflow.set_tags({"family": study.study_name, "state": "PRUNED", "trial": str(frozen.number)})
            mlflow.log_params(frozen.params)
            if frozen.intermediate_values:
                mlflow.log_metric("val_rmse", frozen.intermediate_values[max(frozen.intermediate_values)])
    except Exception as e:
        print(f"WARNING: MLflow logging failed for pruned trial {frozen.number}: {e}")