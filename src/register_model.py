"""Register the frozen MF model in MLflow as movie-rating, tag semver=v1.0.0, alias production.

Registers artifacts/final/mf.pt exactly as final_train.py wrote it (the file the single test evaluation used),
after checking it against a pinned hash. Refuses to register a file that does not match.

Usage: python src/register_model.py --expected-sha256 <hash of mf.pt> [--semver v1.0.0]
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

import mlflow
from mlflow.tracking import MlflowClient

ROOT = Path(__file__).resolve().parents[1]
FINAL = ROOT / "artifacts" / "final"
NAME = "movie-rating"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--expected-sha256", required=True)
    ap.add_argument("--semver", default="v1.0.0")
    ap.add_argument("--alias", default="production")
    a = ap.parse_args()

    mf = FINAL / "mf.pt"
    actual = sha256(mf)
    if actual != a.expected_sha256:
        raise SystemExit(f"mf.pt hash {actual} does not match expected {a.expected_sha256}; not registering")

    manifest = json.loads((FINAL / "final_manifest.json").read_text())
    test_metrics = json.loads((ROOT / "artifacts" / "test_metrics.json").read_text())
    cfg = json.loads((ROOT / "configs" / "best.json").read_text())
    mf_test = test_metrics["rating"]["MF (PyTorch)"]

    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://mlflow:5000"))
    mlflow.set_experiment("movie-rating-registry")
    client = MlflowClient()
    try:
        existing = client.search_model_versions(f"name='{NAME}'")
    except Exception:
        existing = []
    for v in existing:
        if v.tags.get("mf_sha256") == actual and v.tags.get("semver") == a.semver:
            client.set_registered_model_alias(NAME, a.alias, v.version)
            print(f"{NAME} {a.semver} already registered as version {v.version}; alias {a.alias} set, nothing new created")
            return

    with mlflow.start_run(run_name=f"register-{a.semver}") as run:
        mlflow.set_tags({"semver": a.semver, "selected_model": manifest["selected_model"]})
        mlflow.log_params({f"mf_{k}": v for k, v in cfg["mf"].items()})
        mlflow.log_param("config_sha256", manifest["config_sha256"])
        mlflow.log_param("trained_on", manifest["trained_on"])
        mlflow.log_param("mf_sha256", actual)
        mlflow.log_metric("val_rmse", cfg["meta"]["mf_best_val_rmse"])
        mlflow.log_metric("test_rmse", mf_test["rmse"])
        mlflow.log_metric("test_mae", mf_test["mae"])
        mlflow.log_artifact(str(mf), artifact_path="model")
        mlflow.log_artifact(str(FINAL / "final_manifest.json"), artifact_path="model")
        run_id = run.info.run_id

    try:
        client.create_registered_model(NAME)
    except Exception:
        pass  # already exists
    mv = client.create_model_version(NAME, f"runs:/{run_id}/model", run_id=run_id)
    client.set_model_version_tag(NAME, mv.version, "semver", a.semver)
    client.set_model_version_tag(NAME, mv.version, "mf_sha256", actual)
    client.set_registered_model_alias(NAME, a.alias, mv.version)
    print(f"registered {NAME} version {mv.version} as {a.semver}, alias {a.alias}, mf.pt sha256 {actual}")


if __name__ == "__main__":
    main()