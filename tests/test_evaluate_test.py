"""Safeguards of the single-shot test evaluation (no real test data is touched)."""
import hashlib
import json
import sys

import numpy as np
import pandas as pd
import pytest

import evaluate_test as E


def test_verify_test_file_aborts_on_hash_mismatch(tmp_path, monkeypatch):
    (tmp_path / "test.csv").write_text("user_id,movie_id,rating,timestamp\n1,1,5,1\n")
    monkeypatch.setattr(E, "ROOT", tmp_path)
    good = hashlib.sha256((tmp_path / "test.csv").read_bytes()).hexdigest()
    assert E.verify_test_file({"files": {"test": {"path": "test.csv", "sha256": good}}}) == tmp_path / "test.csv"
    with pytest.raises(SystemExit):
        E.verify_test_file({"files": {"test": {"path": "test.csv", "sha256": "0" * 64}}})


MAN = {"files": {"train": {"sha256": "a"}, "val": {"sha256": "b"}}}
CFG = {"meta": {"config_sha256": "c"}}


def test_final_manifest_must_match_config_and_data():
    ok = {"config_sha256": "c", "source_hashes": {"train": "a", "val": "b"}}
    E.verify_final_manifest(ok, CFG, MAN)
    with pytest.raises(SystemExit):
        E.verify_final_manifest({**ok, "config_sha256": "x"}, CFG, MAN)
    with pytest.raises(SystemExit):
        E.verify_final_manifest({**ok, "source_hashes": {"train": "a", "val": "changed"}}, CFG, MAN)


def test_second_run_is_refused_without_force(tmp_path, monkeypatch):
    done = tmp_path / "test_metrics.json"
    done.write_text(json.dumps({"evaluated_on": "test"}))
    monkeypatch.setattr(E, "RESULT", done)
    monkeypatch.setattr(sys, "argv", ["evaluate_test.py"])
    with pytest.raises(SystemExit, match="already been evaluated"):
        E.main()
    assert json.loads(done.read_text()) == {"evaluated_on": "test"}      # untouched


def test_bootstrap_ci_sign_and_identity():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"user_id": np.repeat(np.arange(200), 10), "rating": rng.integers(1, 6, 2000)})
    y = df.rating.to_numpy(float)
    good, bad = y + rng.normal(0, 0.2, 2000), y + rng.normal(0, 1.5, 2000)
    lo, hi = E.user_bootstrap_rmse_diff(df, good, bad, n=300)
    assert hi < 0                                                   # better model: RMSE difference clearly negative
    assert E.user_bootstrap_rmse_diff(df, good, good, n=50) == [0.0, 0.0]
