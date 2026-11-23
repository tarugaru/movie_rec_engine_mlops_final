"""Guardrails of the final retrain: frozen-config check, train+val combination, fixed-iteration scaling."""
import pandas as pd
import pytest

import final_train
import tune

CFG = {"mf": {"dim": 48}, "lgbm": {"params": {"num_leaves": 70}, "rounds": 100}, "damp": 5.0, "meta": {}}


def frozen(cfg):
    cfg = {**cfg, "meta": {"frozen_at": "2026-01-01", "selected_model": "mf"}}
    cfg["meta"]["config_sha256"] = tune.config_hash(cfg)
    return cfg


def test_verify_frozen_accepts_frozen_config():
    final_train.verify_frozen(frozen(CFG))


def test_verify_frozen_rejects_unfrozen_and_tampered():
    with pytest.raises(SystemExit):
        final_train.verify_frozen(CFG)                       # never frozen
    tampered = frozen(CFG)
    tampered["mf"] = {"dim": 64}
    with pytest.raises(SystemExit):
        final_train.verify_frozen(tampered)                  # edited after freeze


TRAIN = pd.DataFrame({"user_id": [1, 1, 2, 2], "movie_id": [1, 2, 1, 2], "rating": 3, "timestamp": [1, 2, 1, 2]})
VAL = pd.DataFrame({"user_id": [1, 2], "movie_id": [3, 3], "rating": 4, "timestamp": [3, 3]})


def test_combine_concatenates_disjoint_chronological_splits():
    full = final_train.combine(TRAIN, VAL)
    assert len(full) == 6 and full.index.is_unique


def test_combine_rejects_overlap_and_time_violation():
    with pytest.raises(ValueError):
        final_train.combine(TRAIN, VAL.assign(movie_id=[1, 1]))          # pair already in train
    with pytest.raises(ValueError):
        final_train.combine(TRAIN, VAL.assign(timestamp=0))              # val older than train


def test_scaled_rounds_with_growth_factor():
    assert final_train.scaled(10, 897450 / 797758) == 11
    assert final_train.scaled(2000, 1.125) == 2250
    assert final_train.scaled(0, 1.1) == 1                                # never zero iterations
