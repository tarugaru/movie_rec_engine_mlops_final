"""The frozen tuning config: its hash must change iff the tuned hyperparameters change."""
import json

import pytest

import tune
from conftest import ROOT

CFG = {"mf": {"dim": 48}, "lgbm": {"params": {"num_leaves": 70}, "rounds": 5000}, "damp": 5.0,
       "meta": {"anything": 1}}


def test_hash_ignores_meta_and_key_order():
    reordered = {"damp": 5.0, "lgbm": CFG["lgbm"], "mf": CFG["mf"], "meta": {"different": True}}
    assert tune.config_hash(CFG) == tune.config_hash(reordered)


def test_hash_changes_with_any_tuned_value():
    base = tune.config_hash(CFG)
    assert tune.config_hash({**CFG, "damp": 10.0}) != base
    assert tune.config_hash({**CFG, "mf": {"dim": 64}}) != base


def test_committed_config_is_frozen_and_hash_matches():
    path = ROOT / "configs" / "best.json"
    if not path.exists():
        pytest.skip("no tuned config")
    cfg = json.loads(path.read_text())
    meta = cfg["meta"]
    assert meta["selected_model"] in ("mf", "lgbm") and meta["frozen_at"]
    assert meta["config_sha256"] == tune.config_hash(cfg), "configs/best.json was edited after freezing"
