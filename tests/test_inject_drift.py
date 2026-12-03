"""Tests for monitoring/inject_drift.py (the live API is replaced by fakes)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from monitoring import drift_injector as D
from monitoring import inject_drift as I
from monitoring import run_scenarios as R
from monitoring.synthetic import make_feature_frames


def test_every_demo_scenario_exists_and_none_is_rejected_by_the_api():
    _, frame, _, _ = make_feature_frames(seed=6)
    scenarios = D.build_scenarios(D.split_reference_and_batch(frame)[1], n=30)
    for name in I.DEMO_SCENARIOS:
        assert name in scenarios and not scenarios[name].expect_http_422     # 422'd batches never reach the log


def test_cli_sends_one_batch_and_backfills_its_labels(monkeypatch, capsys):
    pytest.importorskip("serving.replay")
    import serving.replay as replay_mod
    _, frame, _, _ = make_feature_frames(seed=6)
    sent = {}

    def fake_replay(payloads, url, **kw):
        sent["n"], sent["url"] = len(payloads), url
        return {"ok": len(payloads), "status_counts": {"200": len(payloads)}, "fallback_rate": 0.0,
                "request_ids": [f"r{i}" for i in range(len(payloads))]}

    def fake_backfill(ids, labels, db):
        sent["backfill"] = (len(ids), len(labels), db)
        return len(ids)

    monkeypatch.setattr(replay_mod, "replay", fake_replay)
    monkeypatch.setattr(replay_mod, "backfill", fake_backfill)
    monkeypatch.setattr(R, "_load_clean_frame", lambda synthetic: frame)
    monkeypatch.setattr(sys, "argv", ["inject_drift", "unseen_ids", "--n", "60", "--db", "x.sqlite", "--url", "http://t"])
    I.main()
    assert sent["n"] == 60 and sent["url"] == "http://t" and sent["backfill"] == (60, 60, "x.sqlite")
    assert "trigger `monitoring_pipeline`" in capsys.readouterr().out


def test_schema_scenarios_are_not_offered():
    assert not any(n.startswith("schema_") or n == "out_of_range" for n in I.DEMO_SCENARIOS)
