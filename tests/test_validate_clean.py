"""Tests for the pure parts of monitoring/validate_clean.py (the live-API run itself is exercised by hand)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest

from monitoring import validate_clean as V


def test_batches_are_disjoint_and_the_right_size():
    plan = V.plan_batches(10_000, 2000, 4, full=False, seed=1)
    assert [len(p) for p in plan] == [2000] * 4
    assert len(set(np.concatenate(plan))) == 8000                  # no row appears in two batches


def test_full_covers_every_row_exactly_once_with_a_smaller_last_batch():
    plan = V.plan_batches(5100, 2000, 4, full=True, seed=1)
    assert [len(p) for p in plan] == [2000, 2000, 1100]
    assert sorted(np.concatenate(plan)) == list(range(5100))


def test_plan_is_deterministic_and_never_asks_for_more_than_exists():
    a, b = V.plan_batches(900, 500, 4, False, 3), V.plan_batches(900, 500, 4, False, 3)
    assert all(np.array_equal(x, y) for x, y in zip(a, b)) and len(a) == 2


def test_rmse():
    assert V.rmse([1, 2, 3], [1, 2, 3]) == 0 and V.rmse([0, 0], [3, 4]) == pytest.approx(np.sqrt(12.5))


def test_markdown_reports_the_counts_and_the_offline_comparison():
    rec = lambda i, fired: {"name": f"clean batch {i}", "n_sent": 2000, "http_200": 2000, "http_422": 0, "max_psi": 0.004,
                            "max_psi_feature": "age", "prediction_psi": 0.001, "rmse": 0.86, "rmse_rel_change": 0.01,
                            "unseen_id_rate": 0.0, "fired": fired}
    info = {"model_version": "v1.0.0", "ref_rows": 3000, "baseline_rmse": 0.85, "n_requests": 4000, "max_psi": 0.004,
            "served_rmse": 0.86, "offline": {"MF": {"rmse": 0.86}}}
    text = V.render_markdown([rec(1, []), rec(2, ["data_drift"])], info)
    assert "1 of 2 clean batches raised no alert" in text and "| clean batch 1 |" in text
    assert "RMSE 0.8600" in text and "v1.0.0" in text
