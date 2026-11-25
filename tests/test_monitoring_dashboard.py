"""Tests for the Evidently workspace / dashboard logging in monitoring/evidently_wrapper.py (Ellie)."""
import sys
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from monitoring import drift_injector as D
from monitoring import evidently_wrapper as W
from monitoring.synthetic import make_feature_frames


@pytest.fixture(scope="module")
def logged(tmp_path_factory):
    ws_path = str(tmp_path_factory.mktemp("ws"))
    train, frame, _, _ = make_feature_frames(seed=41)
    ref, batch = D.split_reference_and_batch(frame, seed=41)
    base = W.compute_baseline(ref)
    sc = D.build_scenarios(batch, n=600, seed=3)
    t0 = datetime(2026, 11, 29, 9)
    for i, name in enumerate(["clean", "demographic_drift", "concept_drift_flip_genre"]):
        W.run_monitoring(ref, sc[name].frame, label=name, baseline=base, workspace=ws_path,
                         timestamp=t0 + timedelta(hours=i))
    return ws_path


def _project(ws_path):
    ws, project = W.open_workspace(ws_path)
    return ws, project


def _snapshots(ws, project):
    return {s.name: s for s in (ws.get_run(project.id, rid) for rid in ws.list_runs(project.id))}


def test_each_run_logs_drift_signals_and_rmse_snapshots(logged):
    ws, project = _project(logged)
    names = sorted(_snapshots(ws, project))
    assert len(names) == 9                                      # 3 batches x (drift, signals, rmse)
    for label in ("clean", "demographic_drift", "concept_drift_flip_genre"):
        assert {label, f"{label} (signals)", f"{label} (RMSE)"} <= set(names)


def test_reopening_the_workspace_reuses_the_project(logged):
    ws, _ = _project(logged)
    _project(logged)
    assert len([p for p in ws.list_projects() if p.name == W.PROJECT_NAME]) == 1


def test_dashboard_has_the_expected_panels(logged):
    _, project = _project(logged)
    titles = [p.title for p in project.dashboard.model().panels]
    for expected in ("Total Alerts Fired (all batches shown)", "Which alerts fired (1 = fired)", "Prediction drift (PSI)",
                     "RMSE (once labels are backfilled)", "Unseen-ID rate", "PSI: user features"):
        assert expected in titles


def _alerts_fired(ws, project, label):
    snap = _snapshots(ws, project)[f"{label} (signals)"]
    for result in snap.metric_results.values():
        if "alerts_fired" in getattr(result, "display_name", ""):
            return result.value
    raise AssertionError("alerts_fired metric not found")


def test_alert_counts_in_workspace_match_the_scenarios(logged):
    ws, project = _project(logged)
    assert _alerts_fired(ws, project, "clean") == 0
    assert _alerts_fired(ws, project, "demographic_drift") >= 1
    assert _alerts_fired(ws, project, "concept_drift_flip_genre") >= 1
