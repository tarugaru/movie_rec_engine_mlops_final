"""Tests for dags/monitoring_pipeline.py and the command-line contract the DAG relies on (exit code 1 = alert)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

DAG_FILE = Path(__file__).resolve().parents[1] / "dags" / "monitoring_pipeline.py"
TASKS = ["wait_for_api", "build_reference", "backfill_labels", "check"]


def test_dag_runs_in_the_main_python_not_the_training_venv():
    """Evidently is installed in Airflow's main Python; the training venv (numpy 2, no Evidently) cannot run it."""
    text = DAG_FILE.read_text()
    assert "training-venv" not in text
    assert "python -m monitoring.scheduled_check" in text


def test_dag_declares_its_tasks_in_order():
    assert " >> ".join(TASKS) in DAG_FILE.read_text()


def test_dag_loads_in_airflow():
    pytest.importorskip("airflow")
    from airflow.models import DagBag
    bag = DagBag(dag_folder=str(DAG_FILE.parent), include_examples=False)
    assert not bag.import_errors
    dag = bag.dags["monitoring_pipeline"]
    assert [t.task_id for t in dag.topological_sort()] == TASKS
    assert dag.schedule_interval == "@daily" and dag.catchup is False and dag.max_active_runs == 1
    assert dag.get_task("check").retries == 0                  # an alert must not be retried away


@pytest.mark.parametrize("status, code", [("alert", 1), ("ok", 0), ("skipped", 0)])
def test_check_command_exits_1_only_on_an_alert(monkeypatch, capsys, status, code):
    """The DAG's `check` task is red exactly when this command exits non-zero."""
    from monitoring import scheduled_check as S
    monkeypatch.setattr(S, "run_check", lambda *a, **k: {"status": status, "fired": ["data_drift"] * (status == "alert")})
    monkeypatch.setattr(sys, "argv", ["scheduled_check", "check"])
    with pytest.raises(SystemExit) as e:
        S.main()
    assert e.value.code == code
    assert json.loads(capsys.readouterr().out)["status"] == status


def test_backfill_command_reports_how_many_labels_it_wrote(monkeypatch, capsys):
    from monitoring import scheduled_check as S
    monkeypatch.setattr(S, "load_true_ratings", lambda: {(1, 1): 5.0})
    monkeypatch.setattr(S, "backfill_missing_labels", lambda db, ratings: 7)
    monkeypatch.setattr(sys, "argv", ["scheduled_check", "backfill"])
    S.main()
    assert json.loads(capsys.readouterr().out) == {"backfilled": 7}
