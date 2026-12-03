"""The ONLY module that imports Evidently. Everything else (Airflow monitoring DAG, scenario replay, notebooks)
calls `run_monitoring()`. If Evidently's API changes on upgrade, this is the single file to touch.

Evidently is pinned to EVIDENTLY_VERSION (see monitoring/requirements.txt). The wrapper refuses to run on a
different version so an accidental upgrade fails loudly instead of silently changing results.

What one call checks (thresholds in thresholds.py):
  schema        missing / unexpected columns, wrong dtypes                              -> schema_mismatch
  range         values outside the allowed range or allowed set                          -> range_violation
  data drift    PSI per feature column (Evidently ValueDrift, method=psi)                -> data_drift
  prediction    PSI on the prediction column                                             -> prediction_drift
  RMSE          once true_rating has been backfilled, vs the clean baseline              -> rmse_rise
  NDCG@10       optional, passed in (computed offline from top-10 lists, src/metrics.py) -> ndcg_drop
  unseen IDs    share of requests that hit the global-mean fallback
  -> unseen_id_rate  
Dashboard: pass `workspace=` to run_monitoring() and every run is also logged to an Evidently workspace
(a drift snapshot, a "signals" snapshot, and an RMSE snapshot when labels exist). `open_workspace()` creates the
project with its dashboard panels, and `evidently ui --workspace <dir>` serves it.                    -> unseen_id_rate
"""
from __future__ import annotations

import warnings
from dataclasses import asdict, dataclass, field
from datetime import datetime
from importlib.metadata import version as _pkg_version
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from . import thresholds as T
from .schema import (ALLOWED_VALUES, CATEGORICAL_FEATURES, EXPECTED_DTYPE_KINDS, FEATURE_COLS, GENRE_COLS, ID_COLS,
                     NUMERIC_FEATURES, PREDICTION_COL, RANGES, TARGET_COL)

EVIDENTLY_VERSION = "0.7.23"   # keep identical to monitoring/requirements.txt and the Airflow image
PROJECT_NAME = "Movie Recommender Monitoring" # for evidently workspace.


# Columns that may appear next to the features without counting as a schema change.
OPTIONAL_COLS = {PREDICTION_COL, TARGET_COL, "timestamp", "fallback", "fallback_reason", "request_id", "id",
                 "endpoint", "model_version"}
REQUIRED_COLS = ID_COLS + FEATURE_COLS
# Features that describe the USER. With few distinct users in a batch their PSI is mostly "who happened to be active"
# (see docs/noise_floor_summary.json), so run_monitoring(min_users=...) can skip them for small batches.
USER_LEVEL_COLS = ["gender", "age", "occupation", "user_mean_rating", "user_rating_count"]

@dataclass
class Alert:
    signal: str
    severity: str          # "alert" or "watch"
    message: str
    value: Optional[float] = None


@dataclass
class MonitoringResult:
    label: str
    n_rows: int
    alerts: list = field(default_factory=list)
    psi: dict = field(default_factory=dict)             # column -> PSI (Evidently)
    metrics: dict = field(default_factory=dict)         # rmse, unseen_id_rate, ...
    report_path: Optional[str] = None

    @property
    def fired(self) -> set:
        """Signals that crossed the ALERT level (watch-level notices are excluded)."""
        return {a.signal for a in self.alerts if a.severity == "alert"}

    def to_dict(self) -> dict:
        d = asdict(self)
        d["fired"] = sorted(self.fired)
        return d


# --------------------------------------------------------------------------------------------- Evidently
def _check_version() -> None:
    have = _pkg_version("evidently")
    if have != EVIDENTLY_VERSION:
        raise RuntimeError(f"Evidently {have} is installed but the wrapper is pinned to {EVIDENTLY_VERSION}. "
                           "Update monitoring/requirements.txt and this file together.")


def _evidently_drift_snapshot(reference: pd.DataFrame, current: pd.DataFrame, numeric: list, categorical: list,
                              psi_alert: float, *, timestamp=None, label: str = "batch"):
    """Run Evidently's data-drift preset (PSI per column). Returns (snapshot, {column: psi})."""
    from evidently import DataDefinition, Dataset, Report
    from evidently.presets import DataDriftPreset

    cols = numeric + categorical
    dd = DataDefinition(numerical_columns=numeric, categorical_columns=categorical)
    ref_ds = Dataset.from_pandas(reference[cols], data_definition=dd)
    cur_ds = Dataset.from_pandas(current[cols], data_definition=dd)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        snap = Report([DataDriftPreset(method="psi", columns=cols, threshold=psi_alert)]).run(
            cur_ds, ref_ds, timestamp=timestamp, name=label, tags=[label], metadata={"scenario": label})
    out = {}
    for m in snap.dict()["metrics"]:
        cfg = m.get("config", {})
        if cfg.get("type", "").endswith("ValueDrift"):
            out[cfg["column"]] = float(m["value"])
    return snap, out


def _evidently_rmse_snapshot(labelled: pd.DataFrame, *, timestamp=None, label: str = "batch"):
    from evidently import DataDefinition, Dataset, Regression, Report
    from evidently.metrics import RMSE

    dd = DataDefinition(numerical_columns=[PREDICTION_COL, TARGET_COL],
                        regression=[Regression(target=TARGET_COL, prediction=PREDICTION_COL)])
    ds = Dataset.from_pandas(labelled[[PREDICTION_COL, TARGET_COL]], data_definition=dd)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return Report([RMSE()]).run(ds, None, timestamp=timestamp, name=f"{label} (RMSE)", tags=[label],
                                    metadata={"scenario": label})


def _signals_snapshot(res: "MonitoringResult", *, timestamp=None, label: str = "batch"):
    """Surface OUR checks (alerts, unseen-ID rate) as Evidently metrics so they can be plotted on the dashboard.
    Each signal becomes a constant 0/1 (or rate) column; the dashboard plots its MeanValue and the batch RowCount."""
    from evidently import DataDefinition, Dataset, Report
    from evidently.metrics import MeanValue, RowCount

    n = max(int(res.n_rows), 1)
    fired = res.fired
    cols = {f"alert_{sig}": float(sig in fired) for sig in T.ALERT_SIGNALS}
    cols["alerts_fired"] = float(len(fired))
    cols["unseen_id_rate"] = float(res.metrics.get("unseen_id_rate") or 0.0)
    df = pd.DataFrame({c: [v] * n for c, v in cols.items()})
    ds = Dataset.from_pandas(df, data_definition=DataDefinition(numerical_columns=list(cols)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return Report([RowCount()] + [MeanValue(column=c) for c in cols]).run(
            ds, None, timestamp=timestamp, name=f"{label} (signals)", tags=[label], metadata={"scenario": label})


# ------------------------------------------------------------------------------- workspace and dashboard
def open_workspace(path: str):
    """Open (creating if needed) a local Evidently workspace directory, with the dashboard set up."""
    from evidently.ui.workspace import Workspace

    ws = Workspace.create(str(path))
    project = _get_or_create_project(ws)
    return ws, project


def _get_or_create_project(ws):
    existing = [p for p in ws.list_projects() if p.name == PROJECT_NAME]
    if existing:
        return existing[0]
    project = ws.create_project(PROJECT_NAME)
    project.description = "Data drift, prediction drift, RMSE and alert signals for the movie rating model."
    _add_panels(project)
    project.save()
    return project


def _add_panels(project) -> None:
    from evidently.sdk.models import PanelMetric
    from evidently.sdk.panels import bar_plot_panel, counter_panel, line_plot_panel, text_panel

    M = "evidently:metric_v2:"
    drift = lambda col, legend=None: PanelMetric(legend=legend or col, metric=M + "ValueDrift", metric_labels={"column": col})
    mean = lambda col, legend: PanelMetric(legend=legend, metric=M + "MeanValue", metric_labels={"column": col})
    d = project.dashboard

    d.add_panel(text_panel(title="Movie recommender: model monitoring",
                           description="Each point is one monitored batch. PSI >= 0.2 on a feature is an alert; "
                                       "see docs/monitoring_plan.md for all thresholds."))
    d.add_panel(counter_panel(title="Total alerts fired (all batches shown)", size="half", aggregation="sum",
                              values=[mean("alerts_fired", "alerts")]))
    d.add_panel(counter_panel(title="Rows in latest batch", size="half", aggregation="last",
                              values=[PanelMetric(legend="rows", metric=M + "RowCount", metric_labels={})]))
    # Evidently's palette repeats after 6 series, so plot 6: ndcg_drop is never computed here and range_violation is
    # caught first by the API's 422 (shown as http_422).
    shown = [s for s in T.ALERT_SIGNALS if s not in (T.NDCG_DROP, T.RANGE_VIOLATION)]
    d.add_panel(bar_plot_panel(title="Which alerts fired (1 = fired)", size="full", stacked=True,
                               values=[mean(f"alert_{sig}", sig) for sig in shown]))
    d.add_panel(line_plot_panel(title="Share of drifted features (PSI >= alert level)", size="half",
                                values=[PanelMetric(legend="share drifted", metric=M + "DriftedColumnsCount",
                                                    metric_labels={"value_type": "share"})]))
    d.add_panel(line_plot_panel(title="Prediction drift (PSI)", size="half", values=[drift(PREDICTION_COL, "prediction")]))
    d.add_panel(line_plot_panel(title="PSI: user features", size="half",
                                values=[drift("age"), drift("gender"), drift("occupation")]))
    d.add_panel(line_plot_panel(title="PSI: rating statistics", size="half",
                                values=[drift("user_mean_rating"), drift("user_rating_count"),
                                        drift("item_mean_rating"), drift("item_rating_count")]))
    d.add_panel(line_plot_panel(title="PSI: movie features and genres", size="full",
                                values=[drift("movie_year")] + [drift(f"g_{g}", g) for g in
                                                                 ("Comedy", "Drama", "Horror", "Sci-Fi", "Action")]))
    d.add_panel(line_plot_panel(title="RMSE (once labels are backfilled)", size="half",
                                values=[PanelMetric(legend="RMSE", metric=M + "RMSE", metric_labels={})]))
    d.add_panel(line_plot_panel(title="Unseen-ID rate", size="half", values=[mean("unseen_id_rate", "unseen ids")]))

# ---------------------------------------------------------------------------------------- own checks
def rmse(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def compute_baseline(reference: pd.DataFrame, ndcg10: Optional[float] = None) -> dict:
    """Baseline for the RMSE / NDCG checks: the model's error on the clean reference half."""
    lab = reference.dropna(subset=[TARGET_COL, PREDICTION_COL])
    base = {"rmse": rmse(lab[TARGET_COL], lab[PREDICTION_COL])}
    if ndcg10 is not None:
        base["ndcg10"] = float(ndcg10)
    return base


def check_schema(df: pd.DataFrame) -> list:
    problems = []
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    extra = [c for c in df.columns if c not in REQUIRED_COLS and c not in OPTIONAL_COLS]
    if missing:
        problems.append(f"missing columns: {missing}")
    if extra:
        problems.append(f"unexpected columns: {extra}")
    for col, kind in EXPECTED_DTYPE_KINDS.items():
        if col not in df.columns:
            continue
        s = df[col]
        if kind == "O":
            ok = pd.api.types.is_string_dtype(s) or s.dtype.kind == "O"
        elif kind == "i":
            ok = pd.api.types.is_integer_dtype(s) or (pd.api.types.is_float_dtype(s) and
                                                       bool((s.dropna() % 1 == 0).all()))
        else:  # "f": any numeric
            ok = pd.api.types.is_numeric_dtype(s)
        if not ok:
            problems.append(f"{col}: dtype {s.dtype} (expected {'string' if kind == 'O' else 'numeric'})")
    return problems


def check_ranges(df: pd.DataFrame) -> dict:
    """{column: number of violating values}. Non-numeric columns are left to the schema check."""
    bad = {}
    for col, (lo, hi) in RANGES.items():
        if col not in df.columns or not pd.api.types.is_numeric_dtype(df[col]):
            continue
        s = df[col].dropna()
        n = int(((s < lo) | ((s > hi) if hi is not None else False)).sum())
        if n:
            bad[col] = n
    for col, allowed in ALLOWED_VALUES.items():
        if col not in df.columns:
            continue
        if col != "gender" and not pd.api.types.is_numeric_dtype(df[col]):
            continue   # wrong dtype is reported by check_schema; don't double-count it here
        n = int((~df[col].dropna().isin(allowed)).sum())
        if n:
            bad[col] = bad.get(col, 0) + n
    return bad


def _unseen_rate(df: pd.DataFrame, known_users, known_movies) -> Optional[float]:
    if "fallback_reason" in df.columns:        # request-log path: the API already flagged them
        return float(df["fallback_reason"].fillna("").astype(str).str.startswith("unknown_").mean())
    if known_users is not None and known_movies is not None and {"user_id", "movie_id"} <= set(df.columns):
        return float((~df["user_id"].isin(known_users) | ~df["movie_id"].isin(known_movies)).mean())
    return None


def _drift_columns(reference: pd.DataFrame, current: pd.DataFrame) -> tuple:
    """Columns safe to hand to Evidently: present in both frames and of the dtype the schema expects."""
    def ok(col, df, numeric):
        return col in df.columns and (pd.api.types.is_numeric_dtype(df[col]) if numeric
                                      else not pd.api.types.is_numeric_dtype(df[col]) or col in GENRE_COLS)
    numeric = [c for c in NUMERIC_FEATURES + [PREDICTION_COL] if ok(c, reference, True) and ok(c, current, True)]
    cat = [c for c in CATEGORICAL_FEATURES + GENRE_COLS if c in reference.columns and c in current.columns
           and (c in GENRE_COLS or not pd.api.types.is_numeric_dtype(current[c]))]
    return numeric, cat


# ------------------------------------------------------------------------------------------ public API
def run_monitoring(reference: pd.DataFrame, current: pd.DataFrame, *, label: str = "batch",
                   thresholds: T.Thresholds = T.Thresholds(), baseline: Optional[dict] = None,
                   known_users=None, known_movies=None, ndcg10: Optional[float] = None,
                   report_path: Optional[str] = None, workspace: Optional[str] = None,
                   timestamp: Optional[datetime] = None, http_422_rate: Optional[float] = None,
                   min_users: Optional[int] = None) -> MonitoringResult:
    """Compare `current` against the clean `reference` and return every alert that fired.

    reference / current  frames with the feature columns (schema.py) and, optionally, prediction / true_rating.
    baseline             {"rmse": ..., "ndcg10": ...} from compute_baseline(); needed for the RMSE/NDCG checks.
    known_users/movies   training ids, for the unseen-ID rate when `fallback_reason` is not in the frame.
    report_path          if given, the Evidently drift report is saved there as HTML (RMSE report beside it).
    workspace            if given, a path to an Evidently workspace; the run is logged there for the dashboard.
    timestamp            when the batch happened (dashboard x-axis); defaults to now.
    http_422_rate        share of requests the API rejected (HTTP 422), from the replay; rejected requests are not
                         logged, so this is the only way they reach the monitor.
                         min_users            if given and the batch has fewer distinct user_ids, user-level features are left out of the
                         drift calculation (a "watch" notice says so). Off by default; the scheduled job uses 300.
                         
    """
    _check_version()
    th = thresholds
    res = MonitoringResult(label=label, n_rows=len(current))
    timestamp = timestamp or datetime.now()
    drift_snap = rmse_snap = None
    add = lambda sig, sev, msg, val=None: res.alerts.append(Alert(sig, sev, msg, val))

    # 1. schema and range (cheap, run on every batch regardless of size)
    schema_problems = check_schema(current)
    if schema_problems:
        add(T.SCHEMA_MISMATCH, "alert", "; ".join(schema_problems))
    bad_ranges = check_ranges(current)
    if bad_ranges:
        add(T.RANGE_VIOLATION, "alert", f"values outside allowed range/set: {bad_ranges}", float(sum(bad_ranges.values())))
    res.metrics["range_violations"] = bad_ranges

    if http_422_rate is not None:
        res.metrics["http_422_rate"] = http_422_rate
        if http_422_rate > th.http_422_rate:
            add(T.HTTP_422, "alert", f"{http_422_rate:.1%} of requests rejected by API validation (HTTP 422)",
                http_422_rate)

    # 2. unseen-ID rate
    rate = _unseen_rate(current, known_users, known_movies)
    if rate is not None:
        res.metrics["unseen_id_rate"] = rate
        if rate > th.unseen_id_rate:
            add(T.UNSEEN_IDS, "alert", f"{rate:.1%} of requests use unseen ids (limit {th.unseen_id_rate:.0%})", rate)

    # 3. data + prediction drift (needs enough rows to be meaningful)
    if len(current) < th.min_rows:
        add("insufficient_rows", "watch", f"only {len(current)} rows (< {th.min_rows}); drift not evaluated")
    else:
        numeric, cat = _drift_columns(reference, current)
        if min_users and "user_id" in current.columns and current["user_id"].nunique() < min_users:
            skipped = [c for c in USER_LEVEL_COLS if c in numeric + cat]
            numeric = [c for c in numeric if c not in skipped]
            cat = [c for c in cat if c not in skipped]
            add("user_drift_skipped", "watch",
                f"only {current['user_id'].nunique()} distinct users (< {min_users}); user-level drift not evaluated: {skipped}")
        drift_snap, res.psi = _evidently_drift_snapshot(reference, current, numeric, cat, th.psi_alert,
                                                            timestamp=timestamp, label=label)
        feat = {c: v for c, v in res.psi.items() if c != PREDICTION_COL}
        worst = sorted(feat.items(), key=lambda kv: -kv[1])
        over = [(c, v) for c, v in worst if v >= th.psi_alert]
        near = [(c, v) for c, v in worst if th.psi_watch <= v < th.psi_alert]
        if over:
            add(T.DATA_DRIFT, "alert", "PSI >= %.2f on: " % th.psi_alert + ", ".join(f"{c} ({v:.2f})" for c, v in over[:8]),
                over[0][1])
        elif near:
            add(T.DATA_DRIFT, "watch", "PSI in watch band on: " + ", ".join(f"{c} ({v:.2f})" for c, v in near[:8]), near[0][1])
        p = res.psi.get(PREDICTION_COL)
        if p is not None:
            if p >= th.psi_alert:
                add(T.PREDICTION_DRIFT, "alert", f"prediction PSI {p:.2f} >= {th.psi_alert}", p)
            elif p >= th.psi_watch:
                add(T.PREDICTION_DRIFT, "watch", f"prediction PSI {p:.2f} in watch band", p)

    # 4. RMSE once labels are backfilled
    if {PREDICTION_COL, TARGET_COL} <= set(current.columns):
        lab = current.dropna(subset=[PREDICTION_COL, TARGET_COL])
        res.metrics["labelled_rows"] = len(lab)
        if len(lab) >= th.min_rows and baseline and "rmse" in baseline:
            cur_rmse = rmse(lab[TARGET_COL], lab[PREDICTION_COL])
            rel = (cur_rmse - baseline["rmse"]) / baseline["rmse"]
            res.metrics.update(rmse=cur_rmse, baseline_rmse=baseline["rmse"], rmse_rel_change=rel)
            if rel > th.rmse_rel:
                add(T.RMSE_RISE, "alert", f"RMSE {cur_rmse:.3f} is {rel:+.0%} vs baseline {baseline['rmse']:.3f}", rel)
            rmse_snap = _evidently_rmse_snapshot(lab, timestamp=timestamp, label=label)

    # 5. NDCG@10 (computed elsewhere, passed in)
    if ndcg10 is not None and baseline and "ndcg10" in baseline:
        rel = (ndcg10 - baseline["ndcg10"]) / baseline["ndcg10"]
        res.metrics.update(ndcg10=ndcg10, baseline_ndcg10=baseline["ndcg10"], ndcg_rel_change=rel)
        if rel < -th.ndcg_rel:
            add(T.NDCG_DROP, "alert", f"NDCG@10 {ndcg10:.4f} is {rel:+.0%} vs baseline {baseline['ndcg10']:.4f}", rel)

    if report_path:
        if drift_snap is not None:
            Path(report_path).parent.mkdir(parents=True, exist_ok=True)
            drift_snap.save_html(str(report_path))
        if rmse_snap is not None:
            rmse_snap.save_html(str(Path(str(report_path)).with_suffix(".rmse.html")))
        res.report_path = str(report_path)

    if workspace:   # log to the dashboard last, so the signals snapshot knows which alerts fired
        ws, project = open_workspace(workspace)
        for snap in (drift_snap, _signals_snapshot(res, timestamp=timestamp, label=label), rmse_snap):
            if snap is not None:
                ws.add_run(project.id, snap)
    return res
