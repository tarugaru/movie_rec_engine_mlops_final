"""Alert thresholds and the signal names shared by the injector (what SHOULD fire) and the wrapper (what DOES)."""
from __future__ import annotations

from dataclasses import dataclass

# --- signal names -------------------------------------------------------------------------------------------
DATA_DRIFT = "data_drift"              # PSI on one or more feature columns >= alert level
PREDICTION_DRIFT = "prediction_drift"  # PSI on the prediction column >= alert level
RMSE_RISE = "rmse_rise"                # RMSE > baseline by more than rmse_rel (needs backfilled labels)
NDCG_DROP = "ndcg_drop"                # NDCG@10 < baseline by more than ndcg_rel (needs labels + rankings)
UNSEEN_IDS = "unseen_id_rate"          # share of requests on unseen users/movies above unseen_id_rate
RANGE_VIOLATION = "range_violation"    # value outside allowed range / allowed set
SCHEMA_MISMATCH = "schema_mismatch"    # column missing, unexpected, or wrong dtype
HTTP_422 = "http_422"                  # API rejected the request (checked from the API replay, not Evidently)

# Signals shown on the dashboard. HTTP_422 is raised when the replay passes http_422_rate to run_monitoring().
ALERT_SIGNALS = [DATA_DRIFT, PREDICTION_DRIFT, RMSE_RISE, NDCG_DROP, UNSEEN_IDS, RANGE_VIOLATION, SCHEMA_MISMATCH,
                 HTTP_422]

@dataclass(frozen=True)
class Thresholds:
    psi_watch: float = 0.1             # "watch" level (warning only)
    psi_alert: float = 0.2             # alert level; re-tune in Week 3 using docs/noise_floor_summary.json
    rmse_rel: float = 0.15             # alert if RMSE is > 15% above baseline
    ndcg_rel: float = 0.15             # alert if NDCG@10 is > 15% below baseline
    unseen_id_rate: float = 0.10       # alert if > 10% of requests use unseen user/movie ids
    http_422_rate: float = 0.01        # alert if > 1% of requests are rejected by API validation (HTTP 422)
    min_rows: int = 200                # below this a batch is too small to judge drift reliably
    