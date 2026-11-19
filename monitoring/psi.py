"""Population Stability Index (PSI), the drift statistic used for thresholds across the project.

PSI = sum((cur_i - ref_i) * ln(cur_i / ref_i)) over bins. Rule of thumb: < 0.1 stable, 0.1-0.2 watch, > 0.2 shift.
Numeric columns with many distinct values are binned on the REFERENCE quantiles; low-cardinality columns
(binary genre flags, age codes, gender) are treated as categories.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

EPS = 1e-4  # floor for empty bins so ln() stays finite


def _proportions(counts: np.ndarray) -> np.ndarray:
    p = counts / max(counts.sum(), 1)
    return np.clip(p, EPS, None)


def psi(reference: pd.Series, current: pd.Series, bins: int = 10, max_categories: int = 25) -> float:
    ref = reference.dropna()
    cur = current.dropna()
    if len(ref) == 0 or len(cur) == 0:
        return float("nan")
    categorical = not pd.api.types.is_numeric_dtype(ref) or ref.nunique() <= max_categories
    if categorical:
        cats = sorted(set(ref.unique()) | set(cur.unique()), key=str)
        r = ref.value_counts().reindex(cats, fill_value=0).to_numpy(dtype=float)
        c = cur.value_counts().reindex(cats, fill_value=0).to_numpy(dtype=float)
    else:
        edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
        edges[0], edges[-1] = -np.inf, np.inf   # values outside the reference range land in the end bins
        r = np.histogram(ref, bins=edges)[0].astype(float)
        c = np.histogram(cur, bins=edges)[0].astype(float)
    rp, cp = _proportions(r), _proportions(c)
    return float(np.sum((cp - rp) * np.log(cp / rp)))


def psi_table(reference: pd.DataFrame, current: pd.DataFrame, columns: list[str]) -> pd.Series:
    """PSI per column (columns missing from either frame come back NaN, never an exception)."""
    return pd.Series({c: psi(reference[c], current[c]) if c in reference and c in current else float("nan")
                      for c in columns}, name="psi")
