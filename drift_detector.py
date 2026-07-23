"""
drift_detector.py
-----------------
Compare adjacent pipeline stages and emit a structured list of anomalies.

Tests used:
  - Schema diff         : added/dropped/reordered columns, dtype changes
  - Row-count shift     : pct change vs upstream
  - Null-rate spike     : per-column null rate delta
  - KS test             : numeric distribution drift (continuous)
  - Chi-square test     : categorical distribution drift
  - IsolationForest     : multivariate outlier rate on numeric columns

Each anomaly is a dict with a `severity` in [0, 1] so grader.py can aggregate
them into a single node score.
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import IsolationForest


# ---------- helpers ----------------------------------------------------------

def _sev(value: float, soft: float, hard: float) -> float:
    """Map a raw signal to a 0..1 severity using two thresholds."""
    if value <= soft:
        return 0.0
    if value >= hard:
        return 1.0
    return float((value - soft) / (hard - soft))


# ---------- individual checks ------------------------------------------------

def schema_diff(prev_meta: dict, curr_meta: dict) -> List[Dict[str, Any]]:
    anomalies = []
    prev_cols, curr_cols = set(prev_meta["columns"]), set(curr_meta["columns"])

    added = curr_cols - prev_cols
    dropped = prev_cols - curr_cols
    if added:
        anomalies.append(
            {
                "type": "columns_added",
                "columns": sorted(added),
                "severity": min(1.0, 0.2 + 0.1 * len(added)),
            }
        )
    if dropped:
        anomalies.append(
            {
                "type": "columns_dropped",
                "columns": sorted(dropped),
                "severity": min(1.0, 0.4 + 0.15 * len(dropped)),
            }
        )

    for col in prev_cols & curr_cols:
        if prev_meta["dtypes"][col] != curr_meta["dtypes"][col]:
            anomalies.append(
                {
                    "type": "dtype_changed",
                    "column": col,
                    "from": prev_meta["dtypes"][col],
                    "to": curr_meta["dtypes"][col],
                    "severity": 0.6,
                }
            )
    return anomalies


def row_count_shift(prev_meta: dict, curr_meta: dict) -> List[Dict[str, Any]]:
    prev_n, curr_n = prev_meta["row_count"], curr_meta["row_count"]
    if prev_n == 0:
        return []
    pct = abs(curr_n - prev_n) / prev_n
    if pct < 0.05:
        return []
    return [
        {
            "type": "row_count_shift",
            "from": prev_n,
            "to": curr_n,
            "pct_change": pct,
            "severity": _sev(pct, soft=0.05, hard=0.5),
        }
    ]


def null_rate_spike(prev_meta: dict, curr_meta: dict) -> List[Dict[str, Any]]:
    anomalies = []
    shared = set(prev_meta["columns"]) & set(curr_meta["columns"])
    for col in shared:
        p_prev = prev_meta["per_column"][col].get("null_pct", 0.0)
        p_curr = curr_meta["per_column"][col].get("null_pct", 0.0)
        delta = p_curr - p_prev
        if delta > 0.05:
            anomalies.append(
                {
                    "type": "null_rate_spike",
                    "column": col,
                    "from": p_prev,
                    "to": p_curr,
                    "severity": _sev(delta, soft=0.05, hard=0.4),
                }
            )
    return anomalies


def ks_drift(
    prev_df: pd.DataFrame, curr_df: pd.DataFrame, p_threshold: float = 0.01
) -> List[Dict[str, Any]]:
    """Kolmogorov-Smirnov 2-sample test on shared numeric columns."""
    anomalies = []
    shared = [
        c
        for c in prev_df.columns
        if c in curr_df.columns
        and pd.api.types.is_numeric_dtype(prev_df[c])
        and pd.api.types.is_numeric_dtype(curr_df[c])
    ]
    for col in shared:
        a = prev_df[col].dropna().to_numpy(dtype=float)
        b = curr_df[col].dropna().to_numpy(dtype=float)
        if len(a) < 30 or len(b) < 30:
            continue
        stat, p = stats.ks_2samp(a, b)
        if p < p_threshold:
            anomalies.append(
                {
                    "type": "distribution_drift_ks",
                    "column": col,
                    "ks_stat": float(stat),
                    "p_value": float(p),
                    "severity": _sev(float(stat), soft=0.1, hard=0.5),
                }
            )
    return anomalies


def chi_square_drift(
    prev_df: pd.DataFrame,
    curr_df: pd.DataFrame,
    p_threshold: float = 0.01,
    max_categories: int = 50,
) -> List[Dict[str, Any]]:
    """Chi-square test on shared categorical columns."""
    anomalies = []
    shared = [
        c
        for c in prev_df.columns
        if c in curr_df.columns
        and not pd.api.types.is_numeric_dtype(prev_df[c])
        and not pd.api.types.is_numeric_dtype(curr_df[c])
    ]
    for col in shared:
        a = prev_df[col].astype("string").dropna()
        b = curr_df[col].astype("string").dropna()
        if a.empty or b.empty:
            continue
        cats = pd.Index(a.unique()).union(b.unique())
        if len(cats) > max_categories:
            continue
        contingency = pd.DataFrame(
            {
                "prev": a.value_counts().reindex(cats, fill_value=0),
                "curr": b.value_counts().reindex(cats, fill_value=0),
            }
        )
        # Need at least one non-zero row in each column.
        if contingency.sum().min() == 0:
            continue
        try:
            chi2, p, _, _ = stats.chi2_contingency(
                contingency.to_numpy(dtype=float)
            )
        except ValueError:
            continue
        if p < p_threshold:
            anomalies.append(
                {
                    "type": "distribution_drift_chi2",
                    "column": col,
                    "chi2": float(chi2),
                    "p_value": float(p),
                    "severity": _sev(1.0 - float(p), soft=0.99, hard=0.9999),
                }
            )
    return anomalies


def isolation_forest_outliers(
    curr_df: pd.DataFrame,
    contamination: float = 0.05,
    sample_size: int = 50_000,
    random_state: int = 0,
) -> List[Dict[str, Any]]:
    """Multivariate outlier rate on numeric columns of the current stage."""
    num = curr_df.select_dtypes(include=[np.number]).dropna(axis=1, how="all")
    if num.shape[1] == 0 or len(num) < 100:
        return []
    if len(num) > sample_size:
        num = num.sample(sample_size, random_state=random_state)
    num = num.fillna(num.median(numeric_only=True))

    model = IsolationForest(
        n_estimators=100, contamination=contamination, random_state=random_state
    )
    preds = model.fit_predict(num.to_numpy())
    outlier_rate = float((preds == -1).mean())
    excess = max(0.0, outlier_rate - contamination)
    if excess < 0.02:
        return []
    return [
        {
            "type": "multivariate_outliers",
            "outlier_rate": outlier_rate,
            "expected_rate": contamination,
            "severity": _sev(excess, soft=0.02, hard=0.20),
        }
    ]


# ---------- top-level API ----------------------------------------------------

def detect_between(
    prev_df: pd.DataFrame,
    curr_df: pd.DataFrame,
    prev_meta: dict,
    curr_meta: dict,
) -> List[Dict[str, Any]]:
    """Run every check between an upstream and downstream stage."""
    anomalies: List[Dict[str, Any]] = []
    anomalies += schema_diff(prev_meta, curr_meta)
    anomalies += row_count_shift(prev_meta, curr_meta)
    anomalies += null_rate_spike(prev_meta, curr_meta)
    anomalies += ks_drift(prev_df, curr_df)
    anomalies += chi_square_drift(prev_df, curr_df)
    anomalies += isolation_forest_outliers(curr_df)
    return anomalies


def detect_pipeline(
    frames: Dict[str, pd.DataFrame],
    metadata: Dict[str, dict],
    order: List[str],
) -> Dict[str, List[Dict[str, Any]]]:
    """Walk the pipeline in order and collect per-stage anomalies.

    The first stage has nothing upstream, so it only gets self-checks
    (isolation forest)."""
    out: Dict[str, List[Dict[str, Any]]] = {}
    for i, stage in enumerate(order):
        if i == 0:
            out[stage] = isolation_forest_outliers(frames[stage])
            continue
        prev = order[i - 1]
        out[stage] = detect_between(
            frames[prev], frames[stage], metadata[prev], metadata[stage]
        )
    return out
