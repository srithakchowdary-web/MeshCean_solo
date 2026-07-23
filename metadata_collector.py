"""
metadata_collector.py
---------------------
Auto-extract a structural + statistical fingerprint from each stage's DataFrame.

The output is a plain dict that downstream modules (drift_detector, grader,
failure_predictor, recommender) consume. Keeping it JSON-serializable means we
can also cache it, show it in the UI, or ship it to an LLM.
"""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
import pandas as pd


def _col_stats(series: pd.Series) -> Dict[str, Any]:
    """Per-column profile. Numeric columns get distribution stats; everything
    else gets cardinality + top values."""
    s = series
    out: Dict[str, Any] = {
        "dtype": str(s.dtype),
        "null_count": int(s.isna().sum()),
        "null_pct": float(s.isna().mean()),
        "n_unique": int(s.nunique(dropna=True)),
    }

    if pd.api.types.is_numeric_dtype(s):
        clean = s.dropna().astype(float)
        if len(clean):
            out.update(
                {
                    "min": float(clean.min()),
                    "max": float(clean.max()),
                    "mean": float(clean.mean()),
                    "std": float(clean.std(ddof=0)),
                    "p25": float(clean.quantile(0.25)),
                    "p50": float(clean.quantile(0.50)),
                    "p75": float(clean.quantile(0.75)),
                    "sample": clean.sample(
                        min(1000, len(clean)), random_state=0
                    ).tolist(),
                }
            )
    else:
        # Categorical / object / datetime — keep value counts capped so we don't
        # blow memory on high-cardinality columns.
        vc = s.astype("string").value_counts(dropna=True).head(20)
        out["top_values"] = {str(k): int(v) for k, v in vc.items()}

    return out


def collect_metadata(df: pd.DataFrame, stage_name: str) -> Dict[str, Any]:
    """Build the full metadata blob for one pipeline stage."""
    return {
        "stage": stage_name,
        "row_count": int(len(df)),
        "col_count": int(df.shape[1]),
        "columns": list(df.columns),
        "column_order_hash": hash(tuple(df.columns)),
        "dtypes": {c: str(df[c].dtype) for c in df.columns},
        "null_counts": {c: int(df[c].isna().sum()) for c in df.columns},
        "memory_bytes": int(df.memory_usage(deep=True).sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "per_column": {c: _col_stats(df[c]) for c in df.columns},
    }


def collect_all(stage_frames: Dict[str, pd.DataFrame]) -> Dict[str, Dict[str, Any]]:
    """Convenience: run collect_metadata across the ordered pipeline."""
    return {name: collect_metadata(df, name) for name, df in stage_frames.items()}
