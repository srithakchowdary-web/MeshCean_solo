"""
recommender.py
--------------
Two responsibilities:

1) Cluster the observed anomaly pattern against known failure archetypes
   using K-Means on a hand-built feature vector. This gives a fast, offline
   "what kind of break is this?" label even without an LLM.

2) Optionally call the Claude API to produce a plain-English summary +
   remediation steps. The LLM call is OPT-IN: the UI must pass
   `allow_llm=True`, and we only send aggregated metadata, never raw rows.

Both functions degrade gracefully — if anthropic is missing or no API key
is set, we return a templated summary built from the cluster label and the
top anomalies.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional

import numpy as np

try:
    from sklearn.cluster import KMeans

    _HAS_SKLEARN = True
except Exception:  # pragma: no cover
    _HAS_SKLEARN = False

try:
    import anthropic  # type: ignore

    _HAS_ANTHROPIC = True
except Exception:  # pragma: no cover
    _HAS_ANTHROPIC = False


# ---------- archetypes ------------------------------------------------------

# Each archetype is a vector aligned with _vectorize() below.
# Order: [schema_change, row_shift, null_spike, dist_drift, mv_outliers]
_ARCHETYPES = {
    "schema_break": np.array([1.0, 0.2, 0.1, 0.1, 0.1]),
    "upstream_data_loss": np.array([0.1, 1.0, 0.6, 0.2, 0.1]),
    "ingestion_quality_drop": np.array([0.1, 0.2, 1.0, 0.3, 0.2]),
    "distribution_drift": np.array([0.1, 0.1, 0.1, 1.0, 0.5]),
    "transformation_bug": np.array([0.3, 0.3, 0.3, 0.6, 1.0]),
}


def _vectorize(anomalies: List[Dict[str, Any]]) -> np.ndarray:
    v = np.zeros(5)
    for a in anomalies:
        sev = float(a.get("severity", 0.0))
        t = a["type"]
        if t in ("columns_added", "columns_dropped", "dtype_changed"):
            v[0] = max(v[0], sev)
        elif t == "row_count_shift":
            v[1] = max(v[1], sev)
        elif t == "null_rate_spike":
            v[2] = max(v[2], sev)
        elif t.startswith("distribution_drift"):
            v[3] = max(v[3], sev)
        elif t == "multivariate_outliers":
            v[4] = max(v[4], sev)
    return v


def classify_pattern(anomalies: List[Dict[str, Any]]) -> str:
    """Nearest-archetype label. Uses K-Means centroids when available; falls
    back to plain cosine-distance to the archetype dict otherwise."""
    v = _vectorize(anomalies)
    if v.sum() == 0:
        return "no_issue"

    names = list(_ARCHETYPES.keys())
    centroids = np.stack([_ARCHETYPES[n] for n in names])

    if _HAS_SKLEARN:
        # Fit K-Means on the archetypes so we get a stable assignment rule.
        km = KMeans(n_clusters=len(names), n_init=10, random_state=0).fit(centroids)
        # Map cluster id -> archetype name by nearest centroid.
        cluster_to_name = {}
        for i, c in enumerate(km.cluster_centers_):
            j = int(np.argmin(np.linalg.norm(centroids - c, axis=1)))
            cluster_to_name[i] = names[j]
        cid = int(km.predict(v.reshape(1, -1))[0])
        return cluster_to_name[cid]

    # Fallback: nearest archetype by L2.
    dists = np.linalg.norm(centroids - v, axis=1)
    return names[int(np.argmin(dists))]


# ---------- LLM explanation -------------------------------------------------

_TEMPLATED = {
    "schema_break": "Schema changed between stages (columns added/dropped or "
    "dtype changed). Check upstream extractor / transform code.",
    "upstream_data_loss": "Row count dropped sharply and nulls spiked. Likely "
    "a failed join, filter regression, or partial extract from upstream.",
    "ingestion_quality_drop": "Null rates spiked on key columns. Source system "
    "may be sending malformed payloads or the parser is silently dropping fields.",
    "distribution_drift": "Numeric / categorical distributions shifted "
    "significantly. Verify source population, sampling, or time window.",
    "transformation_bug": "Multivariate outliers and drift co-occur. A recent "
    "transformation change is the most likely culprit.",
    "no_issue": "No significant anomalies detected.",
}


def _build_payload(
    pipeline_order: List[str],
    scores: Dict[str, float],
    anomalies_by_stage: Dict[str, List[Dict[str, Any]]],
    root_stage: str,
) -> Dict[str, Any]:
    return {
        "pipeline_order": pipeline_order,
        "scores": {k: round(v, 3) for k, v in scores.items()},
        "predicted_root_cause": root_stage,
        "anomalies": {
            stage: [
                {k: v for k, v in a.items() if k != "sample"}
                for a in anomalies_by_stage.get(stage, [])
            ]
            for stage in pipeline_order
        },
    }


def explain(
    pipeline_order: List[str],
    scores: Dict[str, float],
    anomalies_by_stage: Dict[str, List[Dict[str, Any]]],
    root_stage: str,
    allow_llm: bool = False,
    api_key: Optional[str] = None,
    model: str = "claude-3-5-sonnet-latest",
) -> Dict[str, Any]:
    """Return {'pattern': str, 'summary': str, 'used_llm': bool}."""
    pattern = classify_pattern(anomalies_by_stage.get(root_stage, []))

    if not allow_llm:
        return {
            "pattern": pattern,
            "summary": _TEMPLATED.get(pattern, "Investigate the flagged stage."),
            "used_llm": False,
        }

    key = api_key or os.getenv("ANTHROPIC_API_KEY")
    if not (_HAS_ANTHROPIC and key):
        return {
            "pattern": pattern,
            "summary": _TEMPLATED.get(pattern, "Investigate the flagged stage.")
            + "  (LLM unavailable — install `anthropic` and set ANTHROPIC_API_KEY.)",
            "used_llm": False,
        }

    payload = _build_payload(pipeline_order, scores, anomalies_by_stage, root_stage)
    prompt = (
        "You are a senior data engineer. Given this pipeline health snapshot, "
        "in under 150 words: (1) state what most likely broke, (2) name the "
        "stage and column(s) involved, (3) give 2-3 concrete remediation steps. "
        "Be specific. Avoid hedging.\n\n"
        f"```json\n{json.dumps(payload, indent=2)}\n```"
    )

    try:
        client = anthropic.Anthropic(api_key=key)
        msg = client.messages.create(
            model=model,
            max_tokens=400,
            messages=[{"role": "user", "content": prompt}],
        )
        text = "".join(
            block.text for block in msg.content if getattr(block, "type", "") == "text"
        )
        return {"pattern": pattern, "summary": text.strip(), "used_llm": True}
    except Exception as e:  # pragma: no cover
        return {
            "pattern": pattern,
            "summary": _TEMPLATED.get(pattern, "Investigate the flagged stage.")
            + f"  (LLM call failed: {e})",
            "used_llm": False,
        }
