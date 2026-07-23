"""
failure_predictor.py
--------------------
Predict the most likely *root cause* node in the DAG.

Why not just "the worst score"? In a pipeline, downstream stages inherit
upstream damage, so the most-broken node is often not the *cause*. We train a
small RandomForest on synthetic labeled pipelines (cheap, runs at import time)
that learns to score "is this node the root cause?" from features like:

  - this node's own severity
  - max severity downstream
  - whether this node has upstream anomalies (it usually shouldn't, if it's root)
  - position in the DAG (early stages are more often roots)

At inference time we featurize the live pipeline the same way and pick the
argmax. If sklearn or training fails for any reason, we fall back to a
deterministic heuristic: the earliest node whose score is >= 0.2.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np

try:
    from sklearn.ensemble import RandomForestClassifier

    _HAS_SKLEARN = True
except Exception:  # pragma: no cover
    _HAS_SKLEARN = False


# ---------- feature engineering ---------------------------------------------

def _featurize(
    order: List[str],
    scores: Dict[str, float],
    anomalies_by_stage: Dict[str, List[Dict[str, Any]]],
) -> np.ndarray:
    n = len(order)
    feats = []
    for i, stage in enumerate(order):
        own = scores.get(stage, 0.0)
        downstream = [scores.get(s, 0.0) for s in order[i + 1 :]]
        upstream = [scores.get(s, 0.0) for s in order[:i]]
        anoms = anomalies_by_stage.get(stage, [])
        has_schema = any(
            a["type"] in ("columns_added", "columns_dropped", "dtype_changed")
            for a in anoms
        )
        has_dist = any(
            a["type"].startswith("distribution_drift") for a in anoms
        )
        feats.append(
            [
                own,
                max(downstream) if downstream else 0.0,
                np.mean(downstream) if downstream else 0.0,
                max(upstream) if upstream else 0.0,
                i / max(1, n - 1),  # normalized position
                float(has_schema),
                float(has_dist),
                float(len(anoms)),
            ]
        )
    return np.asarray(feats, dtype=float)


# ---------- synthetic training (runs once, in-memory) -----------------------

def _synthetic_dataset(n_pipelines: int = 400, rng: int = 0):
    rs = np.random.RandomState(rng)
    X, y = [], []
    for _ in range(n_pipelines):
        n = rs.randint(3, 8)
        root = rs.randint(0, n)
        scores = np.zeros(n)
        scores[root] = rs.uniform(0.4, 1.0)
        # Damage propagates downstream with decay
        for j in range(root + 1, n):
            scores[j] = scores[j - 1] * rs.uniform(0.4, 0.9)
        # Sprinkle baseline noise everywhere
        scores += rs.uniform(0.0, 0.1, size=n)
        scores = np.clip(scores, 0, 1)

        for i in range(n):
            downstream = scores[i + 1 :]
            upstream = scores[:i]
            X.append(
                [
                    scores[i],
                    downstream.max() if len(downstream) else 0.0,
                    downstream.mean() if len(downstream) else 0.0,
                    upstream.max() if len(upstream) else 0.0,
                    i / max(1, n - 1),
                    float(rs.rand() < 0.3),  # has_schema (random in synth)
                    float(rs.rand() < 0.3),  # has_dist
                    float(rs.randint(0, 5)),
                ]
            )
            y.append(1 if i == root else 0)
    return np.asarray(X, dtype=float), np.asarray(y, dtype=int)


_MODEL = None


def _get_model():
    global _MODEL
    if _MODEL is not None or not _HAS_SKLEARN:
        return _MODEL
    X, y = _synthetic_dataset()
    m = RandomForestClassifier(
        n_estimators=80, max_depth=6, random_state=0, n_jobs=1
    )
    m.fit(X, y)
    _MODEL = m
    return _MODEL


# ---------- public API ------------------------------------------------------

def predict_root_cause(
    order: List[str],
    scores: Dict[str, float],
    anomalies_by_stage: Dict[str, List[Dict[str, Any]]],
) -> Tuple[str, Dict[str, float]]:
    """Return (root_stage, per_stage_probability)."""
    if not order:
        return "", {}

    feats = _featurize(order, scores, anomalies_by_stage)
    model = _get_model()

    if model is None:
        # Heuristic fallback: earliest stage above warning threshold.
        for stage in order:
            if scores.get(stage, 0.0) >= 0.2:
                return stage, {s: float(scores.get(s, 0.0)) for s in order}
        return order[0], {s: 0.0 for s in order}

    probs = model.predict_proba(feats)[:, 1]
    probs = probs / probs.sum() if probs.sum() > 0 else probs
    per_stage = {s: float(p) for s, p in zip(order, probs)}
    root = max(per_stage, key=per_stage.get)
    return root, per_stage
