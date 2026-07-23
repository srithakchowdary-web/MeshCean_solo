"""
grader.py
---------
Turn the raw anomaly lists into:
  - a 0..1 score per node
  - a health bucket (healthy / warning / critical)
  - an executive summary across the whole pipeline

Aggregation rule: a node's score is a soft-OR over the severities of its
anomalies (1 - product(1 - sev)). This penalizes "many small issues" without
ever exceeding 1.0.
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np


HEALTHY, WARNING, CRITICAL = "healthy", "warning", "critical"


def score_node(anomalies: List[Dict[str, Any]]) -> float:
    if not anomalies:
        return 0.0
    survival = 1.0
    for a in anomalies:
        sev = float(a.get("severity", 0.0))
        sev = max(0.0, min(1.0, sev))
        survival *= 1.0 - sev
    return float(1.0 - survival)


def bucket(score: float) -> str:
    if score < 0.2:
        return HEALTHY
    if score < 0.5:
        return WARNING
    return CRITICAL


def score_pipeline(
    anomalies_by_stage: Dict[str, List[Dict[str, Any]]]
) -> Dict[str, float]:
    return {stage: score_node(a) for stage, a in anomalies_by_stage.items()}


def rank_by_failure(scores: Dict[str, float]) -> List[str]:
    return [s for s, _ in sorted(scores.items(), key=lambda kv: -kv[1])]


def executive_summary(scores: Dict[str, float]) -> Dict[str, Any]:
    buckets = {HEALTHY: 0, WARNING: 0, CRITICAL: 0}
    for s in scores.values():
        buckets[bucket(s)] += 1

    if buckets[CRITICAL] > 0:
        risk = "High"
    elif buckets[WARNING] >= 2:
        risk = "Medium"
    elif buckets[WARNING] == 1:
        risk = "Low-Medium"
    else:
        risk = "Low"

    return {
        "healthy": buckets[HEALTHY],
        "warning": buckets[WARNING],
        "critical": buckets[CRITICAL],
        "risk_level": risk,
        "worst_stage": rank_by_failure(scores)[0] if scores else None,
    }
