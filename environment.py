"""
environment.py
--------------
Build the pipeline DAG using NetworkX.

For MVP the user confirms a linear order (CRM -> Raw -> Transform -> Warehouse
-> Model), but the data structure is a true DiGraph so we can extend to
branching pipelines later without rewriting downstream code.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Tuple

import networkx as nx


def build_linear_dag(stage_order: Iterable[str]) -> nx.DiGraph:
    """Build a linear DAG from an ordered list of stage names."""
    g = nx.DiGraph()
    prev = None
    for stage in stage_order:
        g.add_node(stage)
        if prev is not None:
            g.add_edge(prev, stage)
        prev = stage
    return g


def attach_metadata(g: nx.DiGraph, metadata_by_stage: Dict[str, dict]) -> nx.DiGraph:
    """Attach the metadata_collector output to each node as node attributes."""
    for stage, meta in metadata_by_stage.items():
        if stage in g.nodes:
            g.nodes[stage]["metadata"] = meta
    return g


def attach_scores(g: nx.DiGraph, scores: Dict[str, float]) -> nx.DiGraph:
    """Attach grader output (0..1 anomaly score) per node."""
    for stage, score in scores.items():
        if stage in g.nodes:
            g.nodes[stage]["score"] = float(score)
            g.nodes[stage]["health"] = _bucket(score)
    return g


def _bucket(score: float) -> str:
    if score < 0.2:
        return "healthy"
    if score < 0.5:
        return "warning"
    return "critical"


def topological_stages(g: nx.DiGraph) -> List[str]:
    return list(nx.topological_sort(g))


def edges(g: nx.DiGraph) -> List[Tuple[str, str]]:
    return list(g.edges())
