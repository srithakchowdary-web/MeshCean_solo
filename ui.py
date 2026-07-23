"""
ui.py
-----
MeshClean — Data Pipeline Health Checker.

Run:
    streamlit run ui.py

Flow:
    1. Upload one CSV per pipeline stage.
    2. Confirm stage order (drag in the sidebar).
    3. We profile each stage, run drift detection, score nodes, predict the
       root cause, and render an interactive DAG + executive summary.
    4. Optionally send the aggregated snapshot to Claude for a plain-English
       explanation (opt-in checkbox).
"""

from __future__ import annotations

import io
from typing import Dict, List

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from environment import attach_metadata, attach_scores, build_linear_dag
from drift_detector import detect_pipeline
from failure_predictor import predict_root_cause
from grader import bucket, executive_summary, score_pipeline
from metadata_collector import collect_all
from recommender import explain


# ---------- page config ------------------------------------------------------

st.set_page_config(page_title="MeshClean", layout="wide", page_icon="🩺")
st.title("🩺 MeshClean — Data Pipeline Health Checker")
st.caption(
    "Upload the CSVs that flow through your pipeline. We diff them, score each "
    "stage, and tell you what most likely broke."
)


# ---------- sidebar: upload + order -----------------------------------------

with st.sidebar:
    st.header("1. Upload stage CSVs")
    files = st.file_uploader(
        "One CSV per pipeline stage",
        type=["csv"],
        accept_multiple_files=True,
    )

    st.header("2. Confirm stage order")
    if files:
        default_order = [f.name for f in files]
        order = st.multiselect(
            "Drag to reorder (upstream → downstream)",
            options=default_order,
            default=default_order,
        )
    else:
        order = []

    st.header("3. LLM explanation (optional)")
    allow_llm = st.checkbox(
        "Send aggregated snapshot to Claude",
        value=False,
        help="Only metadata + anomaly summaries are sent. Raw rows never leave.",
    )
    api_key = st.text_input("ANTHROPIC_API_KEY (optional)", type="password")


# ---------- guard rails ------------------------------------------------------

if not files:
    st.info("Upload at least two CSVs in the sidebar to start.")
    st.stop()

if len(order) < 2:
    st.warning("Select at least two stages in the desired order.")
    st.stop()


# ---------- load frames ------------------------------------------------------

@st.cache_data(show_spinner=False)
def _read(file_bytes: bytes, name: str) -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(file_bytes))


frames: Dict[str, pd.DataFrame] = {}
for f in files:
    if f.name in order:
        frames[f.name] = _read(f.getvalue(), f.name)


# ---------- pipeline analysis ------------------------------------------------

with st.spinner("Profiling stages…"):
    metadata = collect_all(frames)

with st.spinner("Running drift detection…"):
    anomalies_by_stage = detect_pipeline(frames, metadata, order)

scores = score_pipeline(anomalies_by_stage)
root_stage, root_probs = predict_root_cause(order, scores, anomalies_by_stage)
summary = executive_summary(scores)


# ---------- executive view ---------------------------------------------------

st.subheader("Executive view")
c1, c2, c3, c4 = st.columns(4)
c1.metric("🟢 Healthy", summary["healthy"])
c2.metric("🟡 Warning", summary["warning"])
c3.metric("🔴 Critical", summary["critical"])
c4.metric("Risk level", summary["risk_level"])

if summary["worst_stage"]:
    st.write(
        f"**Predicted root cause:** `{root_stage}`  "
        f"(probability { root_probs.get(root_stage, 0.0):.0%})"
    )


# ---------- DAG visualization ------------------------------------------------

COLORS = {"healthy": "#22c55e", "warning": "#eab308", "critical": "#ef4444"}


def render_dag(order: List[str], scores: Dict[str, float], root: str) -> go.Figure:
    """Vertical DAG with color-coded nodes; root cause gets a thick border."""
    n = len(order)
    xs = [0.5] * n
    ys = list(range(n, 0, -1))  # top -> bottom

    # Edges
    edge_x, edge_y = [], []
    for i in range(n - 1):
        edge_x += [xs[i], xs[i + 1], None]
        edge_y += [ys[i], ys[i + 1], None]

    node_colors = [COLORS[bucket(scores.get(s, 0.0))] for s in order]
    line_widths = [6 if s == root else 2 for s in order]
    line_colors = ["#7f1d1d" if s == root else "#1f2937" for s in order]
    labels = [
        f"{s}<br>score={scores.get(s, 0.0):.2f}" for s in order
    ]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=edge_x,
            y=edge_y,
            mode="lines",
            line=dict(color="#9ca3af", width=2),
            hoverinfo="skip",
            showlegend=False,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=xs,
            y=ys,
            mode="markers+text",
            text=labels,
            textposition="middle right",
            marker=dict(
                size=44,
                color=node_colors,
                line=dict(width=line_widths, color=line_colors),
            ),
            hovertext=[
                f"{s}<br>health={bucket(scores.get(s, 0.0))}<br>"
                f"anomalies={len(anomalies_by_stage.get(s, []))}"
                for s in order
            ],
            hoverinfo="text",
            showlegend=False,
        )
    )
    fig.update_layout(
        height=120 * n + 80,
        margin=dict(l=20, r=20, t=20, b=20),
        xaxis=dict(visible=False, range=[0, 2]),
        yaxis=dict(visible=False),
        plot_bgcolor="white",
    )
    return fig


left, right = st.columns([1, 1])

with left:
    st.subheader("Pipeline flow")
    st.plotly_chart(render_dag(order, scores, root_stage), use_container_width=True)

with right:
    st.subheader("Stage detail")
    selected = st.selectbox("Inspect stage", options=order, index=order.index(root_stage))
    meta = metadata[selected]
    score = scores[selected]
    badge = {"healthy": "🟢", "warning": "🟡", "critical": "🔴"}[bucket(score)]

    st.markdown(f"### {badge} {selected}  ·  score `{score:.2f}`")
    m1, m2, m3 = st.columns(3)
    m1.metric("Rows", f"{meta['row_count']:,}")
    m2.metric("Columns", meta["col_count"])
    m3.metric("Duplicates", meta["duplicate_rows"])

    st.markdown("**Anomalies**")
    anoms = anomalies_by_stage.get(selected, [])
    if not anoms:
        st.success("No anomalies detected for this stage.")
    else:
        st.dataframe(pd.DataFrame(anoms), use_container_width=True)

    with st.expander("Column profile"):
        st.json(meta["per_column"])


# ---------- recommendation ---------------------------------------------------

st.subheader("What likely broke + how to fix it")
with st.spinner("Generating explanation…"):
    result = explain(
        pipeline_order=order,
        scores=scores,
        anomalies_by_stage=anomalies_by_stage,
        root_stage=root_stage,
        allow_llm=allow_llm,
        api_key=api_key or None,
    )

st.markdown(f"**Pattern:** `{result['pattern']}`  ·  "
            f"{'LLM' if result['used_llm'] else 'template'} explanation")
st.write(result["summary"])

# ---------- build a DAG object for downstream consumers (optional) ----------

g = build_linear_dag(order)
attach_metadata(g, metadata)
attach_scores(g, scores)
