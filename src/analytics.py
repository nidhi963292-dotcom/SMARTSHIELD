"""
SmartShield - Analytics Visualization Engine
Generates interactive Plotly figures and aggregated KPIs
for the Streamlit Analytics Dashboard and Model Comparison sections.
"""

import os
import sys
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sqlalchemy import text

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.database import ENGINE, init_db


def plot_label_distribution():
    init_db()
    with ENGINE.connect() as conn:
        df = pd.read_sql(text("SELECT actual_label, COUNT(*) as count FROM messages GROUP BY actual_label"), conn)

    if df.empty:
        return go.Figure()

    fig = px.pie(
        df,
        values="count",
        names="actual_label",
        color="actual_label",
        color_discrete_map={"Legitimate": "#2ecc71", "Spam": "#e74c3c"},
        hole=0.45,
        title="Spam vs. Legitimate Class Distribution"
    )
    fig.update_traces(textposition="inside", textinfo="percent+label+value")
    fig.update_layout(margin=dict(l=20, r=20, t=40, b=20), height=350)
    return fig


def plot_channel_breakdown():
    init_db()
    with ENGINE.connect() as conn:
        df = pd.read_sql(text("""
            SELECT message_type, actual_label, COUNT(*) as count 
            FROM messages 
            GROUP BY message_type, actual_label
        """), conn)

    if df.empty:
        return go.Figure()

    fig = px.bar(
        df,
        x="message_type",
        y="count",
        color="actual_label",
        barmode="group",
        color_discrete_map={"Legitimate": "#2ecc71", "Spam": "#e74c3c"},
        title="Communication Channel Breakdown (SMS vs Email)",
        labels={"message_type": "Message Channel", "count": "Message Volume", "actual_label": "Label"}
    )
    fig.update_layout(margin=dict(l=20, r=20, t=40, b=20), height=350)
    return fig


def plot_length_distribution():
    init_db()
    with ENGINE.connect() as conn:
        df = pd.read_sql(text("""
            SELECT actual_label, char_count 
            FROM messages 
            WHERE char_count <= 1500
        """), conn)

    if df.empty:
        return go.Figure()

    fig = px.histogram(
        df,
        x="char_count",
        color="actual_label",
        nbins=50,
        marginal="box",
        opacity=0.65,
        color_discrete_map={"Legitimate": "#2ecc71", "Spam": "#e74c3c"},
        title="Character Length Distribution by Classification (Capped at 1500 chars)",
        labels={"char_count": "Character Count", "actual_label": "Label"}
    )
    fig.update_layout(margin=dict(l=20, r=20, t=40, b=20), height=380, barmode="overlay")
    return fig


def plot_model_comparison_bars():
    eval_csv = os.path.join(BASE_DIR, "reports", "model_comparison.csv")
    if not os.path.exists(eval_csv):
        return go.Figure()

    df = pd.read_csv(eval_csv)
    melted = df.melt(
        id_vars=["model_name"],
        value_vars=["accuracy", "precision", "recall", "f1_score"],
        var_name="Metric",
        value_name="Score"
    )
    melted["Metric"] = melted["Metric"].str.replace("_", " ").str.title()
    melted["Score_Pct"] = (melted["Score"] * 100).round(2)

    fig = px.bar(
        melted,
        x="Metric",
        y="Score_Pct",
        color="model_name",
        barmode="group",
        color_discrete_sequence=["#3498db", "#9b59b6"],
        title="Benchmark Model Performance Comparison (Voting Classifier vs Extra Trees)",
        labels={"Score_Pct": "Score (%)", "model_name": "Model Architecture"}
    )
    fig.update_layout(yaxis=dict(range=[70, 100]), margin=dict(l=20, r=20, t=40, b=20), height=380)
    return fig


def plot_confidence_distribution():
    init_db()
    with ENGINE.connect() as conn:
        df = pd.read_sql(text("SELECT model_name, predicted_label, confidence_score FROM predictions"), conn)

    if df.empty:
        return go.Figure()

    fig = px.histogram(
        df,
        x="confidence_score",
        color="predicted_label",
        facet_col="model_name",
        nbins=30,
        color_discrete_map={"Legitimate": "#2ecc71", "Spam": "#e74c3c"},
        title="Prediction Confidence Score Distribution by Model & Target",
        labels={"confidence_score": "Confidence Score (0.0 to 1.0)", "predicted_label": "Prediction"}
    )
    fig.update_layout(margin=dict(l=20, r=20, t=40, b=20), height=350)
    return fig
