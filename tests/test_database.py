"""
Tests for Database Operations, Schema Integrity and Parameterized Queries
"""

import os
import pytest
import pandas as pd
from sqlalchemy import text
from src.database import (
    init_db,
    ENGINE,
    log_live_prediction,
    get_prediction_history,
    get_kpi_summary,
    export_powerbi_tables
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_init_db_and_tables_exist():
    init_db()
    with ENGINE.connect() as conn:
        # Check messages table
        res_m = conn.execute(text("SELECT COUNT(*) FROM messages")).scalar()
        assert res_m is not None
        # Check predictions table
        res_p = conn.execute(text("SELECT COUNT(*) FROM predictions")).scalar()
        assert res_p is not None


def test_log_live_prediction():
    pred_id = log_live_prediction(
        text_msg="Test urgent prize message claim now",
        message_type="SMS",
        model_name="Voting Classifier",
        predicted_label="Spam",
        confidence_score=0.9850,
        actual_label="Spam"
    )
    assert pred_id is not None
    assert pred_id > 0

    # Retrieve and verify
    history = get_prediction_history(limit=5)
    assert len(history) > 0
    assert "Test urgent prize message claim now" in history["message_text"].values


def test_get_prediction_history_filters():
    # Filter by model
    df_voting = get_prediction_history(limit=10, model_name="Voting Classifier")
    if len(df_voting) > 0:
        assert (df_voting["model_name"] == "Voting Classifier").all()

    # Filter by label
    df_spam = get_prediction_history(limit=10, predicted_label="Spam")
    if len(df_spam) > 0:
        assert (df_spam["predicted_label"] == "Spam").all()


def test_get_kpi_summary():
    kpis = get_kpi_summary()
    assert "total_messages" in kpis
    assert "total_spam" in kpis
    assert "total_legitimate" in kpis
    assert "spam_percentage" in kpis
    assert kpis["total_messages"] >= 0


def test_export_powerbi_tables():
    export_powerbi_tables()
    export_dir = os.path.join(BASE_DIR, "data", "exports")
    assert os.path.exists(os.path.join(export_dir, "dim_messages.csv"))
    assert os.path.exists(os.path.join(export_dir, "fact_predictions.csv"))
