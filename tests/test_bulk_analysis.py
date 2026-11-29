"""
Tests for Bulk CSV Ingestion, Validation and Batch Classification
"""

import io
import pytest
import pandas as pd
from src.bulk_analysis import process_bulk_csv


def test_process_bulk_csv_valid():
    csv_data = """message,channel
"URGENT: Your bank account is suspended! Call 08001234 now to unfreeze",SMS
"Hey team, don't forget the product sync meeting at 2pm today",Email
"WINNER! Congratulations, you have been selected for a $500 voucher",SMS
"Hi Mom, I will arrive home around 6pm tonight",SMS
"""
    file_buffer = io.BytesIO(csv_data.encode("utf-8"))
    df_res, summary = process_bulk_csv(file_buffer, model_choice="voting_classifier")

    assert len(df_res) == 4
    assert "predicted_label" in df_res.columns
    assert "confidence_score" in df_res.columns
    assert "spam_probability" in df_res.columns
    assert summary["total_spam"] >= 1
    assert summary["total_legitimate"] >= 1
    assert summary["text_column_used"] == "message"


def test_process_bulk_csv_missing_values_handled():
    csv_data = """text
"Valid legitimate email message regarding project budget"

"   "
"URGENT claim your lottery cash now free"
"""
    file_buffer = io.BytesIO(csv_data.encode("utf-8"))
    df_res, summary = process_bulk_csv(file_buffer, model_choice="extra_trees")

    # The empty rows should be cleanly filtered out
    assert len(df_res) == 2
    assert summary["dropped_rows"] >= 1


def test_process_bulk_csv_empty_fails():
    file_buffer = io.BytesIO(b"")
    with pytest.raises(Exception):
        process_bulk_csv(file_buffer)
