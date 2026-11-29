"""
SmartShield - Bulk CSV Analysis Module
Handles uploaded CSV files, validates required text columns,
cleans records, executes multi-model batch classification,
and produces downloadable prediction results and statistical summaries.
"""

import io
import logging
from typing import Tuple, Dict, Any
import pandas as pd
from src.prediction import get_detector

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def process_bulk_csv(file_buffer, model_choice: str = "voting_classifier") -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Validates, cleans, and runs batch predictions on uploaded CSV.
    
    Returns:
        (df_results, summary_metrics)
    """
    if isinstance(file_buffer, (bytes, bytearray)):
        df = pd.read_csv(io.BytesIO(file_buffer))
    elif isinstance(file_buffer, str):
        df = pd.read_csv(file_buffer)
    else:
        # Streamlit UploadedFile object or file-like buffer
        df = pd.read_csv(file_buffer)

    if df.empty:
        raise ValueError("Uploaded CSV file is empty.")

    # 1. Dynamic text column detection
    text_col = None
    candidates = ["text", "message", "sms", "email", "content", "body", "v2"]
    for col in df.columns:
        if col.lower().strip() in candidates:
            text_col = col
            break

    if not text_col:
        # Fall back to first object/string column with highest average character length
        str_cols = [c for c in df.columns if df[c].dtype == object]
        if str_cols:
            text_col = max(str_cols, key=lambda c: df[c].astype(str).str.len().mean())
        else:
            raise ValueError(f"No suitable text column detected in CSV columns: {list(df.columns)}")

    # 2. Data Cleaning
    initial_rows = len(df)
    df = df.dropna(subset=[text_col]).copy()
    df[text_col] = df[text_col].astype(str).str.strip()
    df = df[df[text_col].str.len() > 0]
    cleaned_rows = len(df)

    # 3. Model batch inference
    detector = get_detector()
    predictions = []
    confidences = []
    spam_probs = []

    for text in df[text_col]:
        res = detector.predict(text, model_choice=model_choice)
        predictions.append(res["predicted_label"])
        confidences.append(res["confidence_score"])
        spam_probs.append(res["spam_probability"])

    df["predicted_label"] = predictions
    df["confidence_score"] = confidences
    df["spam_probability"] = spam_probs
    df["model_used"] = "Extra Trees Classifier" if "extra" in model_choice.lower() else "Voting Classifier"

    # 4. Summary metrics
    spam_count = int((df["predicted_label"] == "Spam").sum())
    legit_count = int((df["predicted_label"] == "Legitimate").sum())
    total_valid = len(df)
    spam_pct = round((spam_count / total_valid * 100), 2) if total_valid > 0 else 0.0
    avg_conf = round(float(df["confidence_score"].mean()), 4) if total_valid > 0 else 0.0

    summary = {
        "initial_rows": initial_rows,
        "valid_processed_rows": total_valid,
        "dropped_rows": initial_rows - cleaned_rows,
        "text_column_used": text_col,
        "total_spam": spam_count,
        "total_legitimate": legit_count,
        "spam_percentage": spam_pct,
        "average_confidence": avg_conf,
        "model_selected": df["model_used"].iloc[0] if total_valid > 0 else model_choice
    }

    return df, summary
