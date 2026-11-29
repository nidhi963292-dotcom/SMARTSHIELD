"""
SmartShield - Data Cleaning & Standardization Module
Handles missing values, duplicate detection, schema standardization,
label normalization (Spam / Legitimate), length feature engineering,
and clean data consolidation.
"""

import os
import re
import json
import logging
import pandas as pd
import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_RAW_DIR = os.path.join(BASE_DIR, "data", "raw")
DATA_PROC_DIR = os.path.join(BASE_DIR, "data", "processed")


def standardize_text(text: str) -> str:
    """Basic whitespace and encoding standardization without stripping linguistic features."""
    if not isinstance(text, str):
        return ""
    # Normalize carriage returns and weird whitespace
    text = text.replace("\r\n", " ").replace("\r", " ").replace("\n", " ")
    # Replace multiple spaces with a single space
    text = re.sub(r"\s+", " ", text).strip()
    return text


def clean_sms_data(input_path: str = None) -> pd.DataFrame:
    """Loads and standardizes SMS dataset."""
    if input_path is None:
        input_path = os.path.join(DATA_RAW_DIR, "sms_spam_raw.csv")

    logging.info("Cleaning SMS raw data from %s", input_path)
    df = pd.read_csv(input_path)

    # Standardize column names
    col_map = {}
    for col in df.columns:
        c_low = col.lower().strip()
        if c_low in ["label", "v1", "class"]:
            col_map[col] = "raw_label"
        elif c_low in ["text", "v2", "sms", "message"]:
            col_map[col] = "text"
    df = df.rename(columns=col_map)

    # Ensure required columns exist
    df = df[["raw_label", "text"]].copy()

    # Drop nulls
    initial_count = len(df)
    df = df.dropna(subset=["raw_label", "text"])

    # Clean text
    df["text"] = df["text"].astype(str).apply(standardize_text)
    df = df[df["text"].str.len() > 0]

    # Map label to standard Spam / Legitimate and label_num (1 / 0)
    def map_label(val):
        s = str(val).lower().strip()
        if s in ["spam", "1", "1.0"]:
            return "Spam", 1
        return "Legitimate", 0

    labels_mapped = df["raw_label"].apply(map_label)
    df["label"] = [item[0] for item in labels_mapped]
    df["label_num"] = [item[1] for item in labels_mapped]
    df["message_type"] = "SMS"

    # Remove duplicates
    duplicates_count = df.duplicated(subset=["text"]).sum()
    df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)

    logging.info("SMS Cleaning: %d raw -> %d duplicates removed -> %d clean rows",
                 initial_count, duplicates_count, len(df))
    return df[["text", "label", "label_num", "message_type"]]


def clean_email_data(input_path: str = None) -> pd.DataFrame:
    """Loads and standardizes Email dataset."""
    if input_path is None:
        input_path = os.path.join(DATA_RAW_DIR, "email_spam_raw.csv")

    logging.info("Cleaning Email raw data from %s", input_path)
    df = pd.read_csv(input_path)

    # Detect text and label columns
    text_col = None
    label_col = None

    for col in df.columns:
        c_low = col.lower().strip()
        if c_low in ["text", "body", "email", "message"]:
            text_col = col
        elif c_low in ["label", "label_num", "spam", "class", "v1"]:
            label_col = col

    if not text_col:
        # Fallback to column with longest mean string length
        str_cols = [c for c in df.columns if df[c].dtype == object]
        text_col = max(str_cols, key=lambda c: df[c].astype(str).str.len().mean())

    if not label_col:
        for c in df.columns:
            if c != text_col and ("label" in c.lower() or "spam" in c.lower()):
                label_col = c
                break

    initial_count = len(df)
    df = df[[text_col, label_col]].rename(columns={text_col: "text", label_col: "raw_label"})
    df = df.dropna(subset=["raw_label", "text"])

    # Clean text (remove leading "Subject: " standard email token if present)
    def clean_email_body(t):
        t = str(t)
        if t.startswith("Subject:"):
            t = t[8:].strip()
        return standardize_text(t)

    df["text"] = df["text"].apply(clean_email_body)
    df = df[df["text"].str.len() > 0]

    def map_email_label(val):
        s = str(val).lower().strip()
        if s in ["spam", "1", "1.0"]:
            return "Spam", 1
        return "Legitimate", 0

    labels_mapped = df["raw_label"].apply(map_email_label)
    df["label"] = [item[0] for item in labels_mapped]
    df["label_num"] = [item[1] for item in labels_mapped]
    df["message_type"] = "Email"

    duplicates_count = df.duplicated(subset=["text"]).sum()
    df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)

    logging.info("Email Cleaning: %d raw -> %d duplicates removed -> %d clean rows",
                 initial_count, duplicates_count, len(df))
    return df[["text", "label", "label_num", "message_type"]]


def add_text_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Engineers length metrics: char_count, word_count, sentence_count."""
    df["char_count"] = df["text"].apply(len)
    df["word_count"] = df["text"].apply(lambda t: len(t.split()))
    # Simple sentence count estimation
    df["sentence_count"] = df["text"].apply(lambda t: len(re.split(r"[.!?]+", t.strip())) if t.strip() else 0)
    return df


def clean_and_combine_all() -> pd.DataFrame:
    """Executes full cleaning pipeline for SMS & Email, combines them, avoids data leakage/overlap."""
    os.makedirs(DATA_PROC_DIR, exist_ok=True)

    sms_df = clean_sms_data()
    email_df = clean_email_data()

    # Save individual clean files
    sms_clean_path = os.path.join(DATA_PROC_DIR, "sms_cleaned.csv")
    email_clean_path = os.path.join(DATA_PROC_DIR, "email_cleaned.csv")
    sms_df.to_csv(sms_clean_path, index=False)
    email_df.to_csv(email_clean_path, index=False)

    # Combine datasets
    combined = pd.concat([sms_df, email_df], ignore_index=True)

    # Check for cross-dataset duplicates
    cross_dups = combined.duplicated(subset=["text"]).sum()
    if cross_dups > 0:
        logging.info("Found %d cross-source duplicates. Removing...", cross_dups)
        combined = combined.drop_duplicates(subset=["text"]).reset_index(drop=True)

    # Add text length metrics
    combined = add_text_metrics(combined)

    # Assign persistent message_id
    combined["message_id"] = ["MSG_{:06d}".format(i + 1) for i in range(len(combined))]

    # Reorder columns
    cols = ["message_id", "message_type", "label", "label_num", "char_count", "word_count", "sentence_count", "text"]
    combined = combined[cols]

    combined_path = os.path.join(DATA_PROC_DIR, "cleaned_spam_dataset.csv")
    combined.to_csv(combined_path, index=False)
    logging.info("Saved consolidated clean dataset to %s (%d rows)", combined_path, len(combined))

    # Summary metrics
    summary = {
        "total_records": len(combined),
        "sms_count": int((combined["message_type"] == "SMS").sum()),
        "email_count": int((combined["message_type"] == "Email").sum()),
        "total_spam": int((combined["label_num"] == 1).sum()),
        "total_legitimate": int((combined["label_num"] == 0).sum()),
        "spam_percentage": round(float((combined["label_num"] == 1).mean() * 100), 2),
        "sms_spam_pct": round(float((combined[combined['message_type'] == 'SMS']['label_num'] == 1).mean() * 100), 2),
        "email_spam_pct": round(float((combined[combined['message_type'] == 'Email']['label_num'] == 1).mean() * 100), 2),
        "avg_char_length": round(float(combined["char_count"].mean()), 2),
        "avg_word_count": round(float(combined["word_count"].mean()), 2),
    }

    summary_path = os.path.join(DATA_PROC_DIR, "cleaning_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4)

    logging.info("Cleaning complete. Summary: %s", summary)
    return combined


if __name__ == "__main__":
    clean_and_combine_all()
