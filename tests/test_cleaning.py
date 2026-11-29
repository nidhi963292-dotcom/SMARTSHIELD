"""
Tests for Data Cleaning, Standardization and Pre-check Pipeline
"""

import os
import pytest
import pandas as pd
from src.data_cleaning import standardize_text, add_text_metrics, clean_sms_data, clean_email_data

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PROC_DIR = os.path.join(BASE_DIR, "data", "processed")


def test_standardize_text():
    raw_sample = "Hello \r\n World!   This is a   test.\n"
    res = standardize_text(raw_sample)
    assert res == "Hello World! This is a test."
    assert standardize_text(None) == ""
    assert standardize_text(12345) == ""


def test_add_text_metrics():
    df = pd.DataFrame({
        "text": ["Hello world! How are you?", "Congratulations you won prize."]
    })
    result = add_text_metrics(df)
    assert "char_count" in result.columns
    assert "word_count" in result.columns
    assert "sentence_count" in result.columns
    assert result.loc[0, "word_count"] == 5
    assert result.loc[1, "word_count"] == 4


def test_cleaned_dataset_integrity():
    clean_file = os.path.join(DATA_PROC_DIR, "cleaned_spam_dataset.csv")
    assert os.path.exists(clean_file), "Processed clean dataset file must exist"

    df = pd.read_csv(clean_file)
    expected_cols = ["message_id", "message_type", "label", "label_num", "char_count", "word_count", "sentence_count", "text"]
    for col in expected_cols:
        assert col in df.columns, f"Missing expected column: {col}"

    # Check missing values
    assert df["text"].isnull().sum() == 0, "No null texts allowed in clean dataset"
    assert df["label_num"].isnull().sum() == 0, "No null labels allowed"

    # Check label mappings
    assert set(df["label_num"].unique()) == {0, 1}, "Labels must be binary 0 or 1"
    assert set(df["label"].unique()) == {"Legitimate", "Spam"}

    # Check message types
    assert set(df["message_type"].unique()) == {"SMS", "Email"}

    # Check no duplicate text records
    assert df["text"].duplicated().sum() == 0, "No duplicates allowed in clean dataset"

    # Check length greater than 0
    assert (df["char_count"] > 0).all()
    assert (df["word_count"] > 0).all()
