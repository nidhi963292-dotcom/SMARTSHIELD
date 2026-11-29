"""
Tests for Machine Learning Models and Prediction Engine
"""

import os
import pytest
from src.prediction import SpamDetector, get_detector

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")


def test_model_files_exist():
    assert os.path.exists(os.path.join(MODELS_DIR, "voting_classifier.pkl")), "voting_classifier.pkl missing"
    assert os.path.exists(os.path.join(MODELS_DIR, "extra_trees.pkl")), "extra_trees.pkl missing"
    assert os.path.exists(os.path.join(MODELS_DIR, "tfidf_vectorizer.pkl")), "tfidf_vectorizer.pkl missing"


def test_predict_spam_message():
    detector = get_detector()
    spam_sample = "URGENT! You have won a guaranteed 1000 cash prize or holiday voucher. Call 09061701461 to claim your reward immediately!"
    
    # Test with Voting Classifier
    res_voting = detector.predict(spam_sample, model_choice="voting_classifier")
    assert res_voting["predicted_label"] == "Spam"
    assert res_voting["label_num"] == 1
    assert 0.0 <= res_voting["confidence_score"] <= 1.0
    assert res_voting["spam_probability"] > 0.5

    # Test with Extra Trees
    res_extra = detector.predict(spam_sample, model_choice="extra_trees")
    assert res_extra["predicted_label"] == "Spam"
    assert res_extra["label_num"] == 1
    assert res_extra["confidence_score"] > 0.5


def test_predict_legitimate_message():
    detector = get_detector()
    legit_sample = "Hi Sarah, can you please email me the project meeting minutes and financial summary before 4 PM?"
    
    # Test with Voting Classifier
    res_voting = detector.predict(legit_sample, model_choice="voting_classifier")
    assert res_voting["predicted_label"] == "Legitimate"
    assert res_voting["label_num"] == 0
    assert res_voting["legitimate_probability"] > 0.5

    # Test with Extra Trees
    res_extra = detector.predict(legit_sample, model_choice="extra_trees")
    assert res_extra["predicted_label"] == "Legitimate"
    assert res_extra["label_num"] == 0
    assert res_extra["legitimate_probability"] > 0.5


def test_predict_empty_and_bulk():
    detector = get_detector()
    res_empty = detector.predict("")
    assert res_empty["predicted_label"] == "Legitimate"
    assert res_empty["confidence_score"] == 1.0

    batch = [
        "Congratulations you won a lottery prize",
        "Let us catch up for coffee tomorrow afternoon"
    ]
    results = detector.predict_bulk(batch)
    assert len(results) == 2
    assert results[0]["predicted_label"] == "Spam"
    assert results[1]["predicted_label"] == "Legitimate"
