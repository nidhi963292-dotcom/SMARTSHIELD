"""
SmartShield - Prediction & Inference Engine
Loads trained models (Voting Classifier, Extra Trees) and TF-IDF Vectorizer
to provide fast, explainable inference for single and bulk messages.
"""

import os
import sys
import logging
from typing import Dict, Any, List, Optional
import joblib
import pandas as pd
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.preprocessing import preprocess_text

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

MODELS_DIR = os.path.join(BASE_DIR, "models")


class SpamDetector:
    _instance = None
    _models: Dict[str, Any] = {}
    _vectorizer = None

    def __init__(self):
        self._load_artifacts()

    @classmethod
    def get_instance(cls):
        if cls._instance is None:
            cls._instance = SpamDetector()
        return cls._instance

    def _load_artifacts(self):
        vec_path = os.path.join(MODELS_DIR, "tfidf_vectorizer.pkl")
        voting_path = os.path.join(MODELS_DIR, "voting_classifier.pkl")
        extra_path = os.path.join(MODELS_DIR, "extra_trees.pkl")

        if os.path.exists(vec_path):
            self._vectorizer = joblib.load(vec_path)
            logging.info("Loaded TF-IDF Vectorizer.")
        else:
            logging.warning("TF-IDF Vectorizer not found at %s", vec_path)

        if os.path.exists(voting_path):
            self._models["voting_classifier"] = joblib.load(voting_path)
            logging.info("Loaded Voting Classifier.")

        if os.path.exists(extra_path):
            self._models["extra_trees"] = joblib.load(extra_path)
            logging.info("Loaded Extra Trees Classifier.")

    def predict(self, text: str, model_choice: str = "voting_classifier") -> Dict[str, Any]:
        """
        Predicts whether a single message is Spam or Legitimate.
        Returns:
            - predicted_label: "Spam" or "Legitimate"
            - label_num: 1 or 0
            - confidence_score: float (0.0 to 1.0)
            - spam_probability: float
            - legitimate_probability: float
            - model_used: name of the model
            - detected_keywords: list of informative tokens matched
            - text_metrics: char_count, word_count
        """
        if not text or not str(text).strip():
            return {
                "predicted_label": "Legitimate",
                "label_num": 0,
                "confidence_score": 1.0,
                "spam_probability": 0.0,
                "legitimate_probability": 1.0,
                "model_used": model_choice,
                "detected_keywords": [],
                "text_metrics": {"char_count": 0, "word_count": 0}
            }

        # Select model
        key = "extra_trees" if "extra" in model_choice.lower() else "voting_classifier"
        model = self._models.get(key)
        if model is None or self._vectorizer is None:
            # Attempt reload if artifacts were just trained
            self._load_artifacts()
            model = self._models.get(key)
            if model is None or self._vectorizer is None:
                raise RuntimeError("Models or vectorizer not yet trained or loaded.")

        processed = preprocess_text(text)
        vec = self._vectorizer.transform([processed])

        # Prediction and probabilities
        pred = model.predict(vec)[0]
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(vec)[0]
            legit_prob = round(float(probs[0]), 4)
            spam_prob = round(float(probs[1]), 4)
            confidence = spam_prob if pred == 1 else legit_prob
        else:
            confidence = 1.0
            spam_prob = 1.0 if pred == 1 else 0.0
            legit_prob = 1.0 - spam_prob

        # Explainability: Extract salient tokens present in input
        feature_names = self._vectorizer.get_feature_names_out()
        non_zero_indices = vec.nonzero()[1]
        detected_tokens = [feature_names[i] for i in non_zero_indices]

        # Filter salient spam triggers
        known_spam_triggers = {
            "free", "win", "winner", "prize", "claim", "urgent", "cash", "award",
            "call", "txt", "text", "customer", "offer", "guarante", "congratul",
            "account", "secur", "verif", "click", "link", "bank", "credit", "card"
        }
        highlighted_triggers = [t for t in detected_tokens if any(st in t for st in known_spam_triggers)]

        return {
            "predicted_label": "Spam" if pred == 1 else "Legitimate",
            "label_num": int(pred),
            "confidence_score": round(float(confidence), 4),
            "spam_probability": spam_prob,
            "legitimate_probability": legit_prob,
            "model_used": "Extra Trees Classifier" if key == "extra_trees" else "Voting Classifier",
            "detected_keywords": highlighted_triggers if highlighted_triggers else detected_tokens[:5],
            "text_metrics": {
                "char_count": len(text),
                "word_count": len(text.split()),
                "processed_tokens": len(processed.split())
            }
        }

    def predict_bulk(self, texts: List[str], model_choice: str = "voting_classifier") -> List[Dict[str, Any]]:
        """Batch inference for CSV or bulk lists."""
        return [self.predict(t, model_choice=model_choice) for t in texts]


def get_detector() -> SpamDetector:
    return SpamDetector.get_instance()
