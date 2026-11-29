"""
SmartShield - Model Training & Evaluation Engine
Trains, validates, evaluates, and serializes:
1. Voting Classifier (Soft Ensemble: MultinomialNB, Sigmoid-SVC, Random Forest)
2. Extra Trees Classifier (Extremely Randomized Trees)
Strict train/test separation and TF-IDF fit-on-train-only to prevent data leakage.
"""

import os
import json
import logging
import time
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import VotingClassifier, ExtraTreesClassifier, RandomForestClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

import os
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import json
import logging
import time
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import VotingClassifier, ExtraTreesClassifier, RandomForestClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from src.preprocessing import preprocess_text, build_tfidf_vectorizer

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
DATA_PATH = os.path.join(BASE_DIR, "data", "processed", "cleaned_spam_dataset.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")


def evaluate_model_performance(model_name: str, model, X_test_vec, y_test) -> dict:
    """Computes comprehensive evaluation metrics including confusion matrix and error rates."""
    y_pred = model.predict(X_test_vec)

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()

    acc = float(accuracy_score(y_test, y_pred))
    prec = float(precision_score(y_test, y_pred, zero_division=0))
    rec = float(recall_score(y_test, y_pred, zero_division=0))
    f1 = float(f1_score(y_test, y_pred, zero_division=0))

    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0

    return {
        "model_name": model_name,
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
        "false_positive_rate": round(fpr, 4),
        "false_negative_rate": round(fnr, 4),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]]
    }


def train_and_evaluate_all():
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)

    logging.info("Loading cleaned dataset from %s", DATA_PATH)
    df = pd.read_csv(DATA_PATH)

    logging.info("Preprocessing %d texts using NLTK pipeline...", len(df))
    t0 = time.time()
    # Cache preprocessed text in dataframe to accelerate
    df["processed_text"] = df["text"].apply(preprocess_text)
    logging.info("Preprocessing complete in %.2f seconds.", time.time() - t0)

    # Split: 80% train, 20% test stratified
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        df["processed_text"],
        df["label_num"],
        test_size=0.20,
        random_state=42,
        stratify=df["label_num"]
    )
    logging.info("Split dataset: Train=%d, Test=%d (Stratified by target)", len(X_train_raw), len(X_test_raw))

    # TF-IDF Vectorizer (Fit strictly on X_train to prevent leakage)
    logging.info("Fitting TF-IDF Vectorizer on training partition...")
    vectorizer = build_tfidf_vectorizer(max_features=5000, ngram_range=(1, 2))
    X_train_vec = vectorizer.fit_transform(X_train_raw)
    X_test_vec = vectorizer.transform(X_test_raw)

    # Base estimators for Voting Classifier
    nb_est = MultinomialNB(alpha=0.2)
    svc_est = SVC(kernel="sigmoid", gamma=1.0, probability=True, random_state=42)
    rf_est = RandomForestClassifier(n_estimators=100, max_depth=30, random_state=42, n_jobs=-1)

    voting_model = VotingClassifier(
        estimators=[
            ("nb", nb_est),
            ("svc", svc_est),
            ("rf", rf_est)
        ],
        voting="soft"
    )

    # Extra Trees Classifier
    extra_trees_model = ExtraTreesClassifier(
        n_estimators=100,
        min_samples_split=2,
        random_state=42,
        n_jobs=-1
    )

    models = {
        "Voting Classifier": voting_model,
        "Extra Trees Classifier": extra_trees_model
    }

    results = []
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for name, model in models.items():
        logging.info("Training %s...", name)
        t_start = time.time()
        model.fit(X_train_vec, y_train)
        train_time = round(time.time() - t_start, 2)

        # 5-fold cross-validation
        logging.info("Performing 5-fold cross validation for %s...", name)
        cv_scores = cross_val_score(model, X_train_vec, y_train, cv=cv, scoring="accuracy")
        cv_mean = round(float(cv_scores.mean()), 4)
        cv_std = round(float(cv_scores.std()), 4)

        # Held-out Test evaluation
        metrics = evaluate_model_performance(name, model, X_test_vec, y_test)
        metrics["cv_accuracy_mean"] = cv_mean
        metrics["cv_accuracy_std"] = cv_std
        metrics["training_time_sec"] = train_time
        results.append(metrics)
        logging.info("Results for %s: Acc=%.4f, Prec=%.4f, Recall=%.4f, F1=%.4f (CV=%.4f ± %.4f)",
                     name, metrics["accuracy"], metrics["precision"], metrics["recall"], metrics["f1_score"],
                     cv_mean, cv_std)

    # Save models & vectorizer
    joblib.dump(voting_model, os.path.join(MODELS_DIR, "voting_classifier.pkl"))
    joblib.dump(extra_trees_model, os.path.join(MODELS_DIR, "extra_trees.pkl"))
    joblib.dump(vectorizer, os.path.join(MODELS_DIR, "tfidf_vectorizer.pkl"))
    logging.info("Serialized models and vectorizer to %s", MODELS_DIR)

    # Save comparison reports
    results_df = pd.DataFrame(results)
    comparison_path = os.path.join(REPORTS_DIR, "model_comparison.csv")
    results_df.to_csv(comparison_path, index=False)

    # Select best model based on F1-score & Precision
    best_model_row = results_df.sort_values(by=["precision", "f1_score", "accuracy"], ascending=False).iloc[0]
    best_model_name = best_model_row["model_name"]

    metadata = {
        "train_samples": len(X_train_raw),
        "test_samples": len(X_test_raw),
        "feature_count": X_train_vec.shape[1],
        "best_model": best_model_name,
        "models": results,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
    }

    summary_path = os.path.join(REPORTS_DIR, "evaluation_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4)

    # Also save evaluation_metrics.csv for Power BI & SQL reporting
    eval_csv_path = os.path.join(REPORTS_DIR, "evaluation_metrics.csv")
    results_df.to_csv(eval_csv_path, index=False)
    logging.info("Evaluation metrics saved to %s and %s", comparison_path, eval_csv_path)

    return metadata


if __name__ == "__main__":
    train_and_evaluate_all()
