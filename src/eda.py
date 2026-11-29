"""
SmartShield - Exploratory Data Analysis (EDA) Module
Computes detailed statistical summaries and generates visualizations:
- Label distribution & class imbalance
- SMS vs Email breakdown
- Message length distributions (characters, words, sentences)
- Word frequency & top spam keywords
- Correlation analysis
"""

import os
import json
import logging
from collections import Counter
import re
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "processed", "cleaned_spam_dataset.csv")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")
PLOTS_DIR = os.path.join(REPORTS_DIR, "eda_plots")


def run_eda(data_path: str = DATA_PATH) -> dict:
    os.makedirs(PLOTS_DIR, exist_ok=True)
    logging.info("Starting EDA on dataset %s", data_path)
    df = pd.read_csv(data_path)

    # 1. Missing Values & Shape Analysis
    missing_stats = df.isnull().sum().to_dict()
    total_records = len(df)

    # 2. Label Distribution & Imbalance
    label_counts = df["label"].value_counts().to_dict()
    label_pcts = (df["label"].value_counts(normalize=True) * 100).round(2).to_dict()

    # 3. Message Type Breakdown
    type_counts = df["message_type"].value_counts().to_dict()
    type_spam_cross = pd.crosstab(df["message_type"], df["label"], normalize="index") * 100
    type_spam_breakdown = type_spam_cross.round(2).to_dict()

    # 4. Length Statistics (Character, Word, Sentence)
    length_summary = df.groupby(["message_type", "label"])[["char_count", "word_count", "sentence_count"]].describe().to_dict()

    # 5. Top Spam vs Ham Keywords (Simple word token frequency)
    stop_words = {
        "the", "to", "and", "a", "in", "is", "it", "you", "that", "he", "was", "for", "on", "are", "with",
        "as", "i", "his", "they", "be", "at", "one", "have", "this", "from", "or", "had", "by", "not",
        "word", "but", "what", "some", "we", "can", "out", "other", "were", "all", "there", "when",
        "up", "use", "your", "how", "said", "an", "each", "she", "which", "do", "their", "time", "if",
        "will", "way", "about", "many", "then", "them", "write", "would", "like", "so", "these", "her",
        "long", "make", "thing", "see", "him", "two", "has", "look", "more", "day", "could", "go",
        "come", "did", "number", "sound", "no", "most", "people", "my", "over", "know", "water",
        "than", "call", "first", "who", "may", "down", "side", "been", "now", "find", "any", "new",
        "me", "just", "get", "u", "ur", "2", "4", "im", "dont", "ok", "gt", "lt"
    }

    def get_top_keywords(subset_df, top_n=25):
        words = []
        for text in subset_df["text"]:
            tokens = re.findall(r"\b[a-zA-Z]{3,15}\b", str(text).lower())
            words.extend([w for w in tokens if w not in stop_words])
        return Counter(words).most_common(top_n)

    spam_keywords = get_top_keywords(df[df["label"] == "Spam"], 25)
    legit_keywords = get_top_keywords(df[df["label"] == "Legitimate"], 25)

    # ==================== VISUALIZATIONS ====================
    sns.set_theme(style="whitegrid", palette="muted")

    # Plot 1: Label Distribution & Imbalance
    plt.figure(figsize=(7, 5))
    ax = sns.countplot(x="label", data=df, hue="label", palette={"Legitimate": "#2ecc71", "Spam": "#e74c3c"}, legend=False)
    plt.title("Distribution of Message Classifications (Class Imbalance)", fontsize=13, fontweight="bold")
    plt.xlabel("Classification", fontsize=11)
    plt.ylabel("Number of Messages", fontsize=11)
    for p in ax.patches:
        height = p.get_height()
        ax.annotate(f"{height:,} ({height/total_records*100:.1f}%)",
                    (p.get_x() + p.get_width() / 2., height / 2),
                    ha="center", va="center", fontsize=11, color="white", fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "label_distribution.png"), dpi=200)
    plt.close()

    # Plot 2: Message Type vs Spam Ratio
    plt.figure(figsize=(8, 5))
    ct = pd.crosstab(df["message_type"], df["label"])
    ct.plot(kind="bar", stacked=True, color=["#2ecc71", "#e74c3c"], figsize=(8, 5))
    plt.title("Message Type Distribution (SMS vs Email with Spam Ratio)", fontsize=13, fontweight="bold")
    plt.xlabel("Message Type", fontsize=11)
    plt.ylabel("Total Messages", fontsize=11)
    plt.xticks(rotation=0)
    plt.legend(title="Label")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "message_type_distribution.png"), dpi=200)
    plt.close()

    # Plot 3: Message Character Length Distribution by Label
    plt.figure(figsize=(10, 5))
    # Filter extreme outliers for clean visual display (99th percentile)
    char_limit = df["char_count"].quantile(0.98)
    sub_df = df[df["char_count"] <= char_limit]
    sns.histplot(data=sub_df, x="char_count", hue="label", kde=True, bins=50,
                 palette={"Legitimate": "#2ecc71", "Spam": "#e74c3c"}, alpha=0.6)
    plt.title(f"Message Character Length Distribution (Capped at 98th Percentile: {int(char_limit)} chars)",
              fontsize=13, fontweight="bold")
    plt.xlabel("Character Count", fontsize=11)
    plt.ylabel("Density / Count", fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "length_distribution.png"), dpi=200)
    plt.close()

    # Plot 4: Word Count Boxplot across Classifications & Types
    plt.figure(figsize=(9, 5))
    word_limit = df["word_count"].quantile(0.98)
    sns.boxplot(data=df[df["word_count"] <= word_limit], x="message_type", y="word_count",
                hue="label", palette={"Legitimate": "#2ecc71", "Spam": "#e74c3c"})
    plt.title("Word Count Spread by Message Type & Classification", fontsize=13, fontweight="bold")
    plt.xlabel("Message Type", fontsize=11)
    plt.ylabel("Word Count", fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "word_count_boxplot.png"), dpi=200)
    plt.close()

    # Plot 5: Top 15 Spam Keywords Frequency
    plt.figure(figsize=(10, 6))
    kw_df = pd.DataFrame(spam_keywords[:15], columns=["keyword", "frequency"])
    sns.barplot(data=kw_df, x="frequency", y="keyword", palette="Reds_r", hue="keyword", legend=False)
    plt.title("Top 15 Most Discriminative Spam Keywords", fontsize=13, fontweight="bold")
    plt.xlabel("Occurrence Frequency in Spam Corpus", fontsize=11)
    plt.ylabel("Keyword", fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "top_spam_keywords.png"), dpi=200)
    plt.close()

    # Plot 6: Feature Correlation Heatmap
    plt.figure(figsize=(6, 5))
    corr = df[["label_num", "char_count", "word_count", "sentence_count"]].corr()
    sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f", vmin=-1, vmax=1)
    plt.title("Feature Correlation Matrix", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "feature_correlation_heatmap.png"), dpi=200)
    plt.close()

    # Save summary report JSON
    eda_summary = {
        "dataset_shape": {
            "rows": total_records,
            "columns": df.shape[1],
            "column_names": list(df.columns)
        },
        "missing_values": missing_stats,
        "label_distribution": {
            "counts": label_counts,
            "percentages": label_pcts
        },
        "message_type_distribution": {
            "counts": type_counts,
            "spam_percentages_within_type": {
                "SMS": float(round((df[df["message_type"] == "SMS"]["label_num"] == 1).mean() * 100, 2)),
                "Email": float(round((df[df["message_type"] == "Email"]["label_num"] == 1).mean() * 100, 2))
            }
        },
        "top_spam_keywords": dict(spam_keywords[:20]),
        "top_legitimate_keywords": dict(legit_keywords[:20])
    }

    summary_file = os.path.join(REPORTS_DIR, "eda_summary.json")
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(eda_summary, f, indent=4)

    logging.info("EDA completed successfully. Visualizations saved to %s", PLOTS_DIR)
    return eda_summary


if __name__ == "__main__":
    run_eda()
