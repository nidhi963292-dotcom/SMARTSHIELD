"""
SmartShield - Data Collection Module
Fetches and archives public SMS and Email spam datasets.
- SMS: UCI Machine Learning Repository SMS Spam Collection (5,572 messages)
- Email: Enron Spam/Ham Dataset (5,171 emails)
"""

import os
import io
import json
import logging
import requests
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_RAW_DIR = os.path.join(BASE_DIR, "data", "raw")

SMS_URLS = [
    "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv",
    "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
]

EMAIL_URLS = [
    "https://raw.githubusercontent.com/gc521/DATA-607-Data-Acquisition-Mangement/main/spam_ham_dataset.csv",
    "https://raw.githubusercontent.com/thehananbhat/spam-vs-ham/refs/heads/main/spam_ham_dataset.csv"
]


def download_sms_dataset() -> str:
    """Downloads UCI SMS Spam Collection dataset and saves to data/raw/sms_spam_raw.csv."""
    os.makedirs(DATA_RAW_DIR, exist_ok=True)
    target_path = os.path.join(DATA_RAW_DIR, "sms_spam_raw.csv")

    for url in SMS_URLS:
        try:
            logging.info("Downloading SMS dataset from %s", url)
            resp = requests.get(url, timeout=30)
            if resp.status_code == 200:
                if url.endswith(".zip"):
                    import zipfile
                    with zipfile.ZipFile(io.BytesIO(resp.content)) as z:
                        with z.open("SMSSpamCollection") as f:
                            df = pd.read_csv(f, sep="\t", header=None, names=["label", "text"])
                else:
                    df = pd.read_csv(io.StringIO(resp.text), sep="\t", header=None, names=["label", "text"])

                df.to_csv(target_path, index=False)
                logging.info("Saved raw SMS dataset (%d records) -> %s", len(df), target_path)
                return target_path
        except Exception as exc:
            logging.warning("Error fetching SMS from %s: %s", url, exc)

    raise RuntimeError("Failed to download SMS dataset from all candidate URLs.")


def download_email_dataset() -> str:
    """Downloads Enron Email Spam dataset and saves to data/raw/email_spam_raw.csv."""
    os.makedirs(DATA_RAW_DIR, exist_ok=True)
    target_path = os.path.join(DATA_RAW_DIR, "email_spam_raw.csv")

    for url in EMAIL_URLS:
        try:
            logging.info("Downloading Email dataset from %s", url)
            resp = requests.get(url, timeout=45)
            if resp.status_code == 200:
                df = pd.read_csv(io.StringIO(resp.text))
                # Standardize if contains extra index column
                if "Unnamed: 0" in df.columns:
                    df = df.drop(columns=["Unnamed: 0"])
                df.to_csv(target_path, index=False)
                logging.info("Saved raw Email dataset (%d records) -> %s", len(df), target_path)
                return target_path
        except Exception as exc:
            logging.warning("Error fetching Email from %s: %s", url, exc)

    raise RuntimeError("Failed to download Email dataset from all candidate URLs.")


def generate_dataset_metadata():
    """Generates a dataset documentation JSON file explaining sources and metadata."""
    metadata = {
        "datasets": {
            "sms_spam": {
                "source": "UCI Machine Learning Repository - SMS Spam Collection",
                "original_url": "https://archive.ics.uci.edu/dataset/228/sms+spam+collection",
                "citation": "Almeida, T. A., Hidalgo, J. M. G., & Yamakami, A. (2011). Contributions to the study of SMS spam filtering.",
                "type": "SMS Text Messages",
                "raw_file": "data/raw/sms_spam_raw.csv",
                "description": "5,572 English SMS messages tagged as ham (legitimate) or spam."
            },
            "email_spam": {
                "source": "Enron Spam/Ham Public Corpus",
                "original_url": "http://www.aueb.gr/users/ion/data/enron-spam/",
                "citation": "Metsis, V., Androutsopoulos, I., & Paliouras, G. (2006). Spam filtering with naive Bayes - which naive Bayes?",
                "type": "Email Messages",
                "raw_file": "data/raw/email_spam_raw.csv",
                "description": "5,171 email messages extracted from Enron corpus with subject/body text and ham/spam labels."
            }
        },
        "license": "Public for research and academic benchmarking.",
        "target_labels": {
            "0": "Legitimate",
            "1": "Spam"
        }
    }
    meta_path = os.path.join(DATA_RAW_DIR, "dataset_sources.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4)
    logging.info("Saved dataset metadata to %s", meta_path)
    return meta_path


def run_collection():
    sms_path = download_sms_dataset()
    email_path = download_email_dataset()
    meta_path = generate_dataset_metadata()
    return sms_path, email_path, meta_path


if __name__ == "__main__":
    run_collection()
