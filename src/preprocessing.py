"""
SmartShield - NLP Preprocessing Module
Recreates the original NLTK-based text processing pipeline:
- Case normalization (lowercasing)
- Tokenization (NLTK word_tokenize)
- Special character / punctuation removal
- English stop-words filtering
- Stemming via PorterStemmer
- TF-IDF Vectorization pipeline

Designed for reusable execution during training, batch processing, and live inference.
"""

import os
import re
import string
import logging
from typing import List, Union
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NLTK_DATA_DIR = os.path.join(BASE_DIR, "nltk_data")
if os.path.exists(NLTK_DATA_DIR) and NLTK_DATA_DIR not in nltk.data.path:
    nltk.data.path.insert(0, NLTK_DATA_DIR)

# Ensure required NLTK data packages are loaded
try:
    STOP_WORDS = set(stopwords.words("english"))
except Exception:
    try:
        nltk.download("stopwords", download_dir=NLTK_DATA_DIR, quiet=True)
        STOP_WORDS = set(stopwords.words("english"))
    except Exception:
        # Fallback standard English stop-words if corpus read blocked
        STOP_WORDS = {
            "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you", "your", "yours",
            "yourself", "yourselves", "he", "him", "his", "himself", "she", "her", "hers",
            "herself", "it", "its", "itself", "they", "them", "their", "theirs", "themselves",
            "what", "which", "who", "whom", "this", "that", "these", "those", "am", "is", "are",
            "was", "were", "be", "been", "being", "have", "has", "had", "having", "do", "does",
            "did", "doing", "a", "an", "the", "and", "but", "if", "or", "because", "as", "until",
            "while", "of", "at", "by", "for", "with", "about", "against", "between", "into",
            "through", "during", "before", "after", "above", "below", "to", "from", "up", "down",
            "in", "out", "on", "off", "over", "under", "again", "further", "then", "once", "here",
            "there", "when", "where", "why", "how", "all", "any", "both", "each", "few", "more",
            "most", "other", "some", "such", "no", "nor", "not", "only", "own", "same", "so",
            "than", "too", "very", "s", "t", "can", "will", "just", "don", "should", "now"
        }

PS = PorterStemmer()


def preprocess_text(text: Union[str, float, None]) -> str:
    """
    Cleans, tokenizes, removes stop-words and punctuations, and stems text.
    
    Pipeline Steps:
    1. Null/Type safety handling
    2. Lowercase conversion
    3. Tokenization
    4. Alphanumeric filtering (strips symbols/punctuation)
    5. Stop-word removal
    6. Porter Stemming
    7. Space-delimited string reconstitution
    """
    if text is None or not isinstance(text, str):
        return ""

    # Step 1: Lowercase conversion
    text = text.lower()

    # Step 2: Strip URLs, HTML tags, and non-printable characters
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"<.*?>", " ", text)

    # Step 3: Tokenization
    try:
        tokens = nltk.word_tokenize(text)
    except Exception:
        tokens = re.findall(r"\b\w+\b", text)

    # Step 4: Alphanumeric filtering
    filtered_tokens = []
    for token in tokens:
        # Keep alphanumeric tokens
        token_clean = re.sub(r"[^a-zA-Z0-9]", "", token)
        if token_clean:
            filtered_tokens.append(token_clean)

    # Step 5 & 6: Stop-word filtering & Porter Stemming
    stemmed_tokens = []
    for token in filtered_tokens:
        if token not in STOP_WORDS and len(token) > 1:
            stemmed_tokens.append(PS.stem(token))

    return " ".join(stemmed_tokens)


def build_tfidf_vectorizer(max_features: int = 5000, ngram_range: tuple = (1, 2)) -> TfidfVectorizer:
    """
    Instantiates TF-IDF Vectorizer with n-gram range and vocabulary bounds.
    IMPORTANT: Must be fitted strictly on X_train.
    """
    return TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        min_df=2,
        sublinear_tf=True
    )
