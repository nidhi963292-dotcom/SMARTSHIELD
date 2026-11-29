"""
Tests for NLTK Preprocessing Pipeline
"""

import pytest
from src.preprocessing import preprocess_text, build_tfidf_vectorizer


def test_preprocess_text_lowercase():
    raw = "URGENT WINNER CLAIM NOW"
    res = preprocess_text(raw)
    assert res == res.lower()
    assert "urgent" in res or "winner" in res or "claim" in res


def test_preprocess_text_punctuation_removal():
    raw = "Hello, world!!! How are you doing??? #winner $100"
    res = preprocess_text(raw)
    for p in [",", "!", "?", "#", "$"]:
        assert p not in res


def test_preprocess_text_stopword_removal():
    raw = "this is a message for you and your friends"
    res = preprocess_text(raw)
    # Stop words like 'this', 'is', 'a', 'for', 'you', 'and' should be removed
    tokens = res.split()
    assert "messag" in tokens or "friend" in tokens
    assert "this" not in tokens
    assert "is" not in tokens


def test_preprocess_text_stemming():
    raw = "connecting connection connected connects"
    res = preprocess_text(raw)
    # All variations should stem to 'connect'
    tokens = res.split()
    assert all(t == "connect" for t in tokens)


def test_preprocess_text_empty_and_null():
    assert preprocess_text("") == ""
    assert preprocess_text("   ") == ""
    assert preprocess_text(None) == ""
    assert preprocess_text(12345) == ""


def test_build_tfidf_vectorizer():
    vec = build_tfidf_vectorizer(max_features=1000, ngram_range=(1, 2))
    assert vec.max_features == 1000
    assert vec.ngram_range == (1, 2)
