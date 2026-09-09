"""Text preprocessing utilities for sentiment analysis."""

import re
import string

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


def clean_text(text: str) -> str:
    """Normalize and clean review text."""
    if not isinstance(text, str):
        return ""

    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def remove_stopwords(text: str) -> str:
    """Remove common English stopwords from text."""
    tokens = text.split()
    filtered = [
        token
        for token in tokens
        if token not in ENGLISH_STOP_WORDS and token not in string.punctuation
    ]
    return " ".join(filtered)


def preprocess_review(text: str) -> str:
    """Full preprocessing pipeline for a single review."""
    cleaned = clean_text(text)
    return remove_stopwords(cleaned)
