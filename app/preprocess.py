"""
preprocess.py - Text Preprocessing Module
==========================================
Author: Aditya Raj
Project: Spam Email Classifier
Description: Reusable text preprocessing functions for NLP pipeline.
             Handles: lowercasing, URL removal, HTML stripping,
             punctuation removal, tokenization, stopword removal, stemming.
"""

import re
import string
from typing import List

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize

# ---------------------------------------------------------------------------
# Ensure required NLTK data is available
# ---------------------------------------------------------------------------
def _ensure_nltk_data() -> None:
    """Download NLTK resources if not already present."""
    resources = [
        ("tokenizers/punkt", "punkt"),
        ("tokenizers/punkt_tab", "punkt_tab"),
        ("corpora/stopwords", "stopwords"),
    ]
    for path, pkg in resources:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(pkg, quiet=True)

_ensure_nltk_data()

# ---------------------------------------------------------------------------
# Module-level singletons (expensive to recreate)
# ---------------------------------------------------------------------------
_stemmer: PorterStemmer = PorterStemmer()
_stop_words: set = set(stopwords.words("english"))


# ---------------------------------------------------------------------------
# Individual cleaning helpers
# ---------------------------------------------------------------------------

def to_lowercase(text: str) -> str:
    """Convert all characters to lowercase for uniform comparison."""
    return text.lower()


def remove_html_tags(text: str) -> str:
    """Strip HTML tags like <b>, <br/>, <a href=...>, etc."""
    pattern = re.compile(r"<[^>]+>")
    return pattern.sub(" ", text)


def remove_urls(text: str) -> str:
    """Remove http/https URLs and www links from text."""
    pattern = re.compile(
        r"(https?://\S+|www\.\S+)", flags=re.IGNORECASE
    )
    return pattern.sub(" ", text)


def remove_email_addresses(text: str) -> str:
    """Remove email addresses like user@domain.com."""
    pattern = re.compile(r"\S+@\S+\.\S+")
    return pattern.sub(" ", text)


def remove_numbers(text: str) -> str:
    """Remove standalone numbers and digit sequences."""
    return re.sub(r"\b\d+\b", " ", text)


def remove_punctuation(text: str) -> str:
    """Remove all punctuation characters from text."""
    translator = str.maketrans("", "", string.punctuation)
    return text.translate(translator)


def remove_extra_spaces(text: str) -> str:
    """Collapse multiple whitespace chars into a single space and strip."""
    return re.sub(r"\s+", " ", text).strip()


def tokenize(text: str) -> List[str]:
    """Split text into individual word tokens using NLTK word_tokenize."""
    return word_tokenize(text)


def remove_stopwords(tokens: List[str]) -> List[str]:
    """
    Remove common English stopwords (the, is, at, …).
    Stopwords carry little semantic weight for spam detection.
    """
    return [word for word in tokens if word not in _stop_words]


def apply_stemming(tokens: List[str]) -> List[str]:
    """
    Apply Porter Stemming to reduce words to their root form.
    E.g.  'winning' → 'win',  'claimed' → 'claim'
    """
    return [_stemmer.stem(word) for word in tokens]


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------

def preprocess_text(text: str) -> str:
    """
    Run the complete NLP preprocessing pipeline on a single text string.

    Pipeline:
        1. Lowercase conversion
        2. Remove HTML tags
        3. Remove URLs
        4. Remove email addresses
        5. Remove numbers
        6. Remove punctuation
        7. Remove extra whitespace
        8. Tokenization
        9. Stopword removal
        10. Porter Stemming
        11. Re-join tokens into a single string

    Args:
        text (str): Raw input text (email body or SMS).

    Returns:
        str: Cleaned, stemmed, space-separated token string.
    """
    if not isinstance(text, str) or not text.strip():
        return ""

    # Step 1 – Lowercase
    text = to_lowercase(text)

    # Step 2 – Strip HTML
    text = remove_html_tags(text)

    # Step 3 – Remove URLs
    text = remove_urls(text)

    # Step 4 – Remove email addresses
    text = remove_email_addresses(text)

    # Step 5 – Remove numbers
    text = remove_numbers(text)

    # Step 6 – Remove punctuation
    text = remove_punctuation(text)

    # Step 7 – Normalise whitespace
    text = remove_extra_spaces(text)

    # Step 8 – Tokenise
    tokens = tokenize(text)

    # Step 9 – Remove stopwords
    tokens = remove_stopwords(tokens)

    # Step 10 – Stem
    tokens = apply_stemming(tokens)

    # Step 11 – Rejoin into a single clean string
    return " ".join(tokens)


def preprocess_batch(texts: List[str]) -> List[str]:
    """
    Apply preprocess_text to a list of texts.

    Args:
        texts (List[str]): List of raw text strings.

    Returns:
        List[str]: List of preprocessed text strings.
    """
    return [preprocess_text(t) for t in texts]
