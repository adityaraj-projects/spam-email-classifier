"""
predict.py - Prediction Module
================================
Author: Aditya Raj
Project: Spam Email Classifier
Description: Loads trained model and vectorizer, exposes a clean
             predict() API that returns label, confidence, and timing.
"""

import time
import os
from typing import Dict, Union

import joblib
import numpy as np

from preprocess import preprocess_text

# ---------------------------------------------------------------------------
# Paths (resolve relative to this file so it works from any cwd)
# ---------------------------------------------------------------------------
_BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_MODEL_PATH = os.path.join(_BASE_DIR, "model", "spam_model.pkl")
_VECTORIZER_PATH = os.path.join(_BASE_DIR, "model", "vectorizer.pkl")


# ---------------------------------------------------------------------------
# Lazy-load model & vectorizer (cached after first call)
# ---------------------------------------------------------------------------
_model = None
_vectorizer = None


def _load_artifacts() -> None:
    """Load model and vectorizer from disk (only once per session)."""
    global _model, _vectorizer
    if _model is None or _vectorizer is None:
        if not os.path.exists(_MODEL_PATH):
            raise FileNotFoundError(
                f"Model not found at {_MODEL_PATH}. "
                "Please run the training notebook first."
            )
        if not os.path.exists(_VECTORIZER_PATH):
            raise FileNotFoundError(
                f"Vectorizer not found at {_VECTORIZER_PATH}. "
                "Please run the training notebook first."
            )
        _model = joblib.load(_MODEL_PATH)
        _vectorizer = joblib.load(_VECTORIZER_PATH)


# ---------------------------------------------------------------------------
# Input validation helpers
# ---------------------------------------------------------------------------

def _validate_input(text: str) -> Union[str, None]:
    """
    Return an error message string if input is invalid, else None.

    Checks:
    - Empty / whitespace-only input
    - Only numbers
    - Only special characters / symbols
    - Extremely short text (< 3 meaningful characters)
    """
    if not text or not text.strip():
        return "Input cannot be empty. Please enter a message."

    stripped = text.strip()

    if len(stripped) < 3:
        return "Message too short. Please enter at least 3 characters."

    # Only digits
    if stripped.replace(" ", "").isdigit():
        return "Input contains only numbers. Please enter a meaningful message."

    # Only punctuation / symbols
    alpha_count = sum(1 for c in stripped if c.isalpha())
    if alpha_count == 0:
        return "Input contains only symbols. Please enter a valid message."

    # Very short meaningful text
    words = stripped.split()
    if len(words) < 1:
        return "Please enter at least one word."

    return None  # valid


# ---------------------------------------------------------------------------
# Public predict API
# ---------------------------------------------------------------------------

def predict(text: str) -> Dict:
    """
    Classify a single text message as Spam or Ham.

    Args:
        text (str): Raw input text from user.

    Returns:
        dict with keys:
            success       (bool)   – True if prediction succeeded
            label         (str)    – "Spam" or "Ham"
            is_spam       (bool)   – True if spam
            confidence    (float)  – probability of predicted class (0-1)
            spam_prob     (float)  – P(spam)
            ham_prob      (float)  – P(ham)
            prediction_ms (float)  – inference time in milliseconds
            error         (str)    – error message if success=False
    """
    # Validate input
    error = _validate_input(text)
    if error:
        return {
            "success": False,
            "label": None,
            "is_spam": None,
            "confidence": None,
            "spam_prob": None,
            "ham_prob": None,
            "prediction_ms": 0.0,
            "error": error,
        }

    try:
        _load_artifacts()
    except FileNotFoundError as exc:
        return {
            "success": False,
            "label": None,
            "is_spam": None,
            "confidence": None,
            "spam_prob": None,
            "ham_prob": None,
            "prediction_ms": 0.0,
            "error": str(exc),
        }

    # Preprocess
    start_time = time.perf_counter()
    cleaned = preprocess_text(text)

    # Vectorise
    features = _vectorizer.transform([cleaned])

    # Predict
    label_encoded = _model.predict(features)[0]          # 'spam' or 'ham'
    probabilities = _model.predict_proba(features)[0]    # [P(ham), P(spam)]

    end_time = time.perf_counter()
    prediction_ms = (end_time - start_time) * 1000

    # Map class indices to probabilities
    classes = list(_model.classes_)                       # e.g. ['ham', 'spam']
    spam_idx = classes.index("spam") if "spam" in classes else 1
    ham_idx = classes.index("ham") if "ham" in classes else 0

    spam_prob = float(probabilities[spam_idx])
    ham_prob = float(probabilities[ham_idx])
    is_spam = (label_encoded == "spam")
    confidence = spam_prob if is_spam else ham_prob
    label = "Spam" if is_spam else "Ham"

    return {
        "success": True,
        "label": label,
        "is_spam": is_spam,
        "confidence": confidence,
        "spam_prob": spam_prob,
        "ham_prob": ham_prob,
        "prediction_ms": round(prediction_ms, 2),
        "error": None,
    }


# ---------------------------------------------------------------------------
# Quick smoke-test (run this file directly)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    test_cases = [
        "WINNER!! You have been selected to receive a £900 prize! Call 09061701461 now!",
        "Hey, are you coming for the cricket match on Sunday?",
        "Congratulations! FREE entry to win £10,000. Text WIN to 87121",
        "Can we meet at Starbucks at 3pm for project discussion?",
        "",
        "12345",
        "!@#$%",
    ]
    for msg in test_cases:
        result = predict(msg)
        print(f"\nInput   : {msg[:60]!r}")
        if result["success"]:
            print(f"Label   : {result['label']}  (confidence: {result['confidence']:.1%})")
            print(f"SpamP   : {result['spam_prob']:.3f} | HamP: {result['ham_prob']:.3f}")
            print(f"Time    : {result['prediction_ms']} ms")
        else:
            print(f"Error   : {result['error']}")
