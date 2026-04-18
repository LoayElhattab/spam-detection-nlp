"""
model.py
--------
Model definition, training, and prediction using a TF-IDF + Multinomial
Naive Bayes scikit-learn Pipeline.
"""

import numpy as np
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer


def build_model() -> Pipeline:
    """
    Construct a scikit-learn Pipeline consisting of:
      1. TfidfVectorizer  — converts raw text strings to TF-IDF feature matrix
      2. MultinomialNB    — probabilistic Naive Bayes classifier

    Returns
    -------
    Pipeline
        Untrained sklearn Pipeline object.
    """
    return Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("clf",   MultinomialNB()),
    ])


def train_model(model: Pipeline, X_train: list[str], y_train) -> Pipeline:
    """
    Fit the model on the training data.

    Parameters
    ----------
    model : Pipeline
        An untrained sklearn Pipeline (from build_model).
    X_train : list[str]
        Training text strings.
    y_train : array-like
        Training labels (0 = ham, 1 = spam).

    Returns
    -------
    Pipeline
        The fitted model.
    """
    model.fit(X_train, y_train)
    print(f"[model] Training complete — {len(X_train):,} samples.")
    return model


def predict(model: Pipeline, X: list[str]) -> np.ndarray:
    """
    Generate class predictions for a list of text strings.

    Parameters
    ----------
    model : Pipeline
        Fitted sklearn Pipeline.
    X : list[str]
        Text strings to classify.

    Returns
    -------
    np.ndarray
        Array of integer predictions (0 = ham, 1 = spam).
    """
    return model.predict(X)


def predict_proba(model: Pipeline, X: list[str]) -> np.ndarray:
    """
    Return class probability estimates for the spam label (class 1).

    Parameters
    ----------
    model : Pipeline
        Fitted sklearn Pipeline.
    X : list[str]
        Text strings.

    Returns
    -------
    np.ndarray
        1-D array of probability scores for the spam class.
    """
    return model.predict_proba(X)[:, 1]
