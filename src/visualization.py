"""
visualization.py
----------------
All plotting and visualisation functions for the BITask pipeline.

Includes:
  - Class distribution pie chart
  - Word-count histogram
  - Word cloud grid (stemmed vs. lemmatized, spam vs. ham)
  - Precision-Recall curves
  - ROC curves
"""

from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import auc, precision_recall_curve, roc_curve
from sklearn.pipeline import Pipeline
from wordcloud import WordCloud

sns.set(style="whitegrid")


# ---------------------------------------------------------------------------
# 1. Class Distribution
# ---------------------------------------------------------------------------

def plot_class_distribution(df: pd.DataFrame) -> None:
    """
    Pie chart showing the proportion of spam vs. ham messages.

    Parameters
    ----------
    df : pd.DataFrame
        Raw or cleaned DataFrame with a 'v1' column ('spam' / 'ham').
    """
    plt.figure(figsize=(6, 6))
    df["v1"].value_counts().plot.pie(
        labels=["Ham", "Spam"],
        autopct="%0.2f%%",
        colors=["#66b3ff", "#ff9999"],
        startangle=90,
    )
    plt.title("Spam vs. Ham Distribution", fontsize=14, fontweight="bold")
    plt.ylabel("")
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------------------
# 2. Word-Count Histogram
# ---------------------------------------------------------------------------

def plot_word_count_distribution(df: pd.DataFrame) -> None:
    """
    Stacked histogram of message word counts, separated by class.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with 'v2' containing token lists and 'v1' for the label.
    """
    df = df.copy()
    df["word_count"] = df["v2"].apply(len)

    plt.figure(figsize=(8, 5))
    sns.histplot(
        data=df,
        x="word_count",
        hue="v1",
        bins=50,
        palette="Set2",
        multiple="stack",
    )
    plt.title("Email Word-Count Distribution", fontsize=14, fontweight="bold")
    plt.xlabel("Number of Words After Preprocessing")
    plt.ylabel("Number of Messages")
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------------------
# 3. Word Clouds
# ---------------------------------------------------------------------------

def _generate_word_cloud(
    df: pd.DataFrame,
    text_col: str,
    label_col: str,
    label,
    title: str,
    ax: plt.Axes | None = None,
) -> None:
    """
    Generate and display a word cloud for a specific class subset.

    Parameters
    ----------
    df : pd.DataFrame
    text_col : str
        Column containing token lists.
    label_col : str
        Column containing class labels.
    label : str or int
        Class value to filter on.
    title : str
        Plot title.
    ax : matplotlib Axes, optional
        Axes to draw on; if None, creates a new figure.
    """
    tokens = [
        word
        for token_list in df[df[label_col] == label][text_col]
        for word in token_list
    ]
    word_freq = Counter(tokens)
    wc = WordCloud(
        width=1000,
        height=1000,
        background_color="white",
        max_words=50,
        colormap="Blues",
    ).generate_from_frequencies(word_freq)

    if ax is not None:
        ax.imshow(wc, interpolation="bilinear")
        ax.axis("off")
        ax.set_title(title, fontsize=12, fontweight="bold")
    else:
        plt.figure(figsize=(10, 5))
        plt.imshow(wc, interpolation="bilinear")
        plt.axis("off")
        plt.title(title, fontsize=14, fontweight="bold")
        plt.tight_layout()
        plt.show()


def plot_word_clouds(
    df_stemmed: pd.DataFrame,
    df_lemmatized: pd.DataFrame,
) -> None:
    """
    2×2 grid of word clouds:
      - [0,0] Spam  (Stemmed)
      - [0,1] Ham   (Stemmed)
      - [1,0] Spam  (Lemmatized)
      - [1,1] Ham   (Lemmatized)

    Parameters
    ----------
    df_stemmed : pd.DataFrame
        Pipeline A DataFrame with 'stemmed' column and 'v1' labels ('spam'/'ham').
    df_lemmatized : pd.DataFrame
        Pipeline B DataFrame with 'lemmatized' column and 'v1' labels (1/0).
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 12))
    fig.suptitle("Most Frequent Words — Stemmed vs. Lemmatized", fontsize=16, fontweight="bold", y=1.01)

    _generate_word_cloud(df_stemmed,    "stemmed",    "v1", "spam", "Spam (Stemmed)",    ax=axes[0, 0])
    _generate_word_cloud(df_stemmed,    "stemmed",    "v1", "ham",  "Ham (Stemmed)",     ax=axes[0, 1])
    _generate_word_cloud(df_lemmatized, "lemmatized", "v1", 1,      "Spam (Lemmatized)", ax=axes[1, 0])
    _generate_word_cloud(df_lemmatized, "lemmatized", "v1", 0,      "Ham (Lemmatized)",  ax=axes[1, 1])

    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------------------
# 4. Precision-Recall Curves
# ---------------------------------------------------------------------------

def plot_precision_recall(
    test_dfA: pd.DataFrame,
    test_dfB: pd.DataFrame,
    modelA: Pipeline,
    modelB: Pipeline,
) -> None:
    """
    Overlay Precision-Recall curves for both models on a single plot.

    Parameters
    ----------
    test_dfA, test_dfB : pd.DataFrame
        Test DataFrames for pipelines A and B (must have 'text' and 'label' columns).
    modelA, modelB : Pipeline
        Fitted sklearn Pipelines for pipelines A and B.
    """
    y_probaA = modelA.predict_proba(test_dfA["text"])[:, 1]
    y_probaB = modelB.predict_proba(test_dfB["text"])[:, 1]

    plt.figure(figsize=(8, 5))
    for y_true, y_proba, label in [
        (test_dfA["label"], y_probaA, "Stemmed Model"),
        (test_dfB["label"], y_probaB, "Lemmatized Model"),
    ]:
        precision, recall, _ = precision_recall_curve(y_true, y_proba)
        area = auc(recall, precision)
        plt.plot(recall, precision, label=f"{label} (AUC = {area:.3f})")

    plt.title("Precision-Recall Curves", fontsize=14, fontweight="bold")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.legend()
    plt.tight_layout()
    plt.show()

    return y_probaA, y_probaB


# ---------------------------------------------------------------------------
# 5. ROC Curves
# ---------------------------------------------------------------------------

def plot_roc_curves(
    test_dfA: pd.DataFrame,
    test_dfB: pd.DataFrame,
    y_probaA: np.ndarray,
    y_probaB: np.ndarray,
) -> None:
    """
    Overlay ROC curves for both models with a random-chance baseline.

    Parameters
    ----------
    test_dfA, test_dfB : pd.DataFrame
        Test DataFrames for pipelines A and B.
    y_probaA, y_probaB : np.ndarray
        Probability scores for the spam class (from predict_proba).
    """
    plt.figure(figsize=(8, 5))
    for y_true, y_proba, label in [
        (test_dfA["label"], y_probaA, "Stemmed Model"),
        (test_dfB["label"], y_probaB, "Lemmatized Model"),
    ]:
        fpr, tpr, _ = roc_curve(y_true, y_proba)
        area = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f"{label} (AUC = {area:.3f})")

    plt.plot([0, 1], [0, 1], "k--", label="Random Chance")
    plt.title("ROC Curves", fontsize=14, fontweight="bold")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend()
    plt.tight_layout()
    plt.show()
