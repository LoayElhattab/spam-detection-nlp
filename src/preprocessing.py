"""
preprocessing.py
----------------
Full NLP preprocessing pipeline split into discrete, reusable steps.

Two parallel pipelines are produced from the same cleaned base:
  - Pipeline A: tokenized tokens → Stemming  (PorterStemmer)
  - Pipeline B: tokenized tokens → POS Tagging → Lemmatization (WordNetLemmatizer)
"""

import string
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords, wordnet
from nltk.stem.porter import PorterStemmer
from nltk.stem import WordNetLemmatizer
from nltk import pos_tag
import pandas as pd


# ---------------------------------------------------------------------------
# NLTK resource bootstrap (idempotent — safe to call multiple times)
# ---------------------------------------------------------------------------

def download_nltk_resources() -> None:
    """Download required NLTK corpora if not already present."""
    resources = [
        ("tokenizers/punkt_tab",        "punkt_tab"),
        ("corpora/stopwords",            "stopwords"),
        ("taggers/averaged_perceptron_tagger_eng", "averaged_perceptron_tagger_eng"),
        ("taggers/averaged_perceptron_tagger",     "averaged_perceptron_tagger"),
        ("corpora/wordnet",              "wordnet"),
    ]
    for path, name in resources:
        nltk.download(name, quiet=True)


# ---------------------------------------------------------------------------
# Step-by-step preprocessing functions
# ---------------------------------------------------------------------------

def lowercase(df: pd.DataFrame) -> pd.DataFrame:
    """Convert all text in 'v2' to lowercase."""
    df = df.copy()
    df["v2"] = df["v2"].str.lower()
    return df


def remove_punctuation(df: pd.DataFrame) -> pd.DataFrame:
    """Strip punctuation characters from the 'v2' column."""
    df = df.copy()
    table = str.maketrans("", "", string.punctuation)
    df["v2"] = df["v2"].apply(lambda x: x.translate(table))
    return df


def tokenize(df: pd.DataFrame) -> pd.DataFrame:
    """
    Tokenize 'v2' text into a list of word tokens using NLTK's
    word_tokenize (punkt tokenizer).
    """
    df = df.copy()
    df["v2"] = df["v2"].apply(word_tokenize)
    return df


def remove_stopwords(df: pd.DataFrame) -> pd.DataFrame:
    """
    Filter out English stop words from the token lists in 'v2'.
    """
    df = df.copy()
    stop_words = set(stopwords.words("english"))
    df["v2"] = df["v2"].apply(
        lambda tokens: [w for w in tokens if w not in stop_words]
    )
    return df


# ---------------------------------------------------------------------------
# Pipeline A — Stemming
# ---------------------------------------------------------------------------

def apply_stemming(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply Porter Stemming to the token lists in 'v2'.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with tokenized, stop-word-free 'v2' column.

    Returns
    -------
    pd.DataFrame
        Copy of df with an additional 'stemmed' column containing
        stemmed token lists.
    """
    stemmer = PorterStemmer()
    df_out = df.copy()
    df_out["stemmed"] = df["v2"].apply(
        lambda tokens: [stemmer.stem(w) for w in tokens]
    )
    print("[preprocessing] Pipeline A — Stemming complete.")
    return df_out


# ---------------------------------------------------------------------------
# Pipeline B — POS Tagging + Lemmatization
# ---------------------------------------------------------------------------

def _treebank_to_wordnet(tag: str) -> str:
    """
    Map a Penn Treebank POS tag to the corresponding WordNet POS constant.

    Parameters
    ----------
    tag : str
        Penn Treebank tag string (e.g. 'NN', 'VBZ', 'JJ', 'RB').

    Returns
    -------
    str
        One of wordnet.NOUN, wordnet.VERB, wordnet.ADJ, wordnet.ADV.
    """
    if tag.startswith("J"):
        return wordnet.ADJ
    elif tag.startswith("V"):
        return wordnet.VERB
    elif tag.startswith("N"):
        return wordnet.NOUN
    elif tag.startswith("R"):
        return wordnet.ADV
    else:
        return wordnet.NOUN  # default fallback


def apply_lemmatization(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply POS-guided WordNet Lemmatization to the token lists in 'v2'.

    Steps:
      1. POS-tag each token list with NLTK's averaged_perceptron_tagger.
      2. Map Penn Treebank tags to WordNet POS categories.
      3. Lemmatize each token with its corresponding POS.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with tokenized, stop-word-free 'v2' column.

    Returns
    -------
    pd.DataFrame
        Copy of df with an additional 'lemmatized' column containing
        lemmatized token lists.
    """
    lemmatizer = WordNetLemmatizer()

    def _lemmatize_tokens(tokens):
        tagged = pos_tag(tokens)
        return [
            lemmatizer.lemmatize(word, pos=_treebank_to_wordnet(tag))
            for word, tag in tagged
        ]

    df_out = df.copy()
    df_out["lemmatized"] = df["v2"].apply(_lemmatize_tokens)
    print("[preprocessing] Pipeline B — POS tagging + Lemmatization complete.")
    return df_out


# ---------------------------------------------------------------------------
# Combined convenience function
# ---------------------------------------------------------------------------

def run_full_pipeline(df: pd.DataFrame):
    """
    Execute the shared preprocessing steps and branch into both pipelines.

    Parameters
    ----------
    df : pd.DataFrame
        Raw DataFrame from data_loader (columns: v1, v2).

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        (df_stemmed, df_lemmatized)
          - df_stemmed    : base df + 'stemmed' column
          - df_lemmatized : base df + 'lemmatized' column, v1 encoded as int
    """
    download_nltk_resources()

    # Shared steps
    df = lowercase(df)
    df = remove_punctuation(df)
    df = tokenize(df)
    df = remove_stopwords(df)
    print("[preprocessing] Shared steps complete (lowercase → punct → tokenize → stopwords).")

    # Diverge into two pipelines
    df_stemmed    = apply_stemming(df)
    df_lemmatized = apply_lemmatization(df)

    # Encode labels to int for the lemmatized branch (used in feature extraction)
    df_lemmatized["v1"] = df_lemmatized["v1"].replace({"spam": 1, "ham": 0})

    return df_stemmed, df_lemmatized
