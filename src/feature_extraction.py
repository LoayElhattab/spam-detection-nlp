"""
feature_extraction.py
---------------------
Converts processed token lists into string form and performs
a stratified 80/20 train-test split for each pipeline.
"""

import pandas as pd
from sklearn.model_selection import train_test_split

TEST_SIZE    = 0.2
RANDOM_STATE = 42


def _tokens_to_strings(token_series: pd.Series) -> list[str]:
    """Join a Series of token lists back into space-separated strings."""
    return [" ".join(tokens) for tokens in token_series]


def prepare_splits(
    df: pd.DataFrame,
    text_col: str,
    label_col: str = "v1",
) -> tuple[list, list, pd.Series, pd.Series, pd.DataFrame, pd.DataFrame]:
    """
    Convert token lists to strings, encode labels, and perform a stratified
    80/20 train-test split.

    Parameters
    ----------
    df : pd.DataFrame
        Preprocessed DataFrame containing `text_col` (token lists) and
        `label_col` (int labels: 1=spam, 0=ham).
    text_col : str
        Column name holding the token lists ('stemmed' or 'lemmatized').
    label_col : str
        Column name for the target label (default: 'v1').

    Returns
    -------
    tuple
        (X_train, X_test, y_train, y_test, train_df, test_df)
          X_train / X_test : list[str] — text strings for the model pipeline
          y_train / y_test : pd.Series  — integer labels
          train_df / test_df : pd.DataFrame with columns ['text', 'label']
    """
    x_strings = _tokens_to_strings(df[text_col])
    y = df[label_col].replace({"spam": 1, "ham": 0}) if df[label_col].dtype == object else df[label_col]

    X_train, X_test, y_train, y_test = train_test_split(
        x_strings,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    train_df = pd.DataFrame({"text": X_train, "label": y_train})
    test_df  = pd.DataFrame({"text": X_test,  "label": y_test})

    print(
        f"[feature_extraction] '{text_col}' split — "
        f"train: {len(train_df):,}  test: {len(test_df):,}"
    )
    return X_train, X_test, y_train, y_test, train_df, test_df
