"""
data_loader.py
--------------
Handles loading and initial cleaning of the raw dataset.
"""

import pandas as pd


def load_data(path: str = "data/data_spam.csv") -> pd.DataFrame:
    """
    Load the spam dataset from a CSV file, perform initial cleaning:
      - Drop artifact columns (keep only v1 and v2)
      - Shuffle rows to remove ordering bias
      - Remove duplicate entries

    Parameters
    ----------
    path : str
        File path to the CSV dataset (default: 'data_spam.csv').

    Returns
    -------
    pd.DataFrame
        Cleaned DataFrame with columns ['v1', 'v2'] where:
          v1 = label ('spam' or 'ham')
          v2 = email/SMS body text
    """
    df = pd.read_csv(path, encoding="latin-1")

    # Retain only the label and text columns; drop empty artifact columns
    df = df[["v1", "v2"]]

    # Shuffle to remove ordering bias
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    # Remove duplicate messages
    df.drop_duplicates(inplace=True)
    df.reset_index(drop=True, inplace=True)

    print(f"[data_loader] Loaded {len(df):,} records  "
          f"| spam: {(df['v1'] == 'spam').sum():,}  "
          f"| ham: {(df['v1'] == 'ham').sum():,}")

    return df
