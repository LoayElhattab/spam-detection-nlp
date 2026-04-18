"""
evaluation.py
-------------
Model evaluation utilities — accuracy scores and classification reports.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report


def print_metrics(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    y_pred_train: np.ndarray,
    y_pred_test: np.ndarray,
    model_name: str = "Model",
) -> None:
    """
    Print train/test accuracy and a full classification report for the test set.

    Parameters
    ----------
    train_df : pd.DataFrame
        DataFrame with a 'label' column (true training labels).
    test_df : pd.DataFrame
        DataFrame with a 'label' column (true test labels).
    y_pred_train : np.ndarray
        Predicted labels for the training set.
    y_pred_test : np.ndarray
        Predicted labels for the test set.
    model_name : str
        Descriptive name printed in the header (e.g. 'Stemmed Model').
    """
    train_acc = accuracy_score(train_df["label"], y_pred_train)
    test_acc  = accuracy_score(test_df["label"],  y_pred_test)

    separator = "=" * 60
    print(f"\n{separator}")
    print(f"  {model_name}")
    print(separator)
    print(f"  Train Accuracy : {train_acc:.4f}  ({train_acc * 100:.2f}%)")
    print(f"  Test  Accuracy : {test_acc:.4f}  ({test_acc  * 100:.2f}%)")
    print(separator)
    print("\nClassification Report (Test Set):")
    print(
        classification_report(
            test_df["label"],
            y_pred_test,
            target_names=["Ham", "Spam"],
        )
    )


def compare_models(
    test_dfA: pd.DataFrame,
    test_dfB: pd.DataFrame,
    y_pred_testA: np.ndarray,
    y_pred_testB: np.ndarray,
) -> None:
    """
    Print a side-by-side comparison summary of both pipeline models.

    Parameters
    ----------
    test_dfA, test_dfB : pd.DataFrame
        Test DataFrames for Pipeline A (stemmed) and Pipeline B (lemmatized).
    y_pred_testA, y_pred_testB : np.ndarray
        Test predictions for each pipeline.
    """
    accA = accuracy_score(test_dfA["label"], y_pred_testA)
    accB = accuracy_score(test_dfB["label"], y_pred_testB)

    print("\n" + "=" * 60)
    print("  MODEL COMPARISON SUMMARY")
    print("=" * 60)
    print(f"  {'Pipeline':<30} {'Test Accuracy':>15}")
    print(f"  {'-'*30} {'-'*15}")
    print(f"  {'Naive Bayes + Stemming':<30} {accA:>14.4f}")
    print(f"  {'Naive Bayes + Lemmatization':<30} {accB:>14.4f}")
    print("=" * 60)
