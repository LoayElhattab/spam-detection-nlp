"""
main.py
-------
Entry point for the BITask email spam detection pipeline.

Execution order
---------------
1. Load & clean data           (src/data_loader)
2. NLP preprocessing           (src/preprocessing)
   ├─ Pipeline A → Stemming
   └─ Pipeline B → POS + Lemmatization
3. Train/Test split            (src/feature_extraction)
4. Model training              (src/model)
5. Model evaluation            (src/evaluation)
6. Plots & visualisations      (src/visualization)
"""

from src.data_loader       import load_data
from src.preprocessing     import run_full_pipeline
from src.feature_extraction import prepare_splits
from src.model             import build_model, train_model, predict, predict_proba
from src.evaluation        import print_metrics, compare_models
from src.visualization     import (
    plot_class_distribution,
    plot_word_count_distribution,
    plot_word_clouds,
    plot_precision_recall,
    plot_roc_curves,
)


def main() -> None:
    print("\n" + "=" * 60)
    print("  BITask — Email Spam Detection Pipeline")
    print("=" * 60 + "\n")

    # ------------------------------------------------------------------
    # 1. Data Loading
    # ------------------------------------------------------------------
    print("── Step 1: Loading data ──────────────────────────────────")
    df = load_data("data/data_spam.csv")

    # ------------------------------------------------------------------
    # 2. NLP Preprocessing (shared steps → two diverging pipelines)
    # ------------------------------------------------------------------
    print("\n── Step 2: Preprocessing ─────────────────────────────────")
    df_stemmed, df_lemmatized = run_full_pipeline(df)

    # ------------------------------------------------------------------
    # 3. Visualisations that use the preprocessed (pre-split) data
    # ------------------------------------------------------------------
    print("\n── Step 3: Generating exploratory visualisations ─────────")
    plot_class_distribution(df)
    plot_word_count_distribution(df_stemmed)       # uses tokenized v2
    plot_word_clouds(df_stemmed, df_lemmatized)

    # ------------------------------------------------------------------
    # 4. Feature Extraction / Train-Test Split
    # ------------------------------------------------------------------
    print("\n── Step 4: Feature extraction & train-test split ─────────")
    X_trainA, X_testA, y_trainA, y_testA, train_dfA, test_dfA = prepare_splits(
        df_stemmed, text_col="stemmed"
    )
    X_trainB, X_testB, y_trainB, y_testB, train_dfB, test_dfB = prepare_splits(
        df_lemmatized, text_col="lemmatized"
    )

    # ------------------------------------------------------------------
    # 5. Model Training
    # ------------------------------------------------------------------
    print("\n── Step 5: Model training ────────────────────────────────")
    modelA = build_model()
    modelA = train_model(modelA, X_trainA, y_trainA)

    modelB = build_model()
    modelB = train_model(modelB, X_trainB, y_trainB)

    # ------------------------------------------------------------------
    # 6. Prediction
    # ------------------------------------------------------------------
    y_pred_trainA = predict(modelA, train_dfA["text"].tolist())
    y_pred_testA  = predict(modelA, test_dfA["text"].tolist())

    y_pred_trainB = predict(modelB, train_dfB["text"].tolist())
    y_pred_testB  = predict(modelB, test_dfB["text"].tolist())

    # ------------------------------------------------------------------
    # 7. Evaluation
    # ------------------------------------------------------------------
    print("\n── Step 6: Evaluation ────────────────────────────────────")
    print_metrics(train_dfA, test_dfA, y_pred_trainA, y_pred_testA,
                  model_name="Naive Bayes — Pipeline A (Stemming)")
    print_metrics(train_dfB, test_dfB, y_pred_trainB, y_pred_testB,
                  model_name="Naive Bayes — Pipeline B (Lemmatization)")
    compare_models(test_dfA, test_dfB, y_pred_testA, y_pred_testB)

    # ------------------------------------------------------------------
    # 8. Evaluation Plots (Precision-Recall & ROC)
    # ------------------------------------------------------------------
    print("\n── Step 7: Evaluation plots ──────────────────────────────")
    y_probaA, y_probaB = plot_precision_recall(test_dfA, test_dfB, modelA, modelB)
    plot_roc_curves(test_dfA, test_dfB, y_probaA, y_probaB)

    print("\n✓ Pipeline complete.\n")


if __name__ == "__main__":
    main()
