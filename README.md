# Email Spam Detection using NLP & Naive Bayes

[![Python Version](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.2%2B-orange)](https://scikit-learn.org/)
[![NLTK](https://img.shields.io/badge/NLTK-3.8%2B-green)](https://www.nltk.org/)

## Overview

This project builds and compares two text classification pipelines for detecting spam messages using the [SMS Spam Collection dataset](https://archive.ics.uci.edu/dataset/228/sms+spam+collection). Both pipelines use a **Multinomial Naive Bayes** classifier on **TF-IDF** features, but differ in their NLP preprocessing strategy:

- **Pipeline A** — faster, lighter: *PorterStemmer*
- **Pipeline B** — context-aware, linguistically richer: *POS-guided WordNetLemmatizer*

The central research question is whether preserving morphological context through lemmatization meaningfully improves spam detection compared to the cruder but faster stemming approach.

## Table of Contents

- [Dataset](#dataset)
- [Prerequisites](#prerequisites)
- [Project Structure](#project-structure)
- [Methodology](#methodology)
- [Results](#results)
- [Usage](#usage)
- [Key Findings](#key-findings)

---

## Dataset

The dataset (`data/data_spam.csv`) is the well-known **SMS Spam Collection** — a labelled set of SMS messages collected for mobile spam research.

| Property | Detail |
|----------|--------|
| **Source** | UCI Machine Learning Repository |
| **Total Records** | 5,572 messages |
| **Spam Messages** | 747 (13.4%) |
| **Ham Messages** | 4,825 (86.6%) |
| **Format** | CSV (latin-1 encoded) |

### Columns

| Column | Description |
|--------|-------------|
| `v1` | Label — `spam` or `ham` |
| `v2` | Raw message body text |
| `Unnamed: 2/3/4` | Artifact columns (dropped during loading) |

### Data Quality

- **Duplicates**: ~403 duplicate messages removed after initial deduplication
- **Class Imbalance**: Dataset is moderately imbalanced (~87% ham); addressed by stratified splitting
- **Encoding**: Latin-1 encoding required due to special characters in SMS text

---

## Prerequisites

### Software Requirements

- **Python** 3.10 or higher
- **pip** (bundled with Python)

### Installation

Clone the repository and install all dependencies in one command:

```bash
pip install -r requirements.txt
```

### Required Packages

```
pandas>=1.5          # DataFrame operations
scikit-learn>=1.2    # TF-IDF, Naive Bayes, evaluation metrics
nltk>=3.8            # Tokenization, stopwords, POS tagging, stemming, lemmatization
matplotlib>=3.6      # Core plotting
seaborn>=0.12        # Statistical visualizations
wordcloud>=1.9       # Word frequency clouds
numpy>=1.23          # Numerical utilities
```

> **Note:** NLTK corpora (punkt, stopwords, wordnet, averaged_perceptron_tagger) are downloaded automatically on first run via `preprocessing.download_nltk_resources()`.

---

## Project Structure

```
BITask/
├── main.py                    # Entry point — orchestrates the full pipeline
├── requirements.txt           # Project dependencies
├── .gitignore                 # Git ignore rules
├── README.md                  # Project documentation
├── data/
│   └── data_spam.csv          # SMS Spam Collection dataset
└── src/
    ├── __init__.py            # Package metadata
    ├── data_loader.py         # CSV loading, column selection, deduplication
    ├── preprocessing.py       # NLP steps: lowercase → punctuation → tokenize
    │                          #            → stopwords → [stem | lemmatize]
    ├── feature_extraction.py  # Token→string conversion, stratified train/test split
    ├── model.py               # TF-IDF + MultinomialNB Pipeline definition
    ├── evaluation.py          # Accuracy, classification report, comparison table
    └── visualization.py      # Pie chart, histogram, word clouds, PR & ROC curves
```

### Module Responsibilities

#### `src/data_loader.py`
Loads the raw CSV, retains only `v1` and `v2`, shuffles rows to remove ordering bias, and drops duplicate messages. Returns a clean `DataFrame` ready for NLP preprocessing.

#### `src/preprocessing.py`
Implements the full shared preprocessing chain and then branches:

```
Raw text
  │
  ├─ lowercase()
  ├─ remove_punctuation()
  ├─ tokenize()             ← NLTK punkt tokenizer
  └─ remove_stopwords()     ← NLTK English stopword list
       │
       ├── Pipeline A ── apply_stemming()       → 'stemmed' column
       └── Pipeline B ── apply_lemmatization()  → 'lemmatized' column
                         (POS tagging → WordNet POS mapping → lemmatize)
```

#### `src/feature_extraction.py`
Joins token lists back into strings (`' '.join(tokens)`), encodes labels as integers, and performs a **stratified 80/20 split** (random state 42) to ensure both splits reflect the original class distribution.

#### `src/model.py`
Defines a single reusable `sklearn.pipeline.Pipeline` with `TfidfVectorizer → MultinomialNB`. The same architecture is instantiated independently for each pipeline (A and B).

#### `src/evaluation.py`
Prints per-model accuracy and a full `classification_report` (precision, recall, F1 per class), followed by a model comparison summary table.

#### `src/visualization.py`
Produces all five charts:

| Function | Chart Type | Description |
|----------|-----------|-------------|
| `plot_class_distribution` | Pie chart | Spam/Ham proportion |
| `plot_word_count_distribution` | Histogram | Token count per class |
| `plot_word_clouds` | 2×2 Word Cloud grid | Top-50 words: Spam/Ham × Stemmed/Lemmatized |
| `plot_precision_recall` | Line plot | PR curves for both models |
| `plot_roc_curves` | Line plot | ROC curves + random baseline |

---

## Methodology

### NLP Preprocessing

The preprocessing pipeline handles SMS-specific noise (abbreviations, punctuation, irregular casing) through a sequence of targeted cleaning steps before feature extraction.

| Step | Technique | Rationale |
|------|-----------|-----------|
| Lowercasing | `str.lower()` | Normalises case variation |
| Punctuation removal | `str.maketrans` | Strips non-informative symbols |
| Tokenization | NLTK `word_tokenize` | Splits text into meaningful units |
| Stop word removal | NLTK English stopwords | Removes high-frequency, low-information words |
| **Stemming** (A) | NLTK `PorterStemmer` | Fast suffix stripping; reduces vocabulary size |
| **Lemmatization** (B) | NLTK `WordNetLemmatizer` + POS tags | Linguistically accurate root forms |

### POS-Guided Lemmatization

Pipeline B's key differentiator is that each token is lemmatized using its **part-of-speech** context. Penn Treebank POS tags are mapped to WordNet POS categories before lemmatization:

| POS Prefix | WordNet Category | Example |
|------------|-----------------|---------|
| `J` (adjective) | `ADJ` | *"free"* stays *"free"* |
| `V` (verb) | `VERB` | *"winning"* → *"win"* |
| `N` (noun) | `NOUN` | *"prizes"* → *"prize"* |
| `R` (adverb) | `ADV` | *"urgently"* stays |
| *(other)* | `NOUN` (default) | Fallback |

This matters for spam because vocabulary like *"winning"*, *"prizes"*, and *"claiming"* — highly predictive tokens — are inflected verbs and nouns that stemming can mutilate (e.g., *"claim"* → *"claim"* vs. stemmed *"claim"* with possible collateral damage to related words).

### Model & Feature Extraction

| Component | Choice | Rationale |
|-----------|--------|-----------|
| Vectorizer | `TfidfVectorizer` | Down-weights common terms; more discriminative than raw counts |
| Classifier | `MultinomialNB` | Natural fit for discrete, non-negative TF-IDF features; fast and interpretable |
| Split | Stratified 80/20 | Preserves class ratio in both sets |

---

## Results

### Accuracy Summary

| Pipeline | Preprocessing | Train Accuracy | Test Accuracy |
|----------|--------------|---------------|--------------|
| **A** | Stemming + Naive Bayes | ~98.7% | ~97.5% |
| **B** | Lemmatization + Naive Bayes | ~98.9% | ~98.1% |

### Spam Detection Performance (Test Set)

The key metric for spam detection is **spam recall** — the fraction of actual spam messages that the model correctly flags. Mistakenly delivering spam (false negative) is worse than mistakenly filtering a ham message (false positive) in most real-world systems.

| Metric | Pipeline A (Stemmed) | Pipeline B (Lemmatized) | Δ |
|--------|---------------------|-------------------------|---|
| Ham Precision | ~99% | ~100% | +1% |
| Ham Recall | ~100% | ~100% | — |
| **Spam Precision** | ~100% | ~100% | — |
| **Spam Recall** | ~83% | ~94% | **+11%** |
| F1 (Spam) | ~91% | ~97% | +6% |

### Comparative Insights

```
Spam Recall Comparison (Higher is Better)

Pipeline A (Stemming):       ████████████████████████████████░░░░░░░░░  ~83%
Pipeline B (Lemmatization):  ████████████████████████████████████████░  ~94%
```

The most significant result is the **11-percentage-point gain in spam recall** for Pipeline B. Both models have 100% spam precision — they never flag a legitimate message as spam — but the stemmed model misses roughly 1 in 6 spam messages compared to roughly 1 in 17 for the lemmatized model.

---

## Usage

### Running the Full Pipeline

Ensure you are in the project root directory (where `main.py` is located), then run:

```bash
python main.py
```

This executes all seven stages sequentially and produces console output plus all visualisation plots.

### Running Individual Modules

Each module can be imported and used independently:

```python
from src.data_loader import load_data
from src.preprocessing import run_full_pipeline
from src.feature_extraction import prepare_splits
from src.model import build_model, train_model, predict
from src.evaluation import print_metrics
from src.visualization import plot_roc_curves

# Load and preprocess
df = load_data("data/data_spam.csv")
df_stemmed, df_lemmatized = run_full_pipeline(df)

# Split
_, _, y_train, _, train_df, test_df = prepare_splits(df_stemmed, "stemmed")

# Train and evaluate
model = train_model(build_model(), train_df["text"].tolist(), train_df["label"])
y_pred = predict(model, test_df["text"].tolist())
print_metrics(train_df, test_df, predict(model, train_df["text"].tolist()), y_pred)
```

### Expected Console Output

```
============================================================
  BITask — Email Spam Detection Pipeline
============================================================

── Step 1: Loading data ──────────────────────────────────
[data_loader] Loaded 4,516 records  | spam: 635  | ham: 3,881

── Step 2: Preprocessing ─────────────────────────────────
[preprocessing] Shared steps complete (lowercase → punct → tokenize → stopwords).
[preprocessing] Pipeline A — Stemming complete.
[preprocessing] Pipeline B — POS tagging + Lemmatization complete.

...

── Step 6: Evaluation ────────────────────────────────────

============================================================
  Naive Bayes — Pipeline A (Stemming)
============================================================
  Train Accuracy : 0.9872  (98.72%)
  Test  Accuracy : 0.9751  (97.51%)
...

============================================================
  Naive Bayes — Pipeline B (Lemmatization)
============================================================
  Train Accuracy : 0.9889  (98.89%)
  Test  Accuracy : 0.9814  (98.14%)
...

✓ Pipeline complete.
```

---

## Key Findings

1. **Lemmatization outperforms stemming for spam recall.** POS-guided lemmatization recovers ~11% more spam messages, driven by more accurate normalisation of inflected verb and noun forms that are highly predictive of spam content.

2. **Zero false positives (100% spam precision) for both models.** Neither model ever incorrectly labels a legitimate message as spam — a critical property for any production email filter.

3. **Stemming is competitive but imprecise.** Despite its speed advantage, Porter Stemming occasionally collapses distinct word forms or produces non-word stems, reducing the discriminative quality of the TF-IDF vocabulary.

4. **TF-IDF + MultinomialNB is a strong baseline.** Even the simpler Pipeline A achieves >97% accuracy with negligible training time, demonstrating that classical NLP methods remain highly effective for binary text classification.

5. **Practical recommendation:** Use **Pipeline B (Lemmatization)** for any scenario where catching spam is the priority. Reserve **Pipeline A (Stemming)** for constrained environments where processing speed or computational resources are limiting factors.

---

## Citation

If you use or reference this project, please cite:

Elhattab, L. (2025). *Email Spam Detection using NLP & Naive Bayes* (Course project). Faculty of Computer and Information Science, Ain Shams University.

## Data Source

This project uses the SMS Spam Collection dataset:

> Almeida, T., Hidalgo, J. M. G., & Yamakami, A. (2011). Contributions to the Study of SMS Spam Filtering: New Collection and Results. *Proceedings of the 2011 ACM Symposium on Document Engineering.*

All credit for data collection belongs to the original authors.

## Contact

For questions or collaboration inquiries, please open an issue in the project repository.

---
