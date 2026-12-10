"""
Machine Learning Training Pipeline for AI-Based Fake News Detection System.

Trains a TF-IDF + Logistic Regression classification pipeline on the Kaggle
Fake and Real News dataset (Fake.csv and True.csv), evaluates performance on a
stratified test split without data leakage, and saves the trained pipeline and
evaluation report to the model/ directory.
"""

from __future__ import annotations

import os

# Prevent OpenBLAS multi-thread buffer allocation errors on constrained environments
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
MODEL_DIR = BASE_DIR / "model"
DEFAULT_FAKE_CSV = DATASET_DIR / "Fake.csv"
DEFAULT_TRUE_CSV = DATASET_DIR / "True.csv"
DEFAULT_MODEL_PATH = MODEL_DIR / "fake_news_pipeline.pkl"
DEFAULT_REPORT_PATH = MODEL_DIR / "evaluation_report.txt"

RANDOM_STATE = 42
TEST_SIZE = 0.20

URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
HTML_TAG_PATTERN = re.compile(r"<[^>]+>")
NON_ALNUM_PATTERN = re.compile(r"[^a-z0-9\s]")
WHITESPACE_PATTERN = re.compile(r"\s+")


def clean_text(text: Any) -> str:
    """
    Normalize raw news headline or article text consistently for training
    and inference.
    """
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""
    value = str(text).lower()
    value = URL_PATTERN.sub(" ", value)
    value = HTML_TAG_PATTERN.sub(" ", value)
    value = NON_ALNUM_PATTERN.sub(" ", value)
    value = WHITESPACE_PATTERN.sub(" ", value).strip()
    return value


def check_dataset_files(
    fake_csv: Path = DEFAULT_FAKE_CSV,
    true_csv: Path = DEFAULT_TRUE_CSV,
) -> tuple[bool, list[str]]:
    """Verify that Fake.csv and True.csv exist in the dataset directory."""
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    missing: list[str] = []
    if not fake_csv.is_file():
        missing.append(str(fake_csv))
    if not true_csv.is_file():
        missing.append(str(true_csv))
    return len(missing) == 0, missing


def print_dataset_instructions(missing_files: list[str]) -> None:
    """Display clear instructions when Kaggle dataset files are missing."""
    print("=" * 70)
    print("DATASET NOT FOUND")
    print("=" * 70)
    print("The required dataset files are missing:")
    for path in missing_files:
        print(f"  - {path}")
    print()
    print("How to obtain and place the dataset:")
    print("  1. Visit: https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset")
    print("  2. Download and extract the dataset archive (archive.zip).")
    print("  3. Place Fake.csv and True.csv inside:")
    print(f"       {DATASET_DIR}")
    print("  4. Re-run this script:")
    print("       python train_model.py")
    print("=" * 70)


def load_and_prepare_dataset(
    fake_csv: Path = DEFAULT_FAKE_CSV,
    true_csv: Path = DEFAULT_TRUE_CSV,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Load Fake.csv and True.csv, inspect structure, handle missing values and
    duplicates, combine into a unified DataFrame, and clean text.

    Labels:
        Fake = 0
        Real = 1
    """
    fake_df = pd.read_csv(fake_csv)
    true_df = pd.read_csv(true_csv)

    inspection: dict[str, Any] = {
        "fake_raw_rows": len(fake_df),
        "true_raw_rows": len(true_df),
        "fake_columns": list(fake_df.columns),
        "true_columns": list(true_df.columns),
        "fake_missing_values": fake_df.isna().sum().to_dict(),
        "true_missing_values": true_df.isna().sum().to_dict(),
    }

    fake_df = fake_df.copy()
    true_df = true_df.copy()
    fake_df["label"] = 0
    true_df["label"] = 1

    combined_df = pd.concat([fake_df, true_df], ignore_index=True)

    # Safely combine title and text (handling missing columns or NaN values)
    titles = (
        combined_df["title"].fillna("").astype(str)
        if "title" in combined_df.columns
        else pd.Series("", index=combined_df.index)
    )
    bodies = (
        combined_df["text"].fillna("").astype(str)
        if "text" in combined_df.columns
        else pd.Series("", index=combined_df.index)
    )
    combined_df["raw_content"] = (titles + " " + bodies).str.strip()
    combined_df["clean_content"] = combined_df["raw_content"].apply(clean_text)

    # Remove empty rows after cleaning
    before_empty_drop = len(combined_df)
    combined_df = combined_df[combined_df["clean_content"].str.len() > 0].copy()
    inspection["empty_rows_removed"] = before_empty_drop - len(combined_df)

    # Remove exact duplicate cleaned texts to prevent train/test leakage
    before_dedup = len(combined_df)
    combined_df = combined_df.drop_duplicates(subset=["clean_content"]).copy()
    inspection["duplicate_rows_removed"] = before_dedup - len(combined_df)

    # Check Reuters dateline source pattern (known bias in ISOT/Bisaillon dataset)
    reuters_count = int(
        bodies.loc[combined_df.index]
        .str.contains(r"\(Reuters\)", case=False, regex=True)
        .sum()
    )
    inspection["reuters_dateline_rows"] = reuters_count
    inspection["final_total_rows"] = len(combined_df)
    inspection["final_fake_rows"] = int((combined_df["label"] == 0).sum())
    inspection["final_real_rows"] = int((combined_df["label"] == 1).sum())

    if "subject" in combined_df.columns:
        inspection["subject_counts"] = (
            combined_df["subject"].fillna("Unknown").value_counts().to_dict()
        )
    else:
        inspection["subject_counts"] = {}

    return combined_df[["clean_content", "label"]], inspection


def build_pipeline(min_df: int = 2, max_df: float = 0.7) -> Pipeline:
    """Create a fresh TF-IDF + Logistic Regression Scikit-learn Pipeline."""
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                max_features=10000,
                ngram_range=(1, 1),
                min_df=2,
                max_df=0.95,
                dtype=np.float32,
                sublinear_tf=True
                )
            ),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    random_state=RANDOM_STATE,
                    class_weight="balanced",
                    C=1.0,
                ),
            ),
        ]
    )


def format_evaluation_report(
    inspection: dict[str, Any],
    train_size: int,
    test_size: int,
    metrics: dict[str, Any],
) -> str:
    """Format dataset inspection summary and test evaluation metrics."""
    cm = metrics["confusion_matrix"]
    lines = [
        "AI-BASED FAKE NEWS DETECTION SYSTEM - MODEL EVALUATION REPORT",
        "=" * 70,
        f"Generated At (UTC): {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}",
        "Algorithm: TF-IDF Vectorizer + Logistic Regression (class_weight='balanced')",
        f"Train/Test Split: Stratified {int((1 - TEST_SIZE) * 100)}/{int(TEST_SIZE * 100)} (random_state={RANDOM_STATE})",
        "",
        "1. DATASET INSPECTION SUMMARY",
        "-" * 70,
        f"Raw Fake.csv rows        : {inspection['fake_raw_rows']}",
        f"Raw True.csv rows        : {inspection['true_raw_rows']}",
        f"Empty rows removed       : {inspection['empty_rows_removed']}",
        f"Duplicate rows removed   : {inspection['duplicate_rows_removed']}",
        f"Final usable samples     : {inspection['final_total_rows']}",
        f"  - Fake News (label=0)  : {inspection['final_fake_rows']}",
        f"  - Real News (label=1)  : {inspection['final_real_rows']}",
        f"Rows mentioning (Reuters): {inspection['reuters_dateline_rows']}",
        f"Training samples         : {train_size}",
        f"Testing samples          : {test_size}",
        "",
        "2. TEST SET EVALUATION METRICS",
        "-" * 70,
        f"Accuracy                 : {metrics['accuracy']:.4f} ({metrics['accuracy'] * 100:.2f}%)",
        f"Precision (weighted)     : {metrics['precision_weighted']:.4f}",
        f"Recall (weighted)        : {metrics['recall_weighted']:.4f}",
        f"F1-Score (weighted)      : {metrics['f1_weighted']:.4f}",
        f"Precision (Fake=0)       : {metrics['precision_fake']:.4f}",
        f"Recall (Fake=0)          : {metrics['recall_fake']:.4f}",
        f"F1-Score (Fake=0)        : {metrics['f1_fake']:.4f}",
        f"Precision (Real=1)       : {metrics['precision_real']:.4f}",
        f"Recall (Real=1)          : {metrics['recall_real']:.4f}",
        f"F1-Score (Real=1)        : {metrics['f1_real']:.4f}",
        "",
        "3. CONFUSION MATRIX (rows=Actual [Fake=0, Real=1], cols=Predicted [Fake=0, Real=1])",
        "-" * 70,
        f"[[{cm[0][0]:>6}, {cm[0][1]:>6}],",
        f" [{cm[1][0]:>6}, {cm[1][1]:>6}]]",
        "",
        "4. CLASSIFICATION REPORT",
        "-" * 70,
        metrics["classification_report"].strip(),
        "",
        "5. HONEST LIMITATIONS & SOURCE BIAS NOTE",
        "-" * 70,
        "- Model learns lexical and stylistic patterns from historical 2016-2017 news data.",
        "- Many Real News samples contain publisher markers (e.g., '(Reuters)') which can",
        "  introduce source-style bias rather than verifying factual truth.",
        "- Unseen topics, modern slang, or short headlines outside the training distribution",
        "  may receive lower-confidence or inaccurate classifications.",
    ]
    return "\n".join(lines) + "\n"


def train_and_evaluate(
    fake_csv: Path = DEFAULT_FAKE_CSV,
    true_csv: Path = DEFAULT_TRUE_CSV,
    model_path: Path = DEFAULT_MODEL_PATH,
    report_path: Path = DEFAULT_REPORT_PATH,
    min_df: int = 2,
    max_df: float = 0.7,
) -> dict[str, Any]:
    """
    Execute end-to-end training without data leakage, evaluate on the test set,
    and persist the fitted pipeline and evaluation report.
    """
    df, inspection = load_and_prepare_dataset(fake_csv=fake_csv, true_csv=true_csv)

    X = df["clean_content"]
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    # Fit TF-IDF and Logistic Regression strictly on training data
    pipeline = build_pipeline(min_df=min_df, max_df=max_df)
    pipeline.fit(X_train, y_train)

    # Evaluate strictly on unseen test split
    y_pred = pipeline.predict(X_test)
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1]).tolist()
    cls_report = classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=["FAKE NEWS (0)", "REAL NEWS (1)"],
        digits=4,
    )

    metrics: dict[str, Any] = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision_weighted": float(
            precision_score(y_test, y_pred, average="weighted", zero_division=0)
        ),
        "recall_weighted": float(
            recall_score(y_test, y_pred, average="weighted", zero_division=0)
        ),
        "f1_weighted": float(
            f1_score(y_test, y_pred, average="weighted", zero_division=0)
        ),
        "precision_fake": float(
            precision_score(y_test, y_pred, pos_label=0, zero_division=0)
        ),
        "recall_fake": float(
            recall_score(y_test, y_pred, pos_label=0, zero_division=0)
        ),
        "f1_fake": float(f1_score(y_test, y_pred, pos_label=0, zero_division=0)),
        "precision_real": float(
            precision_score(y_test, y_pred, pos_label=1, zero_division=0)
        ),
        "recall_real": float(
            recall_score(y_test, y_pred, pos_label=1, zero_division=0)
        ),
        "f1_real": float(f1_score(y_test, y_pred, pos_label=1, zero_division=0)),
        "confusion_matrix": cm,
        "classification_report": cls_report,
    }

    model_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(pipeline, model_path)
    report_text = format_evaluation_report(
        inspection=inspection,
        train_size=len(X_train),
        test_size=len(X_test),
        metrics=metrics,
    )
    report_path.write_text(report_text, encoding="utf-8")

    return {
        "inspection": inspection,
        "metrics": metrics,
        "model_path": str(model_path),
        "report_path": str(report_path),
    }


def main() -> int:
    """CLI entry point for training the Fake News Detection pipeline."""
    exists, missing = check_dataset_files()
    if not exists:
        print_dataset_instructions(missing)
        return 1

    print("Dataset files found. Loading and preparing dataset...")
    result = train_and_evaluate()
    metrics = result["metrics"]
    print(f"Model saved to      : {result['model_path']}")
    print(f"Evaluation report   : {result['report_path']}")
    print(f"Test Accuracy       : {metrics['accuracy'] * 100:.2f}%")
    print(f"Test F1 (weighted)  : {metrics['f1_weighted']:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
