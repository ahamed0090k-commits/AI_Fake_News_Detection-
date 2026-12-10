"""
Automated unit tests for train_model.py and text inference helpers.
Uses isolated temporary directories so real workspace artifacts are untouched.
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import joblib
import pandas as pd
import pytest

from app import load_ml_model
from multimodal_analyzer import analyze_text_signal
from train_model import (
    check_dataset_files,
    clean_text,
    load_and_prepare_dataset,
    train_and_evaluate,
)


def _create_sample_csvs(tmp_path: Path) -> tuple[Path, Path]:
    """Create minimal labelled CSV fixtures strictly in tmp_path for unit tests."""
    fake_rows = [
        {
            "title": f"Shocking Secret Conspiracy Hoax Claim Number {i}",
            "text": (
                "Breaking viral rumor exposes secret alien scandal hidden by officials "
                "with fabricated claims and sensational clickbait outrage."
            ),
            "subject": "News",
            "date": "2020-01-01",
        }
        for i in range(12)
    ]
    fake_rows.append(fake_rows[0].copy())
    fake_rows.append({"title": "", "text": "", "subject": "News", "date": "2020-01-02"})

    true_rows = [
        {
            "title": f"Central Bank Releases Quarterly Economic Report Number {i}",
            "text": (
                "WASHINGTON (Reuters) - The federal agency published quarterly labour "
                "statistics and fiscal policy updates during a formal press briefing."
            ),
            "subject": "worldnews",
            "date": "2020-01-01",
        }
        for i in range(12)
    ]

    fake_csv = tmp_path / "Fake.csv"
    true_csv = tmp_path / "True.csv"
    pd.DataFrame(fake_rows).to_csv(fake_csv, index=False)
    pd.DataFrame(true_rows).to_csv(true_csv, index=False)
    return fake_csv, true_csv


def test_clean_text_normalizes_input() -> None:
    raw = "<b>BREAKING:</b> Visit https://example.com/news!!   2026 Report???"
    cleaned = clean_text(raw)
    assert cleaned == "breaking visit 2026 report"
    assert clean_text(None) == ""
    assert clean_text(float("nan")) == ""


def test_check_dataset_files(tmp_path: Path) -> None:
    missing_fake = tmp_path / "Fake.csv"
    missing_true = tmp_path / "True.csv"
    ok, missing = check_dataset_files(missing_fake, missing_true)
    assert ok is False
    assert len(missing) == 2

    fake_csv, true_csv = _create_sample_csvs(tmp_path)
    ok, missing = check_dataset_files(fake_csv, true_csv)
    assert ok is True
    assert missing == []


def test_load_and_prepare_dataset_deduplicates_and_labels(tmp_path: Path) -> None:
    fake_csv, true_csv = _create_sample_csvs(tmp_path)
    df, inspection = load_and_prepare_dataset(fake_csv=fake_csv, true_csv=true_csv)

    assert inspection["empty_rows_removed"] == 1
    assert inspection["duplicate_rows_removed"] == 1
    assert inspection["final_fake_rows"] == 12
    assert inspection["final_real_rows"] == 12
    assert set(df["label"].unique()) == {0, 1}


def test_train_and_evaluate_creates_pipeline_and_report(tmp_path: Path) -> None:
    fake_csv, true_csv = _create_sample_csvs(tmp_path)
    model_path = tmp_path / "model" / "fake_news_pipeline.pkl"
    report_path = tmp_path / "model" / "evaluation_report.txt"

    result = train_and_evaluate(
        fake_csv=fake_csv,
        true_csv=true_csv,
        model_path=model_path,
        report_path=report_path,
        min_df=1,
        max_df=0.95,
    )

    assert model_path.is_file()
    assert report_path.is_file()
    report_text = report_path.read_text(encoding="utf-8")
    assert "CONFUSION MATRIX" in report_text
    assert "CLASSIFICATION REPORT" in report_text
    assert result["metrics"]["accuracy"] >= 0.8

    pipeline, err = load_ml_model(model_path)
    assert err is None
    assert pipeline is not None

    real_pred = analyze_text_signal(
        pipeline,
        "Reuters federal agency published quarterly economic report statistics.",
    )
    assert real_pred["prediction"] == "Likely Real"
    assert 0.0 <= real_pred["confidence"] <= 100.0

    fake_pred = analyze_text_signal(
        pipeline,
        "Shocking secret viral rumor alien scandal clickbait hoax!",
    )
    assert fake_pred["prediction"] == "Likely Fake"


def test_load_ml_model_handles_missing_and_corrupted(tmp_path: Path) -> None:
    missing_path = tmp_path / "missing.pkl"
    model, err = load_ml_model(missing_path)
    assert model is None
    assert err is not None and "not found" in err

    corrupted_path = tmp_path / "corrupted.pkl"
    corrupted_path.write_bytes(b"not-a-valid-joblib-pickle")
    model, err = load_ml_model(corrupted_path)
    assert model is None
    assert err is not None and "corrupted" in err

    invalid_obj_path = tmp_path / "invalid_obj.pkl"
    joblib.dump({"not": "a model"}, invalid_obj_path)
    model, err = load_ml_model(invalid_obj_path)
    assert model is None
    assert err is not None and "invalid" in err


def test_analyze_text_signal_rejects_out_of_vocabulary_gibberish(tmp_path: Path) -> None:
    fake_csv, true_csv = _create_sample_csvs(tmp_path)
    model_path = tmp_path / "fake_news_pipeline.pkl"
    report_path = tmp_path / "evaluation_report.txt"
    train_and_evaluate(
        fake_csv=fake_csv,
        true_csv=true_csv,
        model_path=model_path,
        report_path=report_path,
        min_df=1,
        max_df=0.95,
    )
    pipeline, _ = load_ml_model(model_path)
    with pytest.raises(ValueError, match="vocabulary"):
        analyze_text_signal(pipeline, "xqzvptlkjh mnbvcxzasdf qwertypoiuy")
