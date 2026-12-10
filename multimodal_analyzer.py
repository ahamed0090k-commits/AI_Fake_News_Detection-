"""
Multimodal News Analysis Module (Text + Image Consistency & Evidence Fusion).

Combines:
  1. Text classification via the trained TF-IDF + Logistic Regression pipeline
     with explicit uncertainty handling (Likely Real / Likely Fake / Uncertain).
  2. Technical & metadata image analysis via image_analyzer.py.
  3. Text-image semantic/temporal consistency checks using embedded metadata
     captions, year comparisons, and optional vision-language hooks without
     fabricating uncalibrated combined probabilities.
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import re
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from image_analyzer import analyze_image
from train_model import clean_text

YEAR_REGEX = re.compile(r"\b(19\d{2}|20\d{2})\b")
TOKEN_REGEX = re.compile(r"[a-z]{3,}")

# Predictions with max probability below this threshold are flagged Uncertain
TEXT_UNCERTAINTY_THRESHOLD = 62.0


def analyze_text_signal(pipeline: Any, raw_text: str) -> dict[str, Any]:
    """
    Classify pre-validated news text using the saved TF-IDF + Logistic Regression
    pipeline, mapping borderline probabilities to 'Uncertain'.
    """
    if pipeline is None:
        return {
            "available": False,
            "prediction": "Uncertain",
            "raw_label": "UNAVAILABLE",
            "confidence": None,
            "category": "yellow",
            "explanation": (
                "The text classification model (model/fake_news_pipeline.pkl) is not loaded. "
                "Please train the model with train_model.py."
            ),
            "top_terms": [],
        }

    cleaned = clean_text(raw_text)
    if hasattr(pipeline, "named_steps") and "tfidf" in pipeline.named_steps:
        tfidf_vec = pipeline.named_steps["tfidf"].transform([cleaned])
        if tfidf_vec.nnz == 0:
            raise ValueError(
                "None of the words in the submitted text matched the trained vocabulary. "
                "Please enter a standard English news headline or article."
            )

    probabilities = pipeline.predict_proba([cleaned])[0]
    classes = list(pipeline.classes_)
    pred_index = int(np.argmax(probabilities))
    pred_class = int(classes[pred_index])
    confidence_pct = round(float(probabilities[pred_index]) * 100.0, 2)

    raw_label = "REAL NEWS" if pred_class == 1 else "FAKE NEWS"

    # Extract top contributing TF-IDF terms for user-friendly explanation
    top_terms: list[str] = []
    if hasattr(pipeline, "named_steps") and "tfidf" in pipeline.named_steps:
        vectorizer = pipeline.named_steps["tfidf"]
        vec = vectorizer.transform([cleaned])
        if vec.nnz > 0:
            feature_names = vectorizer.get_feature_names_out()
            nz_indices = vec.nonzero()[1]
            nz_scores = vec.data
            ranked = sorted(
                zip(nz_indices, nz_scores), key=lambda item: item[1], reverse=True
            )[:6]
            top_terms = [str(feature_names[idx]) for idx, _ in ranked]

    if confidence_pct < TEXT_UNCERTAINTY_THRESHOLD:
        prediction = "Uncertain"
        category = "yellow"
        explanation = (
            f"Model confidence ({confidence_pct:.2f}%) falls below the {TEXT_UNCERTAINTY_THRESHOLD:.0f}% "
            f"decision margin (leaning {raw_label}), so the text is marked Uncertain."
        )
    elif pred_class == 1:
        prediction = "Likely Real"
        category = "green"
        explanation = (
            f"Linguistic and TF-IDF n-gram patterns align more closely with Real News examples "
            f"in the training corpus ({confidence_pct:.2f}% model confidence)."
        )
    else:
        prediction = "Likely Fake"
        category = "red"
        explanation = (
            f"Linguistic and TF-IDF n-gram patterns align more closely with Fake News examples "
            f"in the training corpus ({confidence_pct:.2f}% model confidence)."
        )

    return {
        "available": True,
        "prediction": prediction,
        "raw_label": raw_label,
        "confidence": confidence_pct,
        "category": category,
        "explanation": explanation,
        "top_terms": top_terms,
    }


def _extract_meaningful_keywords(text: str) -> set[str]:
    """Return meaningful lowercase English keywords excluding stop words."""
    tokens = TOKEN_REGEX.findall(clean_text(text))
    return {tok for tok in tokens if tok not in ENGLISH_STOP_WORDS}


def evaluate_text_image_consistency(
    news_text: str, image_result: dict[str, Any]
) -> dict[str, Any]:
    """
    Compare submitted text against verifiable image signals (embedded caption/title
    metadata and capture timestamps). Returns an honest consistency status without
    fabricating uncalibrated visual similarity numbers.
    """
    text_keywords = _extract_meaningful_keywords(news_text)
    embedded_caption = image_result.get("embedded_caption", "")
    caption_keywords = _extract_meaningful_keywords(embedded_caption)

    # Check temporal conflict if EXIF capture year conflicts with explicit years in text
    capture_date = image_result.get("capture_date", "")
    capture_years = YEAR_REGEX.findall(capture_date) if capture_date != "Not present" else []
    text_years = YEAR_REGEX.findall(news_text)

    if capture_years and text_years:
        img_year = int(capture_years[0])
        txt_years_int = [int(y) for y in text_years]
        if all(abs(ty - img_year) >= 2 for ty in txt_years_int):
            return {
                "status": "Possible context mismatch detected.",
                "category": "yellow",
                "matched_keywords": [],
                "details": (
                    f"Embedded image capture date ({capture_date}) differs significantly from the "
                    f"year(s) mentioned in the text ({', '.join(sorted(set(text_years)))}). "
                    "An older photograph may be reused out of context."
                ),
            }

    if len(caption_keywords) >= 3:
        overlap = sorted(text_keywords.intersection(caption_keywords))
        jaccard = len(overlap) / max(1, len(text_keywords.union(caption_keywords)))
        if not overlap or jaccard < 0.03:
            return {
                "status": "Possible context mismatch detected.",
                "category": "yellow",
                "matched_keywords": [],
                "details": (
                    "Embedded image description/metadata keywords do not overlap with the submitted "
                    f"news text (embedded metadata: '{embedded_caption[:120]}')."
                ),
            }
        return {
            "status": "Metadata keywords align with submitted text.",
            "category": "green",
            "matched_keywords": overlap[:8],
            "details": (
                f"Found {len(overlap)} overlapping descriptive keyword(s) between embedded image "
                f"metadata and the submitted article ({', '.join(overlap[:6])})."
            ),
        }

    return {
        "status": "Insufficient semantic evidence",
        "category": "yellow",
        "matched_keywords": [],
        "details": (
            "No embedded image caption/description metadata or vision-language (CLIP) model is "
            "available to automatically compare pixel content against the submitted text."
        ),
    }


def analyze_multimodal(
    pipeline: Any,
    news_text: str,
    image_path: str | Path,
    provenance_path: Path | None = None,
) -> dict[str, Any]:
    """
    Execute text analysis, image analysis, and text-image consistency checks,
    returning separate component results and a cautious combined assessment.
    """
    text_result = analyze_text_signal(pipeline, news_text)
    image_result = (
        analyze_image(image_path, provenance_path=provenance_path)
        if provenance_path is not None
        else analyze_image(image_path)
    )
    consistency_result = evaluate_text_image_consistency(news_text, image_result)

    text_pred = text_result["prediction"]
    img_assess = image_result["assessment"]
    consistency_status = consistency_result["status"]

    # Careful evidence fusion: never average unrelated confidence scores
    if text_pred == "Likely Fake" or img_assess == "Possible manipulation indicators detected":
        combined_assessment = "Potentially misleading"
        combined_category = "red"
        reasons: list[str] = []
        if text_pred == "Likely Fake":
            reasons.append("Text classifier flagged patterns resembling Fake News.")
        if img_assess == "Possible manipulation indicators detected":
            reasons.append("Image analysis detected editing or manipulation indicators.")
        if consistency_status == "Possible context mismatch detected.":
            reasons.append("Text and image metadata also show a possible context mismatch.")
        combined_explanation = " ".join(reasons)
    elif consistency_status == "Possible context mismatch detected.":
        combined_assessment = "Context mismatch"
        combined_category = "yellow"
        combined_explanation = (
            "Possible context mismatch detected between text and image metadata. "
            "Unrelated or mismatched media does not automatically prove the text itself is fabricated, "
            "so further verification is recommended."
        )
    elif (
        text_pred == "Likely Real"
        and img_assess == "No manipulation evidence detected"
        and consistency_status != "Possible context mismatch detected."
    ):
        combined_assessment = "Likely consistent"
        combined_category = "green"
        combined_explanation = (
            "Text patterns align with Real News and technical image checks found no manipulation "
            "indicators. Independent source verification is still recommended."
        )
    else:
        combined_assessment = "Insufficient evidence"
        combined_category = "yellow"
        combined_explanation = (
            "Available text, image, and semantic signals are not strong enough to confirm "
            "consistency or manipulation reliably without additional verification."
        )

    return {
        "text_analysis": text_result,
        "image_analysis": image_result,
        "consistency_analysis": consistency_result,
        "combined_assessment": combined_assessment,
        "combined_category": combined_category,
        "combined_explanation": combined_explanation,
    }
