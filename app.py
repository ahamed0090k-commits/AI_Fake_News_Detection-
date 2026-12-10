"""
Multimodal AI-Based Fake News Detection System - Flask Web Application.

Supports three analysis modes:
  1. Text-Based News Detection (TF-IDF + Logistic Regression)
  2. Image-Based Technical & Metadata Analysis (Pillow + OpenCV)
  3. Combined Text + Image Multimodal Analysis (Evidence Comparison)

Includes secure image upload validation, SQLite persistence for users and
analysis history, CSRF protection, and a personal analytics dashboard.
"""

from __future__ import annotations

import os

# Prevent OpenBLAS multi-thread buffer allocation errors on constrained environments
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import json
import logging
import re
import sqlite3
from datetime import datetime, timezone
from functools import wraps
from pathlib import Path
from typing import Any, Callable

import joblib
from dotenv import load_dotenv
from flask import (
    Flask,
    abort,
    current_app,
    flash,
    g,
    make_response,
    redirect,
    render_template,
    request,
    send_from_directory,
    session,
    url_for,
)
from flask_wtf.csrf import CSRFError, CSRFProtect
from werkzeug.security import check_password_hash, generate_password_hash

from image_analyzer import MAX_IMAGE_BYTES, analyze_image, validate_and_save_image
from multimodal_analyzer import analyze_multimodal, analyze_text_signal
from train_model import clean_text

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

DEFAULT_DB_PATH = BASE_DIR / "database" / "database.db"
DEFAULT_MODEL_PATH = BASE_DIR / "model" / "fake_news_pipeline.pkl"
DEFAULT_UPLOAD_DIR = BASE_DIR / "uploads"
DEFAULT_PROVENANCE_PATH = BASE_DIR / "model" / "known_provenance.json"

MIN_NEWS_LENGTH = 20
MAX_NEWS_LENGTH = 15000
MAX_HEADLINE_LENGTH = 300
HISTORY_PER_PAGE = 10

EMAIL_REGEX = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")
WORD_REGEX = re.compile(r"[a-z]{2,}")
SAFE_UPLOAD_NAME_REGEX = re.compile(r"^[a-f0-9]{32}\.(jpg|jpeg|png|webp)$")

DISCLAIMER_TEXT = (
    "This assessment is generated for educational analysis using Machine Learning "
    "text patterns and technical image inspection. It does not independently verify "
    "whether a real-world event occurred. Always consult trusted primary sources "
    "before sharing news."
)

csrf = CSRFProtect()


def resolve_project_path(raw_path: str | Path, default_path: Path) -> Path:
    """Resolve relative paths against the project root directory."""
    if not raw_path:
        return default_path
    path = Path(raw_path)
    return path if path.is_absolute() else (BASE_DIR / path)


def get_db() -> sqlite3.Connection:
    """Return the per-request SQLite connection with foreign keys enabled."""
    if "db" not in g:
        db_path = Path(current_app.config["DATABASE_PATH"])
        db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(db_path, detect_types=sqlite3.PARSE_DECLTYPES)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        g.db = conn
    return g.db


def close_db(_exception: BaseException | None = None) -> None:
    """Close the per-request SQLite connection at teardown."""
    conn = g.pop("db", None)
    if conn is not None:
        conn.close()


def init_db(db_path: Path) -> None:
    """Create users and analysis_history SQLite tables and indexes."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                full_name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS analysis_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                analysis_type TEXT NOT NULL,
                news_text TEXT,
                image_path TEXT,
                text_prediction TEXT,
                image_assessment TEXT,
                combined_assessment TEXT NOT NULL,
                confidence REAL,
                details_json TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_analysis_history_user_created
                ON analysis_history (user_id, created_at DESC, id DESC);
            """
        )
        conn.commit()


def load_ml_model(model_path: Path) -> tuple[Any | None, str | None]:
    """
    Load the saved Scikit-learn text pipeline once at startup.
    Returns (pipeline, error_message) without crashing when missing or corrupted.
    """
    if not model_path.is_file():
        return None, (
            f"Text Machine Learning model was not found at '{model_path}'. "
            "Download Fake.csv and True.csv into dataset/ and run 'python train_model.py'."
        )
    try:
        pipeline = joblib.load(model_path)
        if not (hasattr(pipeline, "predict") and hasattr(pipeline, "predict_proba")):
            return None, (
                "The loaded model artifact is invalid (missing predict / predict_proba). "
                "Please retrain using train_model.py."
            )
        return pipeline, None
    except Exception as exc:  # noqa: BLE001 - recover cleanly from corrupted pickles
        logging.getLogger(__name__).exception("Failed to load ML model: %s", exc)
        return None, (
            "The saved Machine Learning model file appears corrupted or incompatible. "
            "Please regenerate it by running 'python train_model.py'."
        )


def validate_registration(
    full_name: str, email: str, password: str, confirm_password: str
) -> list[str]:
    """Validate user registration inputs and return human-readable error messages."""
    errors: list[str] = []

    if not full_name or len(full_name) < 2:
        errors.append("Full name must be at least 2 characters long.")
    elif len(full_name) > 100:
        errors.append("Full name cannot exceed 100 characters.")

    if not email:
        errors.append("Email address is required.")
    elif len(email) > 254 or not EMAIL_REGEX.match(email):
        errors.append("Please enter a valid email address.")

    if not password:
        errors.append("Password is required.")
    else:
        if len(password) < 8:
            errors.append("Password must be at least 8 characters long.")
        if len(password) > 128:
            errors.append("Password cannot exceed 128 characters.")
        if not any(ch.isupper() for ch in password):
            errors.append("Password must include at least one uppercase letter.")
        if not any(ch.islower() for ch in password):
            errors.append("Password must include at least one lowercase letter.")
        if not any(ch.isdigit() for ch in password):
            errors.append("Password must include at least one number.")

    if password != confirm_password:
        errors.append("Passwords do not match.")

    return errors


def combine_headline_and_article(headline: str, article: str) -> str:
    """Combine optional headline and article body cleanly."""
    h = (headline or "").strip()
    a = (article or "").strip()
    if h and a:
        return f"{h}\n\n{a}"
    return h or a


def validate_news_text(raw_text: str) -> tuple[bool, str, str]:
    """
    Validate submitted news headline/article text.
    Returns (is_valid, cleaned_text, error_message).
    """
    if raw_text is None:
        return False, "", "Please enter a news headline or article before analysing."

    stripped = raw_text.strip()
    if not stripped:
        return False, "", "News text cannot be empty."

    if len(stripped) < MIN_NEWS_LENGTH:
        return (
            False,
            "",
            f"Input is too short ({len(stripped)} characters). Please enter at least "
            f"{MIN_NEWS_LENGTH} characters for meaningful analysis.",
        )

    if len(stripped) > MAX_NEWS_LENGTH:
        return (
            False,
            "",
            f"Input exceeds the maximum allowed length of {MAX_NEWS_LENGTH} characters.",
        )

    non_ws_chars = [ch for ch in stripped if not ch.isspace()]
    alpha_chars = [ch for ch in non_ws_chars if ch.isalpha()]
    if len(alpha_chars) < 10 or (non_ws_chars and len(alpha_chars) / len(non_ws_chars) < 0.40):
        return (
            False,
            "",
            "Input contains too few alphabetic characters or mostly symbols. "
            "Please enter a genuine news headline or article.",
        )

    cleaned = clean_text(stripped)
    words = WORD_REGEX.findall(cleaned)
    if len(words) < 3:
        return (
            False,
            "",
            "Please enter at least 3 meaningful words so the classifier can evaluate the text.",
        )

    return True, cleaned, ""


def login_required(view: Callable[..., Any]) -> Callable[..., Any]:
    """Protect routes requiring an authenticated user session."""

    @wraps(view)
    def wrapped_view(*args: Any, **kwargs: Any) -> Any:
        if session.get("user_id") is None:
            flash("Please log in to access that page.", "warning")
            return redirect(url_for("login", next=request.path))
        return view(*args, **kwargs)

    return wrapped_view


def utc_timestamp() -> str:
    """Return a clean UTC timestamp string for SQLite storage."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def map_category_badge(assessment_text: str) -> str:
    """Map an assessment label to green / red / yellow UI result category."""
    lowered = (assessment_text or "").lower()
    if any(
        key in lowered
        for key in (
            "likely real",
            "no manipulation evidence detected",
            "likely consistent",
        )
    ):
        return "green"
    if any(
        key in lowered
        for key in (
            "likely fake",
            "possible manipulation indicators detected",
            "potentially misleading",
        )
    ):
        return "red"
    return "yellow"


def save_analysis_record(
    *,
    analysis_type: str,
    news_text: str | None,
    image_path: str | None,
    text_prediction: str | None,
    image_assessment: str | None,
    combined_assessment: str,
    confidence: float | None,
    details_payload: dict[str, Any],
    created_at: str,
) -> int | None:
    """Persist an analysis result to SQLite if the user is logged in."""
    user_id = session.get("user_id")
    if user_id is None:
        return None

    db = get_db()
    with db:
        cursor = db.execute(
            """
            INSERT INTO analysis_history (
                user_id, analysis_type, news_text, image_path,
                text_prediction, image_assessment, combined_assessment,
                confidence, details_json, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                int(user_id),
                analysis_type,
                news_text,
                image_path,
                text_prediction,
                image_assessment,
                combined_assessment,
                confidence,
                json.dumps(details_payload),
                created_at,
            ),
        )
    return int(cursor.lastrowid)


def create_app(test_config: dict[str, Any] | None = None) -> Flask:
    """Create and configure the Flask application instance."""
    app = Flask(
        __name__,
        template_folder=str(BASE_DIR / "templates"),
        static_folder=str(BASE_DIR / "static"),
    )

    flask_env = os.environ.get("FLASK_ENV", "development").lower()
    secret_key = os.environ.get("SECRET_KEY", "")
    if not secret_key:
        if flask_env == "production" and not (test_config and test_config.get("TESTING")):
            raise RuntimeError("SECRET_KEY environment variable must be set in production.")
        secret_key = "dev-local-secret-key-change-before-production"

    db_path = resolve_project_path(os.environ.get("DATABASE_PATH", ""), DEFAULT_DB_PATH)
    model_path = resolve_project_path(os.environ.get("MODEL_PATH", ""), DEFAULT_MODEL_PATH)
    upload_dir = resolve_project_path(os.environ.get("UPLOAD_DIR", ""), DEFAULT_UPLOAD_DIR)
    provenance_path = resolve_project_path(
        os.environ.get("PROVENANCE_PATH", ""), DEFAULT_PROVENANCE_PATH
    )

    app.config.from_mapping(
        SECRET_KEY=secret_key,
        DATABASE_PATH=str(db_path),
        MODEL_PATH=str(model_path),
        UPLOAD_DIR=str(upload_dir),
        PROVENANCE_PATH=str(provenance_path),
        MAX_CONTENT_LENGTH=6 * 1024 * 1024,  # 6 MB request cap (5 MB image + text)
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE="Lax",
        SESSION_COOKIE_SECURE=(flask_env == "production"),
        WTF_CSRF_TIME_LIMIT=3600,
    )

    if test_config:
        app.config.update(test_config)

    csrf.init_app(app)
    app.teardown_appcontext(close_db)

    Path(app.config["UPLOAD_DIR"]).mkdir(parents=True, exist_ok=True)
    init_db(Path(app.config["DATABASE_PATH"]))
    ml_pipeline, ml_error = load_ml_model(Path(app.config["MODEL_PATH"]))
    app.extensions["ml_pipeline"] = ml_pipeline
    app.extensions["ml_error"] = ml_error

    @app.before_request
    def verify_active_session_user() -> None:
        user_id = session.get("user_id")
        if user_id is not None:
            db = get_db()
            row = db.execute("SELECT id FROM users WHERE id = ?", (user_id,)).fetchone()
            if row is None:
                session.clear()

    @app.context_processor
    def inject_globals() -> dict[str, Any]:
        return {
            "current_user": {
                "id": session.get("user_id"),
                "full_name": session.get("user_name"),
                "email": session.get("user_email"),
            }
            if session.get("user_id") is not None
            else None,
            "model_available": app.extensions.get("ml_pipeline") is not None,
            "disclaimer_text": DISCLAIMER_TEXT,
            "min_news_length": MIN_NEWS_LENGTH,
            "max_news_length": MAX_NEWS_LENGTH,
            "max_image_mb": MAX_IMAGE_BYTES // (1024 * 1024),
        }

    # -------------------- Public Pages --------------------

    @app.route("/", methods=["GET"])
    def index() -> str:
        return render_template("index.html")

    @app.route("/about", methods=["GET"])
    def about() -> str:
        return render_template("about.html")

    @app.route("/uploads/<filename>", methods=["GET"])
    def uploaded_file(filename: str) -> Any:
        """Serve verified image previews safely without execution risk."""
        if not SAFE_UPLOAD_NAME_REGEX.match(filename):
            abort(404)
        upload_dir_path = Path(app.config["UPLOAD_DIR"]).resolve()
        target = (upload_dir_path / filename).resolve()
        if target.parent != upload_dir_path or not target.is_file():
            abort(404)
        response = make_response(send_from_directory(upload_dir_path, filename))
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Content-Security-Policy"] = "default-src 'none'; img-src 'self'"
        return response

    # -------------------- Authentication --------------------

    @app.route("/register", methods=["GET", "POST"])
    def register() -> Any:
        if session.get("user_id") is not None:
            return redirect(url_for("dashboard"))

        form_data = {"full_name": "", "email": ""}
        if request.method == "POST":
            full_name = request.form.get("full_name", "").strip()
            email = request.form.get("email", "").strip().lower()
            password = request.form.get("password", "")
            confirm_password = request.form.get("confirm_password", "")
            form_data = {"full_name": full_name, "email": email}

            errors = validate_registration(full_name, email, password, confirm_password)
            if not errors:
                db = get_db()
                existing = db.execute(
                    "SELECT id FROM users WHERE email = ?", (email,)
                ).fetchone()
                if existing is not None:
                    errors.append("An account with this email address is already registered.")
                else:
                    password_hash = generate_password_hash(password)
                    with db:
                        db.execute(
                            """
                            INSERT INTO users (full_name, email, password_hash, created_at)
                            VALUES (?, ?, ?, ?)
                            """,
                            (full_name, email, password_hash, utc_timestamp()),
                        )
                    flash("Registration successful! Please log in with your credentials.", "success")
                    return redirect(url_for("login"))

            for err in errors:
                flash(err, "danger")

        return render_template("register.html", form_data=form_data)

    @app.route("/login", methods=["GET", "POST"])
    def login() -> Any:
        if session.get("user_id") is not None:
            return redirect(url_for("dashboard"))

        email_value = ""
        if request.method == "POST":
            email_value = request.form.get("email", "").strip().lower()
            password = request.form.get("password", "")

            if not email_value or not password:
                flash("Please enter both email and password.", "danger")
                return render_template("login.html", email=email_value)

            db = get_db()
            user = db.execute(
                "SELECT id, full_name, email, password_hash FROM users WHERE email = ?",
                (email_value,),
            ).fetchone()

            if user is None or not check_password_hash(user["password_hash"], password):
                flash("Invalid email address or password.", "danger")
                return render_template("login.html", email=email_value)

            session.clear()
            session["user_id"] = int(user["id"])
            session["user_name"] = user["full_name"]
            session["user_email"] = user["email"]
            flash(f"Welcome back, {user['full_name']}!", "success")

            next_url = request.args.get("next", "")
            if next_url.startswith("/") and not next_url.startswith("//"):
                return redirect(next_url)
            return redirect(url_for("dashboard"))

        return render_template("login.html", email=email_value)

    @app.route("/logout", methods=["GET", "POST"])
    def logout() -> Any:
        session.clear()
        flash("You have been logged out securely.", "info")
        return redirect(url_for("login"))

    # -------------------- Mode 1: Text Detection --------------------

    @app.route("/detect", methods=["GET", "POST"])
    @app.route("/predict", methods=["POST"])
    def detect() -> Any:
        model_error = app.extensions.get("ml_error")
        pipeline = app.extensions.get("ml_pipeline")

        if request.method == "GET":
            return render_template(
                "detect.html",
                headline="",
                news_text="",
                model_error=model_error,
            )

        headline = request.form.get("headline", "").strip()[:MAX_HEADLINE_LENGTH]
        article_body = request.form.get("news_text", "")
        combined_text = combine_headline_and_article(headline, article_body)

        if pipeline is None:
            flash(model_error or "Text Machine Learning model is not available.", "danger")
            return (
                render_template(
                    "detect.html",
                    headline=headline,
                    news_text=article_body,
                    model_error=model_error,
                ),
                503,
            )

        is_valid, _cleaned, validation_error = validate_news_text(combined_text)
        if not is_valid:
            flash(validation_error, "danger")
            return (
                render_template(
                    "detect.html",
                    headline=headline,
                    news_text=article_body,
                    model_error=None,
                ),
                400,
            )

        try:
            text_result = analyze_text_signal(pipeline, combined_text)
        except ValueError as val_err:
            flash(str(val_err), "warning")
            return (
                render_template(
                    "detect.html",
                    headline=headline,
                    news_text=article_body,
                    model_error=None,
                ),
                400,
            )

        created_at = utc_timestamp()
        result_payload = {
            "analysis_type": "text",
            "overall_label": text_result["prediction"],
            "overall_category": text_result["category"],
            "overall_summary": text_result["explanation"],
            "news_text": combined_text,
            "image_filename": None,
            "text_analysis": text_result,
            "image_analysis": None,
            "consistency_analysis": None,
            "confidence": text_result["confidence"],
            "analyzed_at": created_at,
        }
        record_id = save_analysis_record(
            analysis_type="text",
            news_text=combined_text,
            image_path=None,
            text_prediction=text_result["prediction"],
            image_assessment=None,
            combined_assessment=text_result["prediction"],
            confidence=text_result["confidence"],
            details_payload=result_payload,
            created_at=created_at,
        )
        result_payload["saved_to_history"] = record_id is not None
        return render_template("result.html", result=result_payload)

    # -------------------- Mode 2: Image Detection --------------------

    @app.route("/image-detect", methods=["GET", "POST"])
    def image_detect() -> Any:
        if request.method == "GET":
            return render_template("image_detect.html")

        uploaded_file_obj = request.files.get("image_file")
        ok, upload_info, err_msg = validate_and_save_image(
            uploaded_file_obj, Path(app.config["UPLOAD_DIR"])
        )
        if not ok:
            flash(err_msg, "danger")
            return render_template("image_detect.html"), 400

        image_result = analyze_image(
            upload_info["file_path"],
            provenance_path=Path(app.config["PROVENANCE_PATH"]),
        )
        created_at = utc_timestamp()
        result_payload = {
            "analysis_type": "image",
            "overall_label": image_result["assessment"],
            "overall_category": image_result["category"],
            "overall_summary": image_result["summary"],
            "news_text": None,
            "image_filename": upload_info["stored_filename"],
            "text_analysis": None,
            "image_analysis": image_result,
            "consistency_analysis": None,
            "confidence": None,
            "analyzed_at": created_at,
        }
        record_id = save_analysis_record(
            analysis_type="image",
            news_text=None,
            image_path=upload_info["stored_filename"],
            text_prediction=None,
            image_assessment=image_result["assessment"],
            combined_assessment=image_result["assessment"],
            confidence=None,
            details_payload=result_payload,
            created_at=created_at,
        )
        result_payload["saved_to_history"] = record_id is not None
        return render_template("result.html", result=result_payload)

    # -------------------- Mode 3: Combined Text + Image --------------------

    @app.route("/combined-detect", methods=["GET", "POST"])
    def combined_detect() -> Any:
        model_error = app.extensions.get("ml_error")
        pipeline = app.extensions.get("ml_pipeline")

        if request.method == "GET":
            return render_template(
                "combined_detect.html",
                headline="",
                news_text="",
                model_error=model_error,
            )

        headline = request.form.get("headline", "").strip()[:MAX_HEADLINE_LENGTH]
        article_body = request.form.get("news_text", "")
        combined_text = combine_headline_and_article(headline, article_body)

        is_valid, _cleaned, validation_error = validate_news_text(combined_text)
        if not is_valid:
            flash(validation_error, "danger")
            return (
                render_template(
                    "combined_detect.html",
                    headline=headline,
                    news_text=article_body,
                    model_error=model_error,
                ),
                400,
            )

        uploaded_file_obj = request.files.get("image_file")
        ok, upload_info, err_msg = validate_and_save_image(
            uploaded_file_obj, Path(app.config["UPLOAD_DIR"])
        )
        if not ok:
            flash(err_msg, "danger")
            return (
                render_template(
                    "combined_detect.html",
                    headline=headline,
                    news_text=article_body,
                    model_error=model_error,
                ),
                400,
            )

        try:
            multimodal = analyze_multimodal(
                pipeline=pipeline,
                news_text=combined_text,
                image_path=upload_info["file_path"],
                provenance_path=Path(app.config["PROVENANCE_PATH"]),
            )
        except ValueError as val_err:
            # Remove uploaded image if text failed vocabulary check
            Path(upload_info["file_path"]).unlink(missing_ok=True)
            flash(str(val_err), "warning")
            return (
                render_template(
                    "combined_detect.html",
                    headline=headline,
                    news_text=article_body,
                    model_error=model_error,
                ),
                400,
            )

        created_at = utc_timestamp()
        text_res = multimodal["text_analysis"]
        img_res = multimodal["image_analysis"]
        result_payload = {
            "analysis_type": "combined",
            "overall_label": multimodal["combined_assessment"],
            "overall_category": multimodal["combined_category"],
            "overall_summary": multimodal["combined_explanation"],
            "news_text": combined_text,
            "image_filename": upload_info["stored_filename"],
            "text_analysis": text_res,
            "image_analysis": img_res,
            "consistency_analysis": multimodal["consistency_analysis"],
            "confidence": text_res["confidence"],
            "analyzed_at": created_at,
        }
        record_id = save_analysis_record(
            analysis_type="combined",
            news_text=combined_text,
            image_path=upload_info["stored_filename"],
            text_prediction=text_res["prediction"],
            image_assessment=img_res["assessment"],
            combined_assessment=multimodal["combined_assessment"],
            confidence=text_res["confidence"],
            details_payload=result_payload,
            created_at=created_at,
        )
        result_payload["saved_to_history"] = record_id is not None
        return render_template("result.html", result=result_payload)

    # -------------------- User Dashboard & History --------------------

    @app.route("/dashboard", methods=["GET"])
    @login_required
    def dashboard() -> str:
        user_id = int(session["user_id"])
        db = get_db()

        stats_row = db.execute(
            """
            SELECT
                COUNT(*) AS total_analyses,
                COALESCE(SUM(CASE WHEN analysis_type = 'text' THEN 1 ELSE 0 END), 0) AS text_count,
                COALESCE(SUM(CASE WHEN analysis_type = 'image' THEN 1 ELSE 0 END), 0) AS image_count,
                COALESCE(SUM(CASE WHEN analysis_type = 'combined' THEN 1 ELSE 0 END), 0) AS combined_count,
                COALESCE(SUM(CASE WHEN combined_assessment IN (
                    'Likely Real', 'No manipulation evidence detected', 'Likely consistent'
                ) THEN 1 ELSE 0 END), 0) AS likely_real_count,
                COALESCE(SUM(CASE WHEN combined_assessment IN (
                    'Likely Fake', 'Possible manipulation indicators detected', 'Potentially misleading'
                ) THEN 1 ELSE 0 END), 0) AS misleading_count,
                COALESCE(SUM(CASE WHEN combined_assessment IN (
                    'Uncertain', 'Insufficient evidence', 'Context mismatch'
                ) THEN 1 ELSE 0 END), 0) AS uncertain_count
            FROM analysis_history
            WHERE user_id = ?
            """,
            (user_id,),
        ).fetchone()

        recent_activity = db.execute(
            """
            SELECT id, analysis_type, news_text, image_path, combined_assessment,
                   confidence, created_at
            FROM analysis_history
            WHERE user_id = ?
            ORDER BY created_at DESC, id DESC
            LIMIT 5
            """,
            (user_id,),
        ).fetchall()

        stats = {
            "total": int(stats_row["total_analyses"]),
            "text": int(stats_row["text_count"]),
            "image": int(stats_row["image_count"]),
            "combined": int(stats_row["combined_count"]),
            "likely_real": int(stats_row["likely_real_count"]),
            "misleading": int(stats_row["misleading_count"]),
            "uncertain": int(stats_row["uncertain_count"]),
        }
        return render_template(
            "dashboard.html",
            stats=stats,
            recent_activity=recent_activity,
            map_category_badge=map_category_badge,
        )

    @app.route("/history", methods=["GET"])
    @login_required
    def history() -> str:
        user_id = int(session["user_id"])
        page = request.args.get("page", 1, type=int)
        if page < 1:
            page = 1

        db = get_db()
        total_records = int(
            db.execute(
                "SELECT COUNT(*) AS cnt FROM analysis_history WHERE user_id = ?",
                (user_id,),
            ).fetchone()["cnt"]
        )

        total_pages = max(1, (total_records + HISTORY_PER_PAGE - 1) // HISTORY_PER_PAGE)
        if page > total_pages:
            page = total_pages

        offset = (page - 1) * HISTORY_PER_PAGE
        records = db.execute(
            """
            SELECT id, analysis_type, news_text, image_path, text_prediction,
                   image_assessment, combined_assessment, confidence, created_at
            FROM analysis_history
            WHERE user_id = ?
            ORDER BY created_at DESC, id DESC
            LIMIT ? OFFSET ?
            """,
            (user_id, HISTORY_PER_PAGE, offset),
        ).fetchall()

        return render_template(
            "history.html",
            records=records,
            page=page,
            total_pages=total_pages,
            total_records=total_records,
            per_page=HISTORY_PER_PAGE,
            map_category_badge=map_category_badge,
        )

    @app.route("/history/<int:record_id>", methods=["GET"])
    @login_required
    def view_history_result(record_id: int) -> str:
        user_id = int(session["user_id"])
        db = get_db()
        row = db.execute(
            """
            SELECT id, analysis_type, news_text, image_path, text_prediction,
                   image_assessment, combined_assessment, confidence, details_json, created_at
            FROM analysis_history
            WHERE id = ? AND user_id = ?
            """,
            (record_id, user_id),
        ).fetchone()
        if row is None:
            abort(404)

        result_payload: dict[str, Any] = {}
        if row["details_json"]:
            try:
                result_payload = json.loads(row["details_json"])
            except Exception:
                result_payload = {}

        if not result_payload:
            result_payload = {
                "analysis_type": row["analysis_type"],
                "overall_label": row["combined_assessment"],
                "overall_category": map_category_badge(row["combined_assessment"]),
                "overall_summary": "Saved historical assessment record.",
                "news_text": row["news_text"],
                "image_filename": row["image_path"],
                "text_analysis": (
                    {
                        "available": True,
                        "prediction": row["text_prediction"],
                        "confidence": row["confidence"],
                        "category": map_category_badge(row["text_prediction"] or ""),
                        "explanation": "Saved text prediction.",
                        "top_terms": [],
                    }
                    if row["text_prediction"]
                    else None
                ),
                "image_analysis": (
                    {
                        "assessment": row["image_assessment"],
                        "category": map_category_badge(row["image_assessment"] or ""),
                        "summary": "Saved image assessment.",
                        "checks_performed": [],
                        "findings": [],
                    }
                    if row["image_assessment"]
                    else None
                ),
                "consistency_analysis": None,
                "confidence": row["confidence"],
                "analyzed_at": row["created_at"],
            }

        result_payload["saved_to_history"] = True
        return render_template("result.html", result=result_payload)

    @app.route("/delete-history/<int:record_id>", methods=["POST"])
    @login_required
    def delete_history(record_id: int) -> Any:
        user_id = int(session["user_id"])
        db = get_db()

        row = db.execute(
            "SELECT id, image_path FROM analysis_history WHERE id = ? AND user_id = ?",
            (record_id, user_id),
        ).fetchone()
        if row is None:
            abort(404)

        image_filename = row["image_path"]
        with db:
            db.execute(
                "DELETE FROM analysis_history WHERE id = ? AND user_id = ?",
                (record_id, user_id),
            )
            if image_filename:
                still_used = db.execute(
                    "SELECT 1 FROM analysis_history WHERE image_path = ? LIMIT 1",
                    (image_filename,),
                ).fetchone()
                if still_used is None and SAFE_UPLOAD_NAME_REGEX.match(image_filename):
                    img_path = Path(app.config["UPLOAD_DIR"]).resolve() / image_filename
                    img_path.unlink(missing_ok=True)

        flash("Analysis record deleted from your history.", "success")
        next_page = request.form.get("page", 1, type=int)
        return redirect(url_for("history", page=max(1, next_page)))

    # -------------------- Error Handlers --------------------

    @app.errorhandler(CSRFError)
    def handle_csrf_error(_error: CSRFError) -> tuple[str, int]:
        flash("Your form session expired or was invalid. Please try again.", "danger")
        return (
            render_template(
                "500.html",
                error_code="400",
                error_title="Security Validation Failed",
                error_message="Security token validation failed. Please refresh and submit again.",
            ),
            400,
        )

    @app.errorhandler(404)
    def not_found(_error: Any) -> tuple[str, int]:
        return render_template("404.html"), 404

    @app.errorhandler(413)
    def payload_too_large(_error: Any) -> tuple[str, int]:
        flash("Submitted file or request exceeds the maximum allowed 6 MB limit.", "danger")
        return (
            render_template(
                "500.html",
                error_code="413",
                error_title="Upload Too Large",
                error_message="Uploaded file exceeds the maximum allowed size limit.",
            ),
            413,
        )

    @app.errorhandler(500)
    def server_error(_error: Any) -> tuple[str, int]:
        return (
            render_template(
                "500.html",
                error_code="500",
                error_title="Internal Server Error",
                error_message="An unexpected internal error occurred.",
            ),
            500,
        )

    return app


app = create_app()

if __name__ == "__main__":
    debug_mode = os.environ.get("FLASK_DEBUG", "0") == "1"
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="127.0.0.1", port=port, debug=debug_mode)
