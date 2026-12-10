"""
Comprehensive integration tests for the Multimodal Fake News Detection Flask app:
- Public pages, navigation & error pages
- Registration, login, logout, CSRF protection & user isolation
- Mode 1: Text Detection & validation boundaries
- Mode 2: Image Detection, upload security, EXIF metadata & OpenCV checks
- Mode 3: Combined Text + Image Multimodal Consistency & Context Mismatch
- Dashboard statistics, History View Result, Pagination & Record Deletion
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import io
import re
import sqlite3
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd
import pytest
from PIL import Image

from app import MAX_NEWS_LENGTH, create_app
from train_model import train_and_evaluate

CSRF_RE = re.compile(r'name="csrf_token"\s+value="([^"]+)"')


def _extract_csrf(html: str) -> str:
    match = CSRF_RE.search(html)
    assert match is not None, "CSRF token not found in HTML response"
    return match.group(1)


def _make_image_bytes(
    fmt: str = "PNG",
    size: tuple[int, int] = (120, 90),
    exif_tags: dict[int, str] | None = None,
) -> io.BytesIO:
    """Create an in-memory image with optional EXIF tags for testing."""
    img = Image.new("RGB", size, color=(40, 95, 180))
    buf = io.BytesIO()
    if fmt.upper() == "JPEG" and exif_tags:
        exif = Image.Exif()
        for tag_id, val in exif_tags.items():
            exif[tag_id] = val
        img.save(buf, format="JPEG", exif=exif.tobytes())
    else:
        img.save(buf, format=fmt.upper())
    buf.seek(0)
    return buf


def _train_temp_model(tmp_path: Path) -> Path:
    fake_rows = [
        {
            "title": f"Shocking Secret Conspiracy Hoax Number {i}",
            "text": (
                "Viral anonymous rumor exposes fabricated alien scandal clickbait "
                "claims hidden by secret elites today."
            ),
            "subject": "News",
            "date": "2020-01-01",
        }
        for i in range(10)
    ]
    true_rows = [
        {
            "title": f"Ministry Releases Economic Policy Report Number {i}",
            "text": (
                "WASHINGTON (Reuters) - Officials presented quarterly inflation data "
                "and central bank economic indicators at a press briefing."
            ),
            "subject": "worldnews",
            "date": "2020-01-01",
        }
        for i in range(10)
    ]
    fake_csv = tmp_path / "Fake.csv"
    true_csv = tmp_path / "True.csv"
    model_path = tmp_path / "fake_news_pipeline.pkl"
    report_path = tmp_path / "evaluation_report.txt"
    pd.DataFrame(fake_rows).to_csv(fake_csv, index=False)
    pd.DataFrame(true_rows).to_csv(true_csv, index=False)
    train_and_evaluate(
        fake_csv=fake_csv,
        true_csv=true_csv,
        model_path=model_path,
        report_path=report_path,
        min_df=1,
        max_df=0.95,
    )
    return model_path


@pytest.fixture()
def app_with_model(tmp_path: Path):
    db_path = tmp_path / "test.db"
    upload_dir = tmp_path / "uploads"
    model_path = _train_temp_model(tmp_path)
    app = create_app(
        {
            "TESTING": True,
            "DATABASE_PATH": str(db_path),
            "MODEL_PATH": str(model_path),
            "UPLOAD_DIR": str(upload_dir),
            "PROVENANCE_PATH": str(tmp_path / "missing_prov.json"),
            "SECRET_KEY": "test-secret-key",
        }
    )
    return app


@pytest.fixture()
def client(app_with_model):
    return app_with_model.test_client()


def _register_user(
    client,
    full_name: str = "Alice Tester",
    email: str = "alice@example.com",
    password: str = "StrongPass1",
    confirm_password: str = "StrongPass1",
):
    page = client.get("/register")
    token = _extract_csrf(page.get_data(as_text=True))
    return client.post(
        "/register",
        data={
            "csrf_token": token,
            "full_name": full_name,
            "email": email,
            "password": password,
            "confirm_password": confirm_password,
        },
        follow_redirects=True,
    )


def _login_user(
    client,
    email: str = "alice@example.com",
    password: str = "StrongPass1",
):
    page = client.get("/login")
    token = _extract_csrf(page.get_data(as_text=True))
    return client.post(
        "/login",
        data={"csrf_token": token, "email": email, "password": password},
        follow_redirects=True,
    )


# -------------------- Public Pages & CSRF --------------------


def test_public_pages_render_cleanly(client) -> None:
    for route in ["/", "/detect", "/image-detect", "/combined-detect", "/about", "/login", "/register"]:
        resp = client.get(route)
        assert resp.status_code == 200

    home_html = client.get("/").get_data(as_text=True)
    assert "Verify News with the Power of AI" in home_html
    assert "Analyse News" in home_html
    assert "Upload Image" in home_html

    about_html = client.get("/about").get_data(as_text=True)
    assert "Computer Vision" in about_html
    assert "Multimodal" in about_html

    assert client.get("/non-existent-route").status_code == 404


def test_csrf_blocks_unauthenticated_posts(client) -> None:
    assert client.post("/detect", data={"news_text": "Reuters quarterly report released."}).status_code == 400
    assert client.post("/image-detect", data={}).status_code == 400
    assert client.post("/combined-detect", data={}).status_code == 400


# -------------------- Registration & Auth --------------------


def test_registration_login_logout_and_guards(client, app_with_model) -> None:
    assert client.get("/dashboard", follow_redirects=False).status_code == 302
    assert client.get("/history", follow_redirects=False).status_code == 302

    assert b"valid email" in _register_user(client, email="bad-email").data
    assert b"at least 8 characters" in _register_user(client, password="123", confirm_password="123").data
    assert b"Passwords do not match" in _register_user(client, confirm_password="OtherPass1").data

    r_ok = _register_user(client)
    assert b"Registration successful" in r_ok.data

    with sqlite3.connect(app_with_model.config["DATABASE_PATH"]) as conn:
        row = conn.execute("SELECT password_hash FROM users WHERE email = ?", ("alice@example.com",)).fetchone()
    assert row is not None and row[0] != "StrongPass1"

    assert b"already registered" in _register_user(client).data
    assert b"Invalid email address or password" in _login_user(client, password="Wrong1234").data
    assert b"Welcome, Alice Tester" in _login_user(client).data

    assert "/dashboard" in client.get("/login", follow_redirects=False).headers["Location"]
    assert b"logged out securely" in client.get("/logout", follow_redirects=True).data


# -------------------- Mode 1: Text Detection --------------------


def test_text_detection_validation_and_prediction(client) -> None:
    token = _extract_csrf(client.get("/detect").get_data(as_text=True))

    assert client.post("/detect", data={"csrf_token": token, "news_text": "   "}).status_code == 400
    assert client.post("/detect", data={"csrf_token": token, "news_text": "Too short"}).status_code == 400
    assert client.post("/detect", data={"csrf_token": token, "news_text": "1234567890 !@#$%^&*()_+"}).status_code == 400

    at_limit = ("Reuters quarterly report economic growth " * 400)[:MAX_NEWS_LENGTH]
    assert client.post("/detect", data={"csrf_token": token, "news_text": at_limit}).status_code == 200
    assert client.post("/detect", data={"csrf_token": token, "news_text": "word " * (MAX_NEWS_LENGTH // 4)}).status_code == 400

    r_real = client.post(
        "/detect",
        data={
            "csrf_token": token,
            "headline": "Economic Policy Update",
            "news_text": "WASHINGTON (Reuters) - Officials presented quarterly inflation data and central bank economic indicators.",
        },
    )
    assert r_real.status_code == 200
    assert b"Likely Real" in r_real.data

    r_fake = client.post(
        "/detect",
        data={
            "csrf_token": token,
            "news_text": "Shocking secret viral rumor exposes fabricated alien scandal clickbait claims hidden by elites.",
        },
    )
    assert r_fake.status_code == 200
    assert b"Likely Fake" in r_fake.data


def test_missing_model_graceful_handling(tmp_path: Path) -> None:
    missing_app = create_app(
        {
            "TESTING": True,
            "DATABASE_PATH": str(tmp_path / "m.db"),
            "MODEL_PATH": str(tmp_path / "missing.pkl"),
            "UPLOAD_DIR": str(tmp_path / "uploads"),
            "SECRET_KEY": "test",
        }
    )
    c = missing_app.test_client()
    detect_page = c.get("/detect")
    assert b"Model Setup Required" in detect_page.data
    token = _extract_csrf(detect_page.get_data(as_text=True))
    assert (
        c.post(
            "/detect",
            data={"csrf_token": token, "news_text": "WASHINGTON (Reuters) - Economic policy briefing today."},
        ).status_code
        == 503
    )


# -------------------- Mode 2: Image Detection & Upload Security --------------------


def test_image_upload_security_rejects_malicious_and_invalid_files(client) -> None:
    token = _extract_csrf(client.get("/image-detect").get_data(as_text=True))

    # Disguised HTML/script file with .jpg extension
    r_fake_ext = client.post(
        "/image-detect",
        data={"csrf_token": token, "image_file": (io.BytesIO(b"<script>alert(1)</script>"), "evil.jpg")},
        content_type="multipart/form-data",
    )
    assert r_fake_ext.status_code == 400
    assert b"could not be decoded" in r_fake_ext.data

    # Unsupported extension (.svg)
    r_svg = client.post(
        "/image-detect",
        data={"csrf_token": token, "image_file": (io.BytesIO(b"<svg></svg>"), "vector.svg")},
        content_type="multipart/form-data",
    )
    assert r_svg.status_code == 400
    assert b"Unsupported file extension" in r_svg.data

    # Too small (< 32x32)
    r_tiny = client.post(
        "/image-detect",
        data={"csrf_token": token, "image_file": (_make_image_bytes("PNG", size=(16, 16)), "tiny.png")},
        content_type="multipart/form-data",
    )
    assert r_tiny.status_code == 400
    assert b"too small" in r_tiny.data

    # Traversal filename is sanitized/randomized, unsafe /uploads route blocked
    assert client.get("/uploads/../app.py").status_code == 404
    assert client.get("/uploads/not-a-uuid.png").status_code == 404


def test_image_analysis_outcomes_honest_metadata_reporting(client, app_with_model) -> None:
    token = _extract_csrf(client.get("/image-detect").get_data(as_text=True))

    # Stripped PNG without EXIF -> Insufficient evidence (never fake or automatically authentic)
    r_png = client.post(
        "/image-detect",
        data={"csrf_token": token, "image_file": (_make_image_bytes("PNG"), "../../stripped.png")},
        content_type="multipart/form-data",
    )
    assert r_png.status_code == 200
    assert b"Insufficient evidence" in r_png.data
    assert b"missing EXIF does not prove manipulation" in r_png.data

    # Confirm randomized UUID filename was stored strictly inside UPLOAD_DIR
    upload_files = list(Path(app_with_model.config["UPLOAD_DIR"]).glob("*"))
    assert any(re.match(r"^[a-f0-9]{32}\.png$", p.name) for p in upload_files)
    stored_name = [p.name for p in upload_files if p.name.endswith(".png")][0]
    preview_resp = client.get(f"/uploads/{stored_name}")
    assert preview_resp.status_code == 200
    assert preview_resp.headers.get("X-Content-Type-Options") == "nosniff"

    # JPEG with Photoshop Software tag (0x0131) -> Possible manipulation indicators detected
    r_ps = client.post(
        "/image-detect",
        data={
            "csrf_token": token,
            "image_file": (_make_image_bytes("JPEG", exif_tags={0x0131: "Adobe Photoshop CC"}), "edited.jpg"),
        },
        content_type="multipart/form-data",
    )
    assert r_ps.status_code == 200
    assert b"Possible manipulation indicators detected" in r_ps.data

    # JPEG with Camera Make (0x010F) & DateTimeOriginal (0x9003) -> No manipulation evidence detected
    r_cam = client.post(
        "/image-detect",
        data={
            "csrf_token": token,
            "image_file": (
                _make_image_bytes("JPEG", exif_tags={0x010F: "Canon", 0x9003: "2026:12:01 10:00:00"}),
                "camera.jpg",
            ),
        },
        content_type="multipart/form-data",
    )
    assert r_cam.status_code == 200
    assert b"No manipulation evidence detected" in r_cam.data


# -------------------- Mode 3: Combined Multimodal & Context Mismatch --------------------


def test_combined_multimodal_consistency_and_mismatch(client) -> None:
    token = _extract_csrf(client.get("/combined-detect").get_data(as_text=True))

    # 1. Real text + clean camera JPEG matching year -> Likely consistent
    r_consistent = client.post(
        "/combined-detect",
        data={
            "csrf_token": token,
            "headline": "Central Bank 2026 Report",
            "news_text": "WASHINGTON (Reuters) - Officials released 2026 quarterly inflation data and central bank economic indicators.",
            "image_file": (
                _make_image_bytes("JPEG", exif_tags={0x010F: "Nikon", 0x9003: "2026:11:15 09:30:00"}),
                "press.jpg",
            ),
        },
        content_type="multipart/form-data",
    )
    assert r_consistent.status_code == 200
    assert b"Likely consistent" in r_consistent.data

    # 2. Real text mentioning 2026 + old 2016 image capture date -> Context mismatch (Yellow, NOT Fake!)
    r_mismatch = client.post(
        "/combined-detect",
        data={
            "csrf_token": token,
            "news_text": "WASHINGTON (Reuters) - Officials released 2026 quarterly inflation data and central bank economic indicators.",
            "image_file": (
                _make_image_bytes("JPEG", exif_tags={0x010F: "Canon", 0x9003: "2016:04:10 14:20:00"}),
                "old_photo.jpg",
            ),
        },
        content_type="multipart/form-data",
    )
    assert r_mismatch.status_code == 200
    assert b"Context mismatch" in r_mismatch.data
    assert b"Possible context mismatch detected." in r_mismatch.data

    # 3. Fake text + image -> Potentially misleading
    r_misleading = client.post(
        "/combined-detect",
        data={
            "csrf_token": token,
            "news_text": "Shocking secret viral rumor exposes fabricated alien scandal clickbait claims hidden by elites.",
            "image_file": (_make_image_bytes("PNG"), "rumor.png"),
        },
        content_type="multipart/form-data",
    )
    assert r_misleading.status_code == 200
    assert b"Potentially misleading" in r_misleading.data


# -------------------- Dashboard, History View & Isolation --------------------


def test_dashboard_history_view_and_user_isolation(app_with_model) -> None:
    client_a = app_with_model.test_client()
    client_b = app_with_model.test_client()

    _register_user(client_a, full_name="Alice", email="alice@example.com")
    _login_user(client_a, email="alice@example.com")

    token_a = _extract_csrf(client_a.get("/detect").get_data(as_text=True))
    # Run 1 text, 1 image, 1 combined analysis
    client_a.post(
        "/detect",
        data={
            "csrf_token": token_a,
            "news_text": "WASHINGTON (Reuters) - Officials released quarterly inflation data and central bank economic indicators.",
        },
    )
    client_a.post(
        "/image-detect",
        data={"csrf_token": token_a, "image_file": (_make_image_bytes("PNG"), "photo.png")},
        content_type="multipart/form-data",
    )
    client_a.post(
        "/combined-detect",
        data={
            "csrf_token": token_a,
            "news_text": "Shocking secret viral rumor exposes fabricated alien scandal clickbait claims hidden by elites.",
            "image_file": (_make_image_bytes("PNG"), "combo.png"),
        },
        content_type="multipart/form-data",
    )

    dash_html = client_a.get("/dashboard").get_data(as_text=True)
    assert "Total Analyses" in dash_html
    assert '<div class="stat-number">3</div>' in dash_html

    with sqlite3.connect(app_with_model.config["DATABASE_PATH"]) as conn:
        record_id, img_file = conn.execute(
            "SELECT id, image_path FROM analysis_history WHERE analysis_type = 'image' LIMIT 1"
        ).fetchone()

    # Alice can view her saved result
    view_ok = client_a.get(f"/history/{record_id}")
    assert view_ok.status_code == 200
    assert b"Image Technical" in view_ok.data

    # Bob cannot view or delete Alice's record
    _register_user(client_b, full_name="Bob", email="bob@example.com")
    _login_user(client_b, email="bob@example.com")
    assert client_b.get(f"/history/{record_id}").status_code == 404
    token_b = _extract_csrf(client_b.get("/detect").get_data(as_text=True))
    assert client_b.post(f"/delete-history/{record_id}", data={"csrf_token": token_b}).status_code == 404

    # Alice deletes her image record and its uploaded file is cleaned up
    hist_token = _extract_csrf(client_a.get("/history").get_data(as_text=True))
    del_resp = client_a.post(
        f"/delete-history/{record_id}",
        data={"csrf_token": hist_token, "page": "1"},
        follow_redirects=True,
    )
    assert del_resp.status_code == 200
    assert b"Analysis record deleted" in del_resp.data
    assert not (Path(app_with_model.config["UPLOAD_DIR"]) / img_file).exists()
