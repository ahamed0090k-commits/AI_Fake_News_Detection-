# Multimodal AI-Based Fake News Detection System (VeriNews AI)

An educational, full-stack **Multimodal AI Web Application** built with **Python**, **Flask**, **Scikit-learn (TF-IDF + Logistic Regression)**, **Pillow**, **OpenCV**, and **SQLite**. It supports **three analysis modes**—Text-Based Detection, Image Technical & Metadata Analysis, and Combined Text + Image Multimodal Verification—alongside secure user accounts, a real-time analytics dashboard, and isolated analysis history management.

> **Educational Disclaimer:** This assessment is generated for educational analysis using Machine Learning text patterns and technical image inspection. It **does not independently verify whether a real-world event occurred**, and missing EXIF metadata does not prove image manipulation. Always consult trusted primary sources before sharing news.

---

## Table of Contents
1. [Project Overview](#1-project-overview)
2. [Three Analysis Modes](#2-three-analysis-modes)
3. [Technology Stack](#3-technology-stack)
4. [System Requirements](#4-system-requirements)
5. [Project Folder Structure](#5-project-folder-structure)
6. [Installation & Virtual Environment Setup](#6-installation--virtual-environment-setup)
7. [Dependency Installation](#7-dependency-installation)
8. [Dataset Download Instructions](#8-dataset-download-instructions)
9. [Model Training & Evaluation](#9-model-training--evaluation)
10. [Database Setup](#10-database-setup)
11. [Running the Application](#11-running-the-application)
12. [Testing Instructions](#12-testing-instructions)
13. [Deployment Guide](#13-deployment-guide)
14. [Academic Documentation](#14-academic-documentation)
15. [Project Limitations](#15-project-limitations)

---

## 1. Project Overview

Misleading news frequently combines clickbait writing with out-of-context or edited images. This B.tech(IT) final-year academic project demonstrates a complete, responsible AI verification workflow:

- **NLP Text Pipeline (`train_model.py` + `multimodal_analyzer.py`)**: Cleans text consistently, extracts weighted TF-IDF unigrams and bigrams, and classifies articles with Logistic Regression (`Likely Real`, `Likely Fake`, or `Uncertain` when confidence is below `62%`).
- **Computer Vision & Metadata Analyzer (`image_analyzer.py`)**: Validates uploaded images strictly by decoding actual bytes via Pillow & OpenCV, inspects dimensions, EXIF/PNG metadata, editing software markers, SHA-256 & perceptual `dHash`, OpenCV sharpness/contrast, and exploratory JPEG Error Level Analysis (ELA) without inventing fake authenticity scores.
- **Combined Multimodal Engine (`multimodal_analyzer.py`)**: Keeps text, image, and metadata/date consistency results visible separately instead of blindly averaging unrelated model scores, and flags `"Possible context mismatch detected."` when embedded image dates or captions conflict with the text.

---

## 2. Three Analysis Modes

### Mode 1: Text-Based News Detection (`/detect`)
- Supports optional **News Headline** + **Full Article / Social Post** (`20`–`15,000` characters).
- Outputs **Likely Real** (Green), **Likely Fake** (Red), or **Uncertain** (Yellow) with model confidence, notable TF-IDF terms, and disclaimer.

### Mode 2: Image-Based News Detection (`/image-detect`)
- Drag-and-drop & Browse uploader with live preview, Remove button, upload progress bar, and strict `JPG`, `JPEG`, `PNG`, `WEBP` validation (max `5 MB`).
- Inspects file validity, dimensions, EXIF camera/software tags, SHA-256 & perceptual dHash, OpenCV metrics, and local provenance registry (if configured).
- Outputs one of: **No manipulation evidence detected**, **Possible manipulation indicators detected**, **Insufficient evidence**, or **Uncertain**.

### Mode 3: Combined Text + Image Detection (`/combined-detect`)
- Analyses both submitted text and uploaded image, checks embedded caption/date semantic consistency, and reports one of:
  - **Likely consistent** (Green)
  - **Potentially misleading** (Red)
  - **Context mismatch** (Yellow — flags `"Possible context mismatch detected."` without falsely calling unrelated media fake)
  - **Insufficient evidence** (Yellow)

---

## 3. Technology Stack

| Layer | Technology |
| --- | --- |
| **Frontend** | HTML5, CSS3, Vanilla JavaScript, Lucide Icons |
| **Backend** | Python, Flask, Flask-WTF (CSRF), Werkzeug Security, python-dotenv |
| **Text ML** | Scikit-learn (`TfidfVectorizer`, `LogisticRegression`, `Pipeline`), Pandas, NumPy, Joblib |
| **Image Processing** | Pillow (`PIL`), OpenCV (`opencv-python-headless`), NumPy |
| **Database** | SQLite (`database/database.db`) |
| **Testing & Server** | Pytest, Gunicorn |

---

## 4. System Requirements

- **OS:** Windows 10/11, macOS, or Linux
- **Python:** Python 3.10+ (verified on Python 3.14.7)
- **RAM:** Minimum 4 GB (8 GB recommended for full Kaggle dataset training)
- **Disk Space:** ~600 MB free

---

## 5. Project Folder Structure

```text
AI_Fake_News_Detection/
├── app.py                     # Flask backend, auth, security, routes & SQLite helpers
├── train_model.py             # Dataset loader, cleaning, TF-IDF + Logistic Regression trainer
├── image_analyzer.py          # Secure upload validation, EXIF/metadata, OpenCV & hash checks
├── multimodal_analyzer.py     # Text uncertainty handling & text-image consistency fusion
├── requirements.txt           # Project dependencies
├── Procfile                   # Gunicorn production entrypoint
├── .env.example               # Sample environment configuration
├── .gitignore                 # Excludes .venv, .env, *.db, *.pkl, dataset CSVs, uploads
├── README.md                  # Complete documentation & instructions
├── dataset/                   # Place Kaggle Fake.csv and True.csv here
├── model/                     # Saved fake_news_pipeline.pkl and evaluation_report.txt
├── uploads/                   # Verified user-uploaded images stored with randomized UUIDs
├── database/                  # Auto-created SQLite database (database.db)
├── templates/
│   ├── base.html
│   ├── index.html
│   ├── dashboard.html
│   ├── detect.html
│   ├── image_detect.html
│   ├── combined_detect.html
│   ├── result.html
│   ├── login.html
│   ├── register.html
│   ├── history.html
│   ├── about.html
│   ├── 404.html
│   └── 500.html
├── static/
│   ├── css/style.css
│   ├── js/script.js
│   └── images/logo.png
├── tests/
│   ├── test_app.py
│   └── test_model.py
└── docs/
    ├── FINAL_YEAR_PROJECT_REPORT.md
    ├── PRESENTATION_SLIDES.md
    └── VIVA_QUESTIONS_AND_ANSWERS.md
```

---

## 6. Installation & Virtual Environment Setup

1. Open a terminal inside the project directory:
   ```bash
   cd AI_Fake_News_Detection
   ```
2. Create and activate a virtual environment:
   - **Windows (PowerShell):**
     ```powershell
     python -m venv .venv
     .venv\Scripts\activate
     ```
   - **macOS / Linux:**
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```
3. Copy `.env.example` to `.env` and set a strong `SECRET_KEY`:
   ```powershell
   Copy-Item .env.example .env
   ```

---

## 7. Dependency Installation

```bash
pip install -r requirements.txt
```

> **Windows Note:** `app.py`, `train_model.py`, `image_analyzer.py`, `multimodal_analyzer.py`, and the tests automatically set `OPENBLAS_NUM_THREADS=1` before importing NumPy/Scikit-learn to prevent OpenBLAS multi-thread memory errors on Windows.

---

## 8. Dataset Download Instructions

Download the public **Fake and Real News Dataset** from Kaggle:
1. Visit: https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset
2. Download and extract `archive.zip`.
3. Place `Fake.csv` and `True.csv` inside `dataset/`:
   ```text
   AI_Fake_News_Detection/dataset/Fake.csv
   AI_Fake_News_Detection/dataset/True.csv
   ```

---

## 9. Model Training & Evaluation

Run the training script once `Fake.csv` and `True.csv` are placed in `dataset/`:

```bash
python train_model.py
```

This creates:
- `model/fake_news_pipeline.pkl` — fitted `TfidfVectorizer` + `LogisticRegression` pipeline
- `model/evaluation_report.txt` — dataset inspection stats, Accuracy, Precision, Recall, F1-score, Confusion Matrix, Classification Report, and honest source-bias notes

---

## 10. Database Setup

SQLite initializes automatically at startup (`database/database.db`) with foreign keys enabled and two tables:
- `users`: `id`, `full_name`, `email`, `password_hash`, `created_at`
- `analysis_history`: `id`, `user_id`, `analysis_type`, `news_text`, `image_path`, `text_prediction`, `image_assessment`, `combined_assessment`, `confidence`, `details_json`, `created_at`

---

## 11. Running the Application

```bash
python app.py
```

Visit `http://127.0.0.1:5000` in your browser.

---

## 12. Testing Instructions

Run the complete automated test suite:

```bash
pytest -v
```

The **15 automated tests** cover:
- Text preprocessing, dataset inspection/deduplication, pipeline export & missing/corrupted model recovery
- Registration validation, password hashing, login/logout, CSRF protection & unauthorized redirects
- Text detection boundaries (`20`–`15,000` chars), symbols/gibberish rejection, and `Likely Real` / `Likely Fake` inference
- Image upload security (disguised script bytes, unsupported extensions, tiny images, traversal blocking, UUID storage, `nosniff` headers)
- Image EXIF assessment calibration (no EXIF -> `Insufficient evidence`, Photoshop tag -> `Possible manipulation indicators detected`, Camera EXIF -> `No manipulation evidence detected`)
- Combined multimodal consistency & EXIF date context mismatch (`Possible context mismatch detected.`)
- Dashboard database counts, History View Result, record deletion + file cleanup, and user isolation

---

## 13. Deployment Guide

1. Set environment variables in your host (Render / Railway / PythonAnywhere):
   - `FLASK_ENV=production`
   - `FLASK_DEBUG=0`
   - `SECRET_KEY=<long-random-secret>`
   - `DATABASE_PATH=/var/data/database.db` *(use a mounted persistent disk so SQLite data and `UPLOAD_DIR=/var/data/uploads` persist across restarts)*
2. Ensure `model/fake_news_pipeline.pkl` is available on the server.
3. Start command (configured in `Procfile`):
   ```bash
   gunicorn app:app --bind 0.0.0.0:$PORT
   ```

---

## 14. Academic Documentation

- [Final-Year Project Report](docs/FINAL_YEAR_PROJECT_REPORT.md)
- [15-Slide Presentation & Live Demo Script](docs/PRESENTATION_SLIDES.md)
- [30 Viva Questions & Answers](docs/VIVA_QUESTIONS_AND_ANSWERS.md)

---

## 15. Project Limitations

1. **Not Live Fact-Checking:** Does not verify breaking events against external news feeds or knowledge bases.
2. **Historical Text Bias:** Text classifier is trained on 2016–2017 Kaggle articles and can reflect source markers like `(Reuters)`.
3. **No Pretrained Tampering Model:** Without a labelled image-manipulation dataset, image analysis provides technical file, metadata, hash, and OpenCV signal checks only.
4. **No Heavy Vision-Language Model Bundled:** Without an external caption/CLIP model or embedded metadata description, visual-to-text matching reports `Insufficient semantic evidence` honestly rather than guessing.
