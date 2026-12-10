# 15-Slide Presentation Deck, Speech Scripts & Live Demo Guide
## AI-Based Fake News Detection System Using Machine Learning

---

## Part A: 15-Slide Presentation Outline

### Slide 1: Title Slide
- **Title:** AI-Based Fake News Detection System Using Machine Learning
- **Subtitle:** Intelligent Text Classification with TF-IDF, Logistic Regression, Flask & SQLite
- **Presenter:** `[Student Name]` | B.tech-IT Final Year Project | `[College Name]`

### Slide 2: Abstract & Motivation
- Rapid spread of misleading headlines on social media impacts civic trust and awareness.
- Manual fact-checking cannot review every viral article in real time.
- Goal: Build an educational web tool that analyses news text patterns using Machine Learning.

### Slide 3: Problem Statement
- Readers lack accessible tools to inspect stylistic patterns in news articles.
- Standalone ML notebooks lack web UIs, input validation, authentication, and history tracking.
- Many naive classifiers mislead users by claiming "100% factual truth."

### Slide 4: Project Objectives
- Preprocess and deduplicate labelled news data (`Fake.csv`, `True.csv`) without data leakage.
- Train and evaluate a TF-IDF + Logistic Regression pipeline.
- Build a modern, responsive Flask + SQLite web app with user accounts and history management.
- Present honest disclaimers and confidence scores.

### Slide 5: Existing vs. Proposed System
- **Existing:** Manual checks, CLI/notebook scripts, no user history, weak validation.
- **Proposed:** Full-stack SaaS-style web app with pre-loaded pipeline, input validation, CSRF protection, dashboard stats, and SQLite history.

### Slide 6: Technology Stack
- **Frontend:** HTML5, CSS3, Vanilla JavaScript, Lucide Icons
- **Backend:** Python, Flask, Flask-WTF (CSRF), Werkzeug Security
- **ML Engine:** Scikit-learn (`TfidfVectorizer`, `LogisticRegression`, `Pipeline`), Pandas, NumPy, Joblib
- **Database:** SQLite (`database.db`)

### Slide 7: System Architecture
- Browser interacts with Flask routes over HTTP + CSRF tokens.
- Flask loads `fake_news_pipeline.pkl` once at startup and queries `database/database.db`.
- `train_model.py` runs offline on Kaggle CSVs and outputs the `.pkl` model + `evaluation_report.txt`.

### Slide 8: Dataset & Preprocessing
- Source: Kaggle Fake and Real News Dataset (`Fake.csv` = `0`, `True.csv` = `1`).
- Steps: Combine `title` + `text`, lowercase, strip URLs/HTML/symbols (`clean_text`), remove empty & duplicate rows.
- Stratified 80/20 train/test split (`random_state=42`) prevents data leakage.

### Slide 9: How TF-IDF + Logistic Regression Works
- **TF-IDF:** Converts words and bigrams (`1–2` words) into numerical importance scores while ignoring common stop words.
- **Logistic Regression:** Learns feature weights and applies the sigmoid function to output class probabilities for `REAL NEWS` vs. `FAKE NEWS`.

### Slide 10: Model Evaluation & Honest Limitations
- Evaluation metrics saved in `evaluation_report.txt`: Accuracy, Precision, Recall, F1-score, Confusion Matrix.
- Honest limitation highlighted: Model detects historical textual patterns (and dataset source styles like `(Reuters)`), not live real-world fact verification.

### Slide 11: Database Design (SQLite)
- `users`: `id`, `full_name`, `email` (UNIQUE), `password_hash`, `created_at`.
- `prediction_history`: `id`, `user_id` (FK with `ON DELETE CASCADE`), `news_text`, `prediction`, `confidence`, `created_at`.
- Indexed by `(user_id, created_at DESC)` for fast dashboard loading.

### Slide 12: Security & Input Validation
- Salted password hashing via `werkzeug.security` (never plain text).
- CSRF protection on every POST form (`Flask-WTF`).
- Parameterized SQL queries (`?` placeholders) prevent SQL injection.
- Input validation blocks empty text, short gibberish, pure symbols, and out-of-vocabulary noise.

### Slide 13: User Interface & Key Pages
- Home Landing Page, News Detection Form, Prediction Result Card, Registration/Login, Personal Dashboard, Paginated History, and About Page.
- Responsive design across mobile, tablet, and desktop screens.

### Slide 14: Testing & Verification
- 14 automated Pytest tests (`tests/test_model.py` & `tests/test_app.py`) verifying auth, validation, CSRF, missing/corrupted model recovery, dashboard stats, and user isolation.
- Live Flask server verified across all pages and static assets.

### Slide 15: Conclusion & Future Enhancements
- Delivered a complete, secure, maintainable B.tech-IT final-year ML web application.
- Future scope: Transformer models (DistilBERT), n-gram explainability highlights, and multi-source modern datasets.
- **Thank You — Questions?**

---

## Part B: 2-Minute Project Introduction Script

> "Good morning/afternoon respected examiners. Today I am presenting my B.tech-IT final-year project titled **AI-Based Fake News Detection System Using Machine Learning**.
>
> With misleading news spreading rapidly online, readers need quick educational tools to evaluate news text. Instead of building just a Jupyter notebook script, I built a complete, full-stack Flask web application powered by **Scikit-learn** and **SQLite**.
>
> Under the hood, the system uses **Natural Language Processing** to clean news headlines and articles, **TF-IDF Vectorization** to convert text into weighted word and phrase features, and **Logistic Regression** to classify whether the text pattern resembles **REAL NEWS** or **FAKE NEWS**, along with a probability confidence score.
>
> Users can test articles directly on the Detect News page, or register and log in to access a personal dashboard showing database-backed statistics and a paginated history table where they can review or delete past analyses. Security best practices like hashed passwords, CSRF tokens, and parameterized SQL queries are built in throughout. Thank you."

---

## Part C: 5-Minute Detailed Explanation Script

> "Let me walk you through the architecture and workflow of the system in detail:
>
> 1. **Machine Learning Pipeline (`train_model.py`):** First, `train_model.py` checks for `Fake.csv` and `True.csv` from the Kaggle Fake and Real News dataset. It combines `title` and `text`, labels Fake as `0` and Real as `1`, cleans URLs, HTML tags, and punctuation via `clean_text()`, and removes empty and duplicate rows so no duplicate text leaks across train and test sets. Then it applies a stratified 80/20 split, fits a `TfidfVectorizer` (unigrams and bigrams, max 50,000 features) and balanced `LogisticRegression` exclusively on the training set, evaluates Accuracy, Precision, Recall, F1-score, and the Confusion Matrix on the test set, and saves `fake_news_pipeline.pkl` and `evaluation_report.txt`.
>
> 2. **Flask Backend (`app.py`):** When Flask starts, it automatically initializes the SQLite database (`database.db`) and loads the saved `.pkl` pipeline once into memory—so requests never retrain the model. If the model file is missing or corrupted, the app displays a clear setup alert instead of crashing.
>
> 3. **Validation & Prediction:** When a user submits text on `/detect`, `validate_news_text()` enforces a 20–15,000 character range, checks alphabetic ratio and word count, and rejects out-of-vocabulary gibberish. Then `predict_news()` runs `predict_proba()` and renders `result.html` with a green or red card, confidence bar, timestamp, and an educational disclaimer noting that ML identifies text patterns rather than verifying live facts.
>
> 4. **Authentication, Dashboard & History:** Users register with validated emails and strong passwords hashed via `Werkzeug`. Logged-in users have their predictions saved into `prediction_history` linked by foreign key to `users`. The `/dashboard` queries SQLite for real-time total, real, and fake counts, while `/history` provides paginated viewing and user-isolated deletion verified with `WHERE id = ? AND user_id = ?`.
>
> 5. **Automated Testing:** Finally, all workflows—including CSRF protection, validation edge cases, user isolation, and missing-model errors—are verified by 14 automated Pytest tests."

---

## Part D: Live Demonstration Script (Step-by-Step for Evaluators)

1. **Show Home Page (`/`):** Point out the clean SaaS layout, navigation bar, and "How It Works" section.
2. **Show About Page (`/about`):** Highlight the explanation of TF-IDF, Logistic Regression, and project limitations.
3. **Demonstrate Registration (`/register`):** Show validation (e.g., weak password or mismatch error), then create a fresh demo account.
4. **Demonstrate Login (`/login`):** Log in and land on `/dashboard` showing `0` Total Analyses initially.
5. **Demonstrate Input Validation (`/detect`):** Try submitting empty text or a 5-character string to show validation guards; then click **Sample 1** or paste a real article and click **Analyse News**.
6. **Show Result Page (`/predict`):** Point out the `REAL NEWS` / `FAKE NEWS` badge, confidence percentage bar, UTC date, and educational disclaimer.
7. **Repeat with Sample 2 (or fake article):** Show the opposite classification.
8. **Show Dashboard (`/dashboard`):** Refresh and prove Total, Real, and Fake counters updated directly from SQLite.
9. **Show History (`/history`):** Point out the serial number, confidence, and click **Delete** on one record to show history management.
10. **Run Tests in Terminal (`pytest -v`):** Show all 14 automated tests passing cleanly.
