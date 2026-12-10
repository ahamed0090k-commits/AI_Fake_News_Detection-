# FINAL-YEAR ACADEMIC PROJECT REPORT
## MULTIMODAL AI-BASED FAKE NEWS DETECTION SYSTEM USING TEXT AND IMAGE ANALYSIS

---

## 1. Title Page

**Project Title:** Multimodal AI-Based Fake News Detection System Using Text and Image Analysis (VeriNews AI)  
**Degree:** B.tech Information Technology — Final Year Project  
**Submitted By:** `[Student Name]` (`[Roll Number / University Seat Number]`)  
**Department:** Department of Computer Applications  
**Institution:** `[College / University Name]`  
**Academic Year:** `[2026–2027]`  
**Guided By:** `[Faculty Guide Name, Designation]`

---

## 2. Certificate Template

> **CERTIFICATE**
>
> This is to certify that the project report entitled **"AI-Based Fake News Detection System Using Machine Learning"** submitted by **`[Student Name]`** (`[Roll Number]`) in partial fulfillment of the requirements for the award of the degree of **B.tech Information Technology** is a bonafide record of project work carried out under my supervision and guidance during the academic year `[2026–2027]`.
>
> **Project Guide:** `[Guide Name]` | **Head of Department:** `[HOD Name]`  
> **External Examiner:** `______________________` | **Date:** `______________________`

---

## 3. Declaration Template

> **DECLARATION**
>
> I hereby declare that the project work entitled **"AI-Based Fake News Detection System Using Machine Learning"** submitted to `[College / University Name]` is an original work carried out by me under the guidance of `[Guide Name]`. The matter embodied in this report has not been submitted earlier for the award of any other degree or diploma.
>
> **Signature:** `______________________`  
> **Name:** `[Student Name]` | **Roll No.:** `[Roll Number]` | **Date:** `______________________`

---

## 4. Acknowledgement

I express my sincere gratitude to `[Guide Name]` for continuous guidance, technical feedback, and encouragement throughout this project. I also thank the Head of the Department of Computer Applications, faculty members, laboratory staff, and peers for their support during development and testing.

---

## 5. Abstract

Rapid dissemination of fabricated and misleading news across digital platforms poses serious challenges to public trust and media literacy. This project presents the **AI-Based Fake News Detection System**, an educational, full-stack web application built using **Python**, **Flask**, **Scikit-learn**, and **SQLite**. The system applies Natural Language Processing (NLP) text normalization, **Term Frequency–Inverse Document Frequency (TF-IDF)** feature extraction, and **Logistic Regression** classification trained on a stratified split of labelled real and fake news articles (`Fake.csv` and `True.csv`). Users can submit headlines or complete articles, inspect model predictions (`REAL NEWS` or `FAKE NEWS`) alongside probability confidence scores and clear disclaimers, register secure accounts, view database-backed dashboard analytics, and manage personal prediction history.

---

## 6. Table of Contents

1. Title Page
2. Certificate
3. Declaration
4. Acknowledgement
5. Abstract
6. Table of Contents
7. Introduction
8. Problem Statement
9. Objectives
10. Existing System
11. Disadvantages of Existing System
12. Proposed System
13. Advantages of Proposed System
14. Hardware Requirements
15. Software Requirements
16. System Architecture
17. Data Flow Diagram (DFD)
18. Use Case Diagram
19. Activity Diagram
20. Sequence Diagram
21. ER Diagram
22. Database Design
23. Module Description
24. Machine Learning Methodology
25. Implementation
26. Testing
27. Results
28. Limitations
29. Future Enhancements
30. Conclusion
31. References

---

## 7. Introduction

Digital news portals and social media allow anyone to publish articles instantly without editorial review. While manual fact-checking remains essential, automated **text classification** offers an accessible educational tool to analyse stylistic and lexical cues in news text. By combining Scikit-learn's TF-IDF Vectorizer and Logistic Regression inside a Flask + SQLite web application, this project bridges classical Machine Learning with a production-structured web interface.

---

## 8. Problem Statement

General readers often encounter unverified headlines and articles online without easy tools to examine whether the language style resembles verified journalism or clickbait/fabricated articles. Furthermore, many academic ML scripts operate only in Jupyter notebooks without web interfaces, validation guards, authentication, or persistent user history.

---

## 9. Objectives

1. Inspect, clean, deduplicate, and label the Kaggle Fake and Real News dataset (`Fake.csv` and `True.csv`) without data leakage.
2. Train and evaluate a reproducible **TF-IDF + Logistic Regression** Scikit-learn Pipeline and persist it via `joblib`.
3. Build a responsive, accessible SaaS-style web interface using HTML5, CSS3, and Vanilla JavaScript.
4. Implement secure user registration, login, CSRF protection, and user-isolated prediction history in SQLite.
5. Present transparent model confidence scores along with honest disclaimers explaining the limits of pattern-based ML predictions.

---

## 10. Existing System

Currently, everyday readers rely on:
- Manual fact-checking websites (time-consuming and limited to viral stories).
- Standalone academic notebooks that lack user interfaces, input validation, or persistent history.
- Black-box browser extensions that hide model logic or overstate factual certainty.

---

## 11. Disadvantages of Existing System

- **No Personal Tracking:** Casual tools do not store user-specific analysis history or statistics.
- **Poor Accessibility:** Command-line or notebook models are unusable for non-technical users.
- **Missing Guardrails:** Basic demos frequently accept gibberish/empty inputs or display misleading "truth guarantees."

---

## 12. Proposed System

The proposed **AI-Based Fake News Detection System** provides a complete web platform:
- Loads a pre-trained `fake_news_pipeline.pkl` once at Flask startup for fast inference.
- Validates user inputs (minimum 20 characters, maximum 15,000 characters, alphabetic ratio, minimum words, and vocabulary coverage).
- Uses SQLite (`users` and `prediction_history` tables) to store hashed user accounts and prediction records.
- Includes an interactive personal dashboard and paginated history table.

---

## 13. Advantages of Proposed System

- Lightweight, maintainable Python + Flask + SQLite stack with zero heavy frontend frameworks.
- Consistent text preprocessing (`clean_text`) shared identically between training and prediction.
- Strong security posture: Werkzeug password hashing, Flask-WTF CSRF tokens, HttpOnly cookies, and parameterized SQL queries.
- Honest educational framing with clear disclaimers and missing-model safeguards.

---

## 14. Hardware Requirements

- **Processor:** Intel Core i3 / AMD Ryzen 3 or higher
- **RAM:** Minimum 4 GB (8 GB recommended for full Kaggle dataset training)
- **Storage:** 500 MB free disk space
- **Display:** 1280×720 or higher (responsive layout supports mobile, tablet, and desktop)

---

## 15. Software Requirements

- **Operating System:** Windows 10/11, macOS, or Linux
- **Programming Language:** Python 3.10+ (verified on Python 3.14.7)
- **Web Framework:** Flask 3.1.3, Flask-WTF 1.3.0, Werkzeug 3.1.9
- **ML & Computer Vision Libraries:** Scikit-learn 1.9.1, Pandas 3.1.2, NumPy 2.5.5, Joblib 1.6.0, Pillow 12.3.0, OpenCV (`opencv-python-headless`) 4.14.0.94
- **Database:** SQLite 3 (`users` and `analysis_history` tables)
- **Testing & Deployment:** Pytest 9.2.0, Gunicorn 23.0.0

---

## 16. System Architecture

```mermaid
flowchart LR
    User["User Browser (Text / Image / Combined)"] -->|HTTP + CSRF| Flask["Flask Backend (app.py)"]
    Flask -->|Auth & History| SQLite[("SQLite (database.db)")]
    Flask -->|Safe UUID Storage| Uploads["uploads/ Directory"]
    Flask -->|Text Inference| Pipeline["fake_news_pipeline.pkl"]
    Flask -->|CV & EXIF Checks| ImgMod["image_analyzer.py"]
    Flask -->|Evidence Comparison| MultiMod["multimodal_analyzer.py"]
    Dataset["Kaggle CSVs"] -->|Offline Training| Trainer["train_model.py"]
    Trainer -->|Exports| Pipeline
```

---

## 17. Data Flow Diagram (DFD)

```mermaid
flowchart TD
    U["User"] -->|"1. Submit News / Credentials"| Web["Flask Routes"]
    Web -->|"2. Validate Input & CSRF"| Val["Validation Layer"]
    Val -->|"3a. Register / Login"| DB[("SQLite: users")]
    Val -->|"3b. Clean Text"| ML["TF-IDF + Logistic Regression"]
    ML -->|"4. Label & Confidence"| Web
    Web -->|"5. Save If Authenticated"| Hist[("SQLite: prediction_history")]
    Web -->|"6. Render Result / Dashboard"| U
```

---

## 18. Use Case Diagram

```mermaid
flowchart LR
    Guest(["Guest Visitor"]) --> UC1["View Home & About Pages"]
    Guest --> UC2["Submit News for Detection"]
    Guest --> UC3["Register / Login"]
    Auth(["Registered User"]) --> UC2
    Auth --> UC4["View Personal Dashboard Stats"]
    Auth --> UC5["View Paginated History"]
    Auth --> UC6["Delete Own History Record"]
    Auth --> UC7["Logout Securely"]
```

---

## 19. Activity Diagram

```mermaid
flowchart TD
    Start(["Start"]) --> Input["Enter News Headline / Article"]
    Input --> CheckLen{"Valid Length & Words?"}
    CheckLen -- No --> Err["Show Validation Error"] --> Input
    CheckLen -- Yes --> ModelCheck{"ML Model Loaded?"}
    ModelCheck -- No --> SetupMsg["Display Setup Instructions"] --> End(["End"])
    ModelCheck -- Yes --> Clean["Run clean_text()"]
    Clean --> Vocab{"Matches Vocabulary?"}
    Vocab -- No --> Err
    Vocab -- Yes --> Predict["Predict Label & Probability"]
    Predict --> AuthCheck{"User Logged In?"}
    AuthCheck -- Yes --> SaveDB["Insert into prediction_history"] --> Render["Render Result Card + Disclaimer"]
    AuthCheck -- No --> Render
    Render --> End
```

---

## 20. Sequence Diagram

```mermaid
sequenceDiagram
    actor User
    participant Browser
    participant Flask as app.py
    participant ML as fake_news_pipeline.pkl
    participant DB as SQLite

    User->>Browser: Enter news & click Analyse News
    Browser->>Flask: POST /predict (csrf_token, news_text)
    Flask->>Flask: validate_news_text() & clean_text()
    Flask->>ML: predict_proba([cleaned_text])
    ML-->>Flask: class probabilities [P(Fake), P(Real)]
    alt User authenticated
        Flask->>DB: INSERT INTO prediction_history
        DB-->>Flask: Commit OK
    end
    Flask-->>Browser: 200 OK (result.html with label, confidence, disclaimer)
```

---

## 21. ER Diagram

```mermaid
erDiagram
    USERS ||--o{ PREDICTION_HISTORY : creates
    USERS {
        int id PK
        string full_name
        string email UK
        string password_hash
        string created_at
    }
    PREDICTION_HISTORY {
        int id PK
        int user_id FK
        text news_text
        string prediction
        float confidence
        string created_at
    }
```

---

## 22. Database Design

- **`users` Table:** `id`, `full_name`, `email` (UNIQUE), `password_hash`, `created_at`
- **`analysis_history` Table:**
  - `id` (`INTEGER PRIMARY KEY AUTOINCREMENT`)
  - `user_id` (`INTEGER NOT NULL`, `FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE`)
  - `analysis_type` (`TEXT NOT NULL` — `'text'`, `'image'`, or `'combined'`)
  - `news_text` (`TEXT`)
  - `image_path` (`TEXT` — randomized UUID filename in `uploads/`)
  - `text_prediction` (`TEXT` — `'Likely Real'`, `'Likely Fake'`, or `'Uncertain'`)
  - `image_assessment` (`TEXT`)
  - `combined_assessment` (`TEXT NOT NULL`)
  - `confidence` (`REAL`)
  - `details_json` (`TEXT` — structured component breakdown for View Result)
  - `created_at` (`TEXT NOT NULL`)
- **Indexes:** `idx_analysis_history_user_created` on `(user_id, created_at DESC, id DESC)` accelerates dashboard statistics and paginated history queries.

---

## 23. Module Description

1. **`train_model.py` (Text ML Module):** Validates Kaggle CSVs, cleans text (`clean_text`), deduplicates, performs stratified 80/20 splitting, trains `TfidfVectorizer` + `LogisticRegression`, writes `evaluation_report.txt`, and exports `fake_news_pipeline.pkl`.
2. **`image_analyzer.py` (Image Security & CV Module):** Performs strict upload validation (size cap, Pillow `verify()`, OpenCV decode, randomized UUID filenames), extracts EXIF/PNG metadata, computes SHA-256 & perceptual `dHash`, measures OpenCV sharpness/contrast & JPEG ELA residuals, checks optional local provenance, and reports honest assessments (`No manipulation evidence detected`, `Possible manipulation indicators detected`, `Insufficient evidence`, or `Uncertain`).
3. **`multimodal_analyzer.py` (Evidence Fusion Module):** Runs text classification with a `62%` uncertainty threshold, runs image analysis, compares embedded metadata captions and EXIF capture years against news text (`Possible context mismatch detected.`), and avoids misleading cross-model probability averaging.
4. **`app.py` (Flask Backend & Database Module):** Manages SQLite schema, startup model loading, CSRF protection, authentication, `/detect`, `/image-detect`, `/combined-detect`, `/dashboard`, `/history`, `/history/<id>`, `/delete-history/<id>`, and `/uploads/<filename>`.

---

## 24. Machine Learning Methodology

1. **Label Encoding:** `Fake = 0`, `Real = 1`.
2. **Text Normalization (`clean_text`):** Combines `title` and `text`, lowercases characters, removes URLs (`http...`, `www...`) and HTML tags, strips non-alphanumeric characters, and collapses repeated whitespace.
3. **Deduplication & Splitting:** Removes empty rows and exact cleaned-text duplicates prior to splitting, then applies `train_test_split(..., test_size=0.20, random_state=42, stratify=y)` so test records never leak into TF-IDF vocabulary or Logistic Regression weights.
4. **Feature Extraction (`TfidfVectorizer`):** Extracts unigrams and bigrams (`ngram_range=(1, 2)`), filters English stop words, sets `min_df=2`, `max_df=0.7`, `max_features=50000`, and `sublinear_tf=True`.
5. **Classifier (`LogisticRegression`):** Trained with `max_iter=1000`, `random_state=42`, `class_weight="balanced"`, and `C=1.0`.

---

## 25. Implementation

Key routes implemented in `app.py`:
- `GET /` — Home landing page
- `GET /detect` — News analysis input page
- `GET, POST /predict` — Input validation, ML inference, optional SQLite saving, result rendering
- `GET, POST /register` — User registration with duplicate check & password hashing
- `GET, POST /login` — Credential verification & secure session creation
- `GET /dashboard` — Protected analytics summary (`total`, `real`, `fake`, recent 5)
- `GET /history` — Protected paginated prediction history (`10` items per page)
- `POST /delete-history/<id>` — Protected user-scoped record deletion
- `GET /about` — Educational AI/ML/NLP reference page
- `GET, POST /logout` — Session termination

---

## 26. Testing

Automated tests were executed using **Pytest 9.2.0** (`tests/test_app.py` and `tests/test_model.py`). All **15 automated test cases passed**:
- Public page rendering (`/`, `/detect`, `/image-detect`, `/combined-detect`, `/about`, `/login`, `/register`, `404`)
- CSRF rejection on text, image, and combined POST routes
- Registration validation, password hashing, login/logout, and unauthorized access guards
- Text validation (`20`–`15,000` chars, noise/gibberish rejection) & `Likely Real` / `Likely Fake` inference
- Image upload security (disguised script bytes, unsupported `.svg`, tiny images, path traversal, randomized UUID storage, `nosniff` header)
- Honest image EXIF reporting (`Insufficient evidence` without EXIF, `Possible manipulation indicators detected` with Photoshop tag, `No manipulation evidence detected` with camera EXIF)
- Combined multimodal consistency & EXIF date context mismatch (`Possible context mismatch detected.`)
- Dashboard SQLite statistics, History View Result (`/history/<id>`), record + image cleanup deletion, and user isolation
- Dataset cleaning, deduplication, and pipeline export tests (verified against isolated temporary CSV fixtures)

---

## 27. Results

- **Web Application & Test Suite:** All 15 automated tests pass (`15 passed in 11.01s`).
- **Full Kaggle Dataset Metrics:** *Pending external dataset download.* Because `Fake.csv` and `True.csv` are downloaded externally from Kaggle (`clmentbisaillon/fake-and-real-news-dataset`), actual dataset accuracy, precision, recall, F1-score, and confusion matrix values are generated into `model/evaluation_report.txt` upon running `python train_model.py`. No metrics are fabricated in this report.

---

## 28. Limitations

1. **No Live Fact Verification:** The classifier evaluates linguistic patterns rather than verifying facts against trusted news databases.
2. **Dataset Era & Source Bias:** Kaggle's Fake and Real News dataset reflects 2016–2017 articles and contains wire-service markers (such as `(Reuters)`) in many true articles.
3. **English Text Only:** Non-English articles are outside the vocabulary distribution.

---

## 29. Future Enhancements

- Fine-tuning transformer models (e.g., DistilBERT / RoBERTa) on multi-year, multi-source datasets.
- Removing publisher datelines (`(Reuters)`) during ablation studies to measure purely stylistic classification.
- Adding explainability highlights (top positive/negative TF-IDF contributing n-grams per prediction).
- Integrating rate limiting (`Flask-Limiter`) and password reset workflows for public multi-user hosting.

---

## 30. Conclusion

The **AI-Based Fake News Detection System** successfully combines NLP preprocessing, TF-IDF vectorization, Logistic Regression classification, SQLite persistence, and a modern Flask web interface into a secure, testable, and beginner-friendly academic software product. It emphasizes responsible AI communication by clearly presenting model confidence alongside honest disclaimers.

---

## 31. References

1. Kaggle Dataset — Clément Bisaillon, *Fake and Real News Dataset*: https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset
2. Scikit-learn Documentation — *TfidfVectorizer & LogisticRegression*: https://scikit-learn.org/stable/
3. Flask Documentation — *Web Development with Python*: https://flask.palletsprojects.com/
4. Flask-WTF & Werkzeug Security Documentation: https://flask-wtf.readthedocs.io/ and https://werkzeug.palletsprojects.com/
5. SQLite Documentation: https://www.sqlite.org/docs.html
