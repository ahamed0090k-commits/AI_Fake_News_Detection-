# 30 Viva Questions & Answers (Beginner-Friendly)
## AI-Based Fake News Detection System

---

### Section 1: Project & General AI Concepts (Q1–Q6)

**Q1. What is the main objective of your project?**  
**A:** The objective is to build an educational web application that analyses news headlines and articles using Machine Learning (TF-IDF + Logistic Regression) to classify whether the text resembles REAL NEWS or FAKE NEWS patterns, while letting users track their prediction history in a personal dashboard.

**Q2. Does your system prove whether a news article is factually true in the real world?**  
**A:** No. Our model classifies text patterns learned from historical training articles. It does not connect to live fact-checking databases or verify real-world events, which is why we display a clear educational disclaimer on the result page.

**Q3. What is Natural Language Processing (NLP)?**  
**A:** NLP is a branch of AI that helps computers clean, structure, and understand human text—such as lowercasing words, removing punctuation/URLs, and converting sentences into numbers for Machine Learning.

**Q4. Why did you choose a web application instead of a console script?**  
**A:** A web application makes the Machine Learning model accessible to everyday users with an intuitive UI, input validation, authentication, and persistent history tracking.

**Q5. What dataset is used to train the model?**  
**A:** The publicly available Kaggle Fake and Real News Dataset (`Fake.csv` and `True.csv`), where Fake articles are labelled `0` and Real articles are labelled `1`.

**Q6. What are the main limitations of this project?**  
**A:** It only learns from historical 2016–2017 English news text, cannot fact-check breaking events, and can be influenced by dataset source markers such as `(Reuters)` in true articles.

---

### Section 2: Python Questions (Q7–Q12)

**Q7. Why did you use Python for this project?**  
**A:** Python has clean, readable syntax and a mature ecosystem for both Machine Learning (`scikit-learn`, `pandas`, `numpy`) and web development (`Flask`).

**Q8. What is a Python virtual environment (`.venv`) and why use it?**  
**A:** A virtual environment isolates the project's installed libraries and versions from the global system Python, preventing package conflicts across projects.

**Q9. What is `requirements.txt`?**  
**A:** It lists all Python packages and version ranges needed to run the project so anyone can recreate the exact environment with `pip install -r requirements.txt`.

**Q10. How did you handle file paths safely in Python?**  
**A:** Using `pathlib.Path(__file__).resolve().parent` (`BASE_DIR`) so paths to `dataset/`, `model/`, `database/`, and `templates/` work regardless of which directory the terminal is in.

**Q11. Why did you use `re` (Regular Expressions) in `train_model.py` and `app.py`?**  
**A:** Regular expressions efficiently strip URLs, HTML tags, and unwanted symbols during text cleaning (`clean_text`), and validate email formats and alphabetic words.

**Q12. How do you manage environment secrets like `SECRET_KEY`?**  
**A:** Using environment variables loaded via `python-dotenv` from `.env` (with `.env.example` as a template and `.env` excluded in `.gitignore`), rather than hardcoding production secrets in code.

---

### Section 3: Machine Learning Questions (Q13–Q20)

**Q13. What does `clean_text()` do and why must it run during both training and prediction?**  
**A:** `clean_text()` lowercases text, removes URLs, HTML tags, and non-alphanumeric symbols, and normalizes spaces. Running the exact same function during training and prediction ensures the model receives features in the same format it learned.

**Q14. What is TF-IDF?**  
**A:** Term Frequency–Inverse Document Frequency converts text into numbers. Words appearing frequently in one article (high TF) but rarely across all articles (high IDF) get higher weights, while common filler words get lower weights.

**Q15. What are unigrams and bigrams (`ngram_range=(1, 2)`)?**  
**A:** Unigrams are single words (e.g., `"bank"`), while bigrams are two-word pairs (e.g., `"central bank"`). Bigrams capture short phrase context that single words alone miss.

**Q16. Why did you use Logistic Regression?**  
**A:** Logistic Regression is fast, accurate on high-dimensional sparse text vectors like TF-IDF, memory-efficient, and outputs calibrated class probabilities (`predict_proba`) for confidence scores.

**Q17. What is data leakage and how did you prevent it?**  
**A:** Data leakage happens when test data influences training—for example, fitting TF-IDF on the entire dataset before splitting, or leaving duplicate rows across train and test sets. We prevented it by deduplicating first, splitting 80/20 with `train_test_split`, and fitting the pipeline only on `X_train`.

**Q18. What is a stratified train/test split (`stratify=y`)?**  
**A:** It preserves the same percentage of Fake (`0`) and Real (`1`) articles in both the training set and the test set.

**Q19. What evaluation metrics do you compute?**  
**A:** Accuracy, Precision, Recall, F1-score (weighted and per-class), Confusion Matrix, and the full Scikit-learn Classification Report, all saved to `model/evaluation_report.txt`.

**Q20. Why do you save the model with `joblib` instead of training on each web request?**  
**A:** Training takes time and memory on every run. Saving the fitted `Pipeline` to `fake_news_pipeline.pkl` allows `app.py` to load it once at startup and classify user inputs in milliseconds.

---

### Section 4: Flask Backend & Security Questions (Q21–Q25)

**Q21. Why did you choose Flask?**  
**A:** Flask is a lightweight micro-framework that keeps routing, Jinja2 templating, session handling, and request validation simple and easy to understand for a B.tech-IT project.

**Q22. What is CSRF protection and how did you implement it?**  
**A:** Cross-Site Request Forgery (CSRF) tricks a logged-in user's browser into submitting unauthorized POST requests. We enabled `CSRFProtect` from `Flask-WTF` and included `{{ csrf_token() }}` in every POST form.

**Q23. How are user passwords protected?**  
**A:** Passwords are never stored in plain text. We hash them with `werkzeug.security.generate_password_hash` before saving and verify logins with `check_password_hash`.

**Q24. How do you restrict access to `/dashboard` and `/history`?**  
**A:** Using a custom `@login_required` decorator that checks `session.get("user_id")` and redirects unauthenticated visitors to `/login`.

**Q25. What happens if `fake_news_pipeline.pkl` is missing when the app starts?**  
**A:** Instead of crashing, `load_ml_model()` catches the missing or corrupted file gracefully, stores an informative error message, and displays a setup alert on `/detect` returning HTTP `503` on `/predict`.

---

### Section 5: SQLite Database & Testing Questions (Q26–Q30)

**Q26. Why did you choose SQLite?**  
**A:** SQLite requires no separate database server, stores data in a single portable file (`database/database.db`), is built into Python, and supports full SQL transactions and foreign keys.

**Q27. Explain the tables in your database.**  
**A:** `users` stores `id`, `full_name`, `email` (unique), `password_hash`, and `created_at`. `prediction_history` stores `id`, `user_id` (foreign key referencing `users.id` with `ON DELETE CASCADE`), `news_text`, `prediction`, `confidence`, and `created_at`.

**Q28. How do you prevent SQL injection?**  
**A:** Every SQL query uses parameterized placeholders (`?`) rather than string formatting or concatenation, so user inputs are always treated safely as data values.

**Q29. How do you ensure one user cannot delete another user's prediction history?**  
**A:** The delete route runs `DELETE FROM prediction_history WHERE id = ? AND user_id = ?` using the logged-in `session["user_id"]`. If `rowcount == 0`, it returns `404`.

**Q30. How did you test the application?**  
**A:** Using `pytest` (`tests/test_model.py` and `tests/test_app.py`), with 14 automated tests covering preprocessing, model training/loading errors, registration/login validation, CSRF protection, news input boundaries, dashboard statistics, pagination, and user isolation.
