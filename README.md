# AI Email Spam Detector

> **A Machine Learning-powered Natural Language Processing (NLP) Web Application for Real-Time Email Spam Classification and Risk Assessment.**
> *Designed for 3rd-Year B.Tech Computer Science & Engineering Academic Curriculum.*

---

## 📌 Project Overview

Email spam, phishing, malicious links, and predatory marketing are pervasive threats. This project implements an end-to-end Machine Learning system capable of classifying email content into **SPAM** or **NOT SPAM (LEGITIMATE)** in milliseconds.

The system features:
- **Trained NLP Pipeline:** Scikit-Learn TF-IDF vectorizer coupled with a high-precision Multinomial Naive Bayes classifier.
- **Dynamic AI Explainability:** Analyzes contextual linguistic triggers, high-risk keywords, URLs, email addresses, and monetary symbols to provide human-interpretable justifications.
- **Real-Time Analytics Dashboard:** Interactive KPI cards, donut distributions, model comparison metrics, and confusion matrix visualizations.
- **Interactive Testing Suite:** Pre-loaded email samples for single-click evaluation.
- **RESTful API Backend:** Modular Flask architecture ready for third-party services and mail-processing integrations.

---

## 🔬 Machine Learning Pipeline

```
Bundled labeled text corpus (legacy SMS source)
       │
       ▼
Data Cleaning & Deduplication (403 duplicates eliminated, 5,169 clean)
       │
       ▼
Text Normalization (lowercase, regex URL/email/currency tokenization, punctuation removal)
       │
       ▼
Stratified Train/Test Split (80% Train: 4,133 | 20% Test: 1,034)
       │
       ▼
TF-IDF Vectorization (Unigrams + Bigrams, Sublinear Term Frequency Scaling, 5,000 features)
       │
       ▼
Classification Model: Multinomial Naive Bayes (Laplace smoothing α = 0.2)
       │
       ├── Benchmark: Logistic Regression (C = 1.0, max_iter = 1000)
       │
       ▼
Evaluation Metrics & Confusion Matrix Serialization (metrics.json, spam_model.pkl, tfidf_vectorizer.pkl)
       │
       ▼
Flask Web Engine & Interactive User Interface
```

### 1. Preprocessing Details
1. **Deduplication:** Dropping duplicate dispatches prevents data leakage across training and test partitions.
2. **Entity Tokenization:**
   - URLs $\to$ `<urltoken>`
   - Emails $\to$ `<emailtoken>`
   - Currency symbols ($\$, £, €, ₹$) $\to$ `<currsymbol>`
       - Email addresses $\to$ `<emailtoken>`
3. **Punctuation & Whitespace:** Cleaned via standard translation tables and regex whitespace collapsing.

### 2. Mathematical Foundation: TF-IDF
Term Frequency-Inverse Document Frequency balances word rarity against message density:

$$\text{TF-IDF}(t, d, D) = \text{TF}(t, d) \times \left( \log\frac{1 + |D|}{1 + |\{d \in D : t \in d\}|} + 1 \right)$$

### 3. Classification Algorithm: Multinomial Naive Bayes
Applies Bayes' Theorem under the assumption of conditional word independence:

$$P(\text{Spam} \mid X) \propto P(\text{Spam}) \prod_{i=1}^{n} P(x_i \mid \text{Spam})$$

Laplace smoothing ($\alpha = 0.2$) prevents zero-probability bottlenecks for previously unseen vocabulary terms.

---

## 📊 Model Evaluation Results

The bundled model was originally trained on the included legacy text corpus. Replace `dataset/sms_dataset.csv` with a labeled email corpus and run `python train_model.py` to produce email-specific metrics and artifacts.

| Metric | Multinomial Naive Bayes | Logistic Regression (Benchmark) |
|---|---|---|
| **Accuracy** | **98.55%** | 97.78% |
| **Precision (Spam)** | **98.33%** | 98.21% |
| **Recall (Spam)** | **90.08%** | 83.97% |
| **F1-Score (Spam)** | **94.02%** | 90.53% |

### Confusion Matrix Breakdown (Test Set, N = 1,034)
- **True Negatives (TN):** `901` (Legitimate messages accurately recognized)
- **False Positives (FP):** `2` (Minimal false alarms: 99.8% specificity!)
- **False Negatives (FN):** `13` (Unobtrusive promotional messages)
- **True Positives (TP):** `118` (Spam accurately blocked)

> **Academic Insight:** In spam detection, **Precision is paramount**. A False Positive means an urgent OTP or personal message is wrongly deleted. With only 2 False Positives out of 903 legitimate messages, Multinomial Naive Bayes provides superior reliability.

---

## 📁 Project Structure

```
email-spam-detector/
│
├── app.py                      # Flask REST API server and inference handler
├── train_model.py              # ML pipeline: preprocessing, TF-IDF, training & evaluation
├── requirements.txt            # Python package dependencies
├── run.bat                     # Windows 1-click batch launcher
├── run.ps1                     # PowerShell startup script
├── README.md                   # Comprehensive academic documentation
│
├── dataset/
│   └── sms_dataset.csv         # Replace with a labeled email dataset for retraining
│
├── models/
│   ├── spam_model.pkl          # Serialized Multinomial Naive Bayes model
│   ├── tfidf_vectorizer.pkl    # Serialized fitted TF-IDF Vectorizer
│   └── metrics.json            # Model performance and dataset statistics JSON
│
├── static/
│   ├── style.css               # Modern custom styling, dark slate theme & animations
│   ├── script.js               # Frontend fetch requests, validation & Chart.js logic
│   └── img/                    # Auto-generated high-resolution evaluation charts
│       ├── class_distribution.png
│       ├── confusion_matrix.png
│       └── metrics_comparison.png
│
└── templates/
    └── index.html              # Responsive Bootstrap 5 student dashboard
```

---

## 🚀 Setup & Local Execution Guide

### Prerequisites
- Python 3.10, 3.11, 3.12, or 3.13 installed
- Windows, macOS, or Linux

### 1. Clone or Extract the Project
Open the project directory in your terminal:
```bash
cd email-spam-detector
```

### 2. Install Required Dependencies
Using `pip`:
```bash
pip install -r requirements.txt
```
*(On Windows with Python launcher: `py -3 -m pip install -r requirements.txt`)*

### 3. Run the ML Training Pipeline (Optional / Verifiable)
To retrain the model and regenerate charts from scratch:
```bash
python train_model.py
```
*(On Windows: `py -3 train_model.py`)*

### 4. Launch the Web Application
```bash
python app.py
```
*(Or simply double-click `run.bat` on Windows!)*

### 5. Open in Web Browser
Navigate to:
```
http://127.0.0.1:5000
```

---

## 🔌 REST API Endpoints

### 1. Check Email
- **Endpoint:** `POST /api/predict`
- **Headers:** `Content-Type: application/json`
- **Request Body:**
  ```json
  {
       "email": "URGENT: Verify your account now to claim your cash reward."
  }
  ```
- **Response:**
  ```json
  {
    "success": true,
    "prediction": "SPAM",
    "is_spam": true,
    "confidence": 99.82,
    "spam_probability": 99.82,
       "legitimate_probability": 0.18,
       "explanation": "This email contains strong characteristics commonly found in spam or phishing messages.",
       "detected_indicators": ["urgent", "verify", "account", "claim", "cash", "reward"],
       "cleaned_text": "urgent verify account claim currsymbol numtoken cash reward",
    "model_used": "Multinomial Naive Bayes"
  }
  ```

### 2. Get Evaluation Metrics
- **Endpoint:** `GET /api/metrics`
- **Response:** Full JSON containing accuracy, precision, recall, F1, confusion matrix, and training counts.

### 3. Get Sample Emails
- **Endpoint:** `GET /api/samples`
- **Response:** Curated list of spam and legitimate email samples for testing.

---

## 🎓 Viva Voce & Academic Q&A Cheat Sheet

**Q1: Why choose Multinomial Naive Bayes over Deep Learning (e.g., LSTM or BERT) for this project?**
> *Answer:* TF-IDF with Multinomial Naive Bayes is fast, interpretable, and effective for sparse email text. It provides low-latency inference without the compute and data requirements of deep learning models.

**Q2: Why is Laplace Smoothing ($\alpha$) required in Naive Bayes?**
> *Answer:* If a new message contains a word never seen in the training data for a particular class, the empirical conditional probability $P(\text{word} \mid \text{class})$ would be zero. Because Naive Bayes multiplies feature probabilities together, a single zero would zero-out the entire posterior probability. Laplace smoothing adds $\alpha > 0$ to the numerator, guaranteeing that no probability collapses to zero.

**Q3: Why is Precision prioritized over Recall in Email Spam Detection?**
> *Answer:* A False Negative leaves an unwanted email in the inbox, while a False Positive can hide an important invoice, account alert, or work message. Hence, maximizing Spam Precision is the primary design requirement.

**Q4: What is the purpose of Sublinear TF scaling?**
> *Answer:* Rather than raw frequency count $TF(t, d)$, sublinear scaling replaces it with $1 + \log(TF(t, d))$ for $TF > 0$. This models the natural diminishing returns of word recurrence: an email repeating the word "cash" four times is not four times more likely to be spam than an email saying "cash" twice.

---

## 👥 Authors & Academic Credits
- **Project Title:** AI Email Spam Detection Web Application
- **Course:** 3rd-Year B.Tech Computer Science & Engineering
- **Specialization:** Machine Learning & Natural Language Processing (NLP)
