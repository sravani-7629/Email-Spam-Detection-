"""
=============================================================================
AI Email Spam Detection - Flask Web Application & REST API
=============================================================================
Academic Project: 3rd-Year B.Tech CSE Machine Learning Application
Features:
- Real-time email classification using trained TF-IDF + Multinomial Naive Bayes
- Dynamic AI explanations & spam keyword analysis
- Interactive Dashboard with metrics, charts, and confusion matrix
- Curated sample testing suite
- Full RESTful API endpoints for external integrations
=============================================================================
"""

import os
import re
import json
import pickle
import string
from flask import Flask, render_template, request, jsonify

# Directory paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
DATASET_PATH = os.path.join(BASE_DIR, "dataset", "sms_dataset.csv")
MODEL_PATH = os.path.join(MODELS_DIR, "spam_model.pkl")
VECTORIZER_PATH = os.path.join(MODELS_DIR, "tfidf_vectorizer.pkl")
METRICS_PATH = os.path.join(MODELS_DIR, "metrics.json")

# Initialize Flask application
app = Flask(__name__)
app.config['JSON_SORT_KEYS'] = False

# Common spam trigger words for transparent feature explanation
SPAM_TRIGGER_WORDS = {
    'free', 'win', 'winner', 'won', 'prize', 'claim', 'urgent', 'cash', 'reward',
    'selected', 'guaranteed', 'congratulations', 'call', 'reply', 'txt', 'text',
    'offer', 'credit', 'loan', 'rate', 'customer', 'account', 'verify',
    'update', 'click', 'subscribe', 'expire', 'limited', 'stop', 'bonus',
    'apply', 'award', '100%', 'valid', 'code', 'draw'
}

EMAIL_SAMPLES = {
    "spam": [
        "URGENT: Your account has been selected for a £1,000 cash reward. Click the link to claim your prize now.",
        "Congratulations! You won a gift card. Verify your details immediately to receive your reward.",
        "Your payment failed. Sign in through the secure link below to update your billing information.",
        "Exclusive offer: claim your free voucher before the limited-time promotion expires."
    ],
    "ham": [
        "Hi Alex, attached is the project report for your review. Let me know if you have any questions.",
        "Your meeting is confirmed for Tuesday at 10:00 AM. The calendar invitation is attached.",
        "Thanks for sending the lecture notes. I will review them before tomorrow's class.",
        "The monthly team newsletter is ready. Please share your feedback by Friday."
    ]
}


def clean_text(text: str) -> str:
    """
    Applies the exact same text normalization pipeline as training.
    """
    if not isinstance(text, str):
        return ""

    text = text.lower()
    text = re.sub(r'https?://\S+|www\.\S+', ' urltoken ', text)
    text = re.sub(r'\S+@\S+', ' emailtoken ', text)
    text = re.sub(r'[\$£€₹]', ' currsymbol ', text)
    text = re.sub(r'\b\d{5,}\b', ' numtoken ', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def load_artifacts():
    """
    Loads saved model, vectorizer, and metrics.
    If missing, automatically runs train_model pipeline.
    """
    if not os.path.exists(MODEL_PATH) or not os.path.exists(VECTORIZER_PATH):
        print("[!] Model or vectorizer not found. Running training pipeline...")
        from train_model import train_and_evaluate
        train_and_evaluate()

    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)

    with open(VECTORIZER_PATH, "rb") as f:
        vectorizer = pickle.load(f)

    metrics = {}
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            metrics = json.load(f)

    return model, vectorizer, metrics


# Load ML components into memory
model, vectorizer, metrics_data = load_artifacts()


def analyze_spam_indicators(raw_text: str):
    """
    Scans the email for well-known spam patterns and promotional words
    to generate an explainable AI justification.
    """
    raw_lower = raw_text.lower()
    detected = []
    
    # Check for keywords
    words = re.findall(r'\b[a-z0-9%$£€]+\b', raw_lower)
    for word in words:
        if word in SPAM_TRIGGER_WORDS and word not in detected:
            detected.append(word)

    # Check for monetary symbols
    if re.search(r'[\$£€₹]', raw_text):
        detected.append("monetary / currency symbols")

    # Check for URLs and email addresses
    if re.search(r'https?://|www\.', raw_lower):
        detected.append("web link / URL")
    if re.search(r'\S+@\S+\.\S+', raw_lower):
        detected.append("email address")

    # Check for excessive capitalization (screaming text)
    capitals = sum(1 for c in raw_text if c.isupper())
    total_letters = sum(1 for c in raw_text if c.isalpha())
    if total_letters > 10 and (capitals / total_letters) > 0.4:
        detected.append("excessive capitalization")

    return detected


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.route('/')
def home():
    """Renders the main modern dashboard UI."""
    return render_template(
        'index.html',
        metrics=metrics_data,
        samples=EMAIL_SAMPLES
    )


@app.route('/api/predict', methods=['POST'])
def predict_email():
    """
    Predicts whether a provided email is SPAM or NOT SPAM.
    Expects JSON: { "email": "your email body or subject here" }
    """
    data = request.get_json(silent=True)
    if not data or 'email' not in data:
        return jsonify({
            "success": False,
            "error": "Please provide a valid JSON payload with an 'email' field."
        }), 400

    raw_email = data['email'].strip()
    if not raw_email:
        return jsonify({
            "success": False,
            "error": "The email cannot be empty. Please enter an email body or subject to test."
        }), 400

    # 1. Preprocess
    cleaned = clean_text(raw_email)
    if not cleaned:
        cleaned = "empty email"

    # 2. Vectorize
    tfidf_features = vectorizer.transform([cleaned])

    # 3. Predict & Probability
    prediction_code = int(model.predict(tfidf_features)[0])
    probabilities = model.predict_proba(tfidf_features)[0]

    ham_prob = float(probabilities[0])
    spam_prob = float(probabilities[1])

    is_spam = (prediction_code == 1)
    prediction_label = "SPAM" if is_spam else "NOT SPAM"
    confidence = (spam_prob if is_spam else ham_prob) * 100

    # 4. Generate AI Explanation
    detected_indicators = analyze_spam_indicators(raw_email)

    if is_spam:
        if detected_indicators:
            triggers_str = ", ".join(f"'{item}'" for item in detected_indicators[:5])
            explanation = (
                f"This email contains strong characteristics commonly found in spam or phishing messages. "
                f"Specifically, our NLP feature analyzer detected suspicious signals including: {triggers_str}."
            )
        else:
            explanation = (
                "This email exhibits term frequency patterns and linguistic structure heavily correlated "
                "with unsolicited marketing or scam dispatches in our trained dataset."
            )
    else:
        if detected_indicators:
            explanation = (
                f"While the email mentions {', '.join(detected_indicators[:2])}, the overall contextual "
                f"term frequency and TF-IDF profile align strongly with legitimate, conversational personal communication."
            )
        else:
            explanation = (
                "This email appears to be a normal personal or transactional email. "
                "No suspicious spam keywords, deceptive hyperlinks, or phishing structures were detected."
            )

    return jsonify({
        "success": True,
        "prediction": prediction_label,
        "is_spam": is_spam,
        "confidence": round(confidence, 2),
        "spam_probability": round(spam_prob * 100, 2),
        "legitimate_probability": round(ham_prob * 100, 2),
        "explanation": explanation,
        "detected_indicators": detected_indicators,
        "cleaned_text": cleaned,
        "model_used": metrics_data.get("model_name", "Multinomial Naive Bayes")
    })


@app.route('/api/metrics', methods=['GET'])
def get_metrics():
    """Returns dataset overview and model evaluation metrics."""
    return jsonify({
        "success": True,
        "data": metrics_data
    })


@app.route('/api/samples', methods=['GET'])
def get_samples():
    """Returns curated sample emails for one-click testing."""
    samples = EMAIL_SAMPLES
    return jsonify({
        "success": True,
        "samples": samples
    })


@app.route('/api/health', methods=['GET'])
def health_check():
    """Endpoint for uptime monitoring."""
    return jsonify({
        "status": "healthy",
        "model_loaded": model is not None,
        "vectorizer_loaded": vectorizer is not None,
        "model_type": metrics_data.get("model_name", "Multinomial Naive Bayes")
    })


if __name__ == '__main__':
    # Local development server
    port = int(os.environ.get("PORT", 5000))
    print(f"\n=======================================================")
    print(f"AI Email Spam Detector is running!")
    print(f"👉 Open in browser: http://127.0.0.1:{port}")
    print(f"=======================================================\n")
    app.run(host='0.0.0.0', port=port, debug=False)
