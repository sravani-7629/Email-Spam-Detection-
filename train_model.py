"""
=============================================================================
AI Email Spam Detection - Model Training Pipeline
=============================================================================
This script performs:
1. Loading the labeled email dataset (handling encodings & column mappings)
2. Handling missing values and duplicate records
3. Text preprocessing (lowercase, punctuation, URLs, whitespace, normalization)
4. Train/Test Stratified Split (80/20)
5. Feature Extraction via TF-IDF Vectorization (unigrams + bigrams)
6. Model training: Multinomial Naive Bayes & Logistic Regression comparison
7. Evaluation: Accuracy, Precision, Recall, F1-Score, Confusion Matrix
8. Serialization: Saves spam_model.pkl, tfidf_vectorizer.pkl, and metrics.json
9. Generates evaluation visualization charts for the web dashboard
=============================================================================
"""

import os
import re
import string
import json
import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Headless backend for web/CLI
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# Project paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "dataset", "sms_dataset.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")
STATIC_IMG_DIR = os.path.join(BASE_DIR, "static", "img")

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(STATIC_IMG_DIR, exist_ok=True)


def clean_text(text: str) -> str:
    """
    Cleans raw email text:
    - Lowers case
    - Replaces URLs and emails with generic tokens
    - Handles currency indicators
    - Removes punctuation and extra whitespace
    """
    if not isinstance(text, str):
        return ""

    # Convert to lowercase
    text = text.lower()

    # Normalize URLs
    text = re.sub(r'https?://\S+|www\.\S+', ' urltoken ', text)

    # Normalize emails
    text = re.sub(r'\S+@\S+', ' emailtoken ', text)

    # Normalize currency symbols to capture financial spam signals
    text = re.sub(r'[\$£€₹]', ' currsymbol ', text)

    # Remove standard punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))

    # Remove extra spaces and newlines
    text = re.sub(r'\s+', ' ', text).strip()

    return text


def load_and_preprocess_dataset(filepath: str):
    """
    Loads raw CSV, identifies columns, drops NaNs/duplicates, cleans messages.
    """
    print(f"[*] Loading dataset from: {filepath}")
    try:
        df = pd.read_csv(filepath, encoding='latin-1')
    except UnicodeDecodeError:
        df = pd.read_csv(filepath, encoding='utf-8', errors='replace')

    # Detect label and message columns
    col_map = {}
    for col in df.columns:
        c_lower = str(col).strip().lower()
        if c_lower in ['v1', 'label', 'target', 'class', 'category']:
            col_map[col] = 'label'
        elif c_lower in ['v2', 'text', 'message', 'email', 'body', 'content']:
            col_map[col] = 'message'

    if 'label' not in col_map.values() or 'message' not in col_map.values():
        # Fallback by column position if not matched by name
        cols = list(df.columns)
        col_map[cols[0]] = 'label'
        col_map[cols[1]] = 'message'

    df = df.rename(columns=col_map)
    df = df[['label', 'message']].copy()

    # Drop missing values
    initial_rows = len(df)
    df = df.dropna(subset=['label', 'message'])
    after_dropna = len(df)

    # Standardize label values to 'ham' and 'spam'
    df['label'] = df['label'].astype(str).str.strip().str.lower()
    df = df[df['label'].isin(['ham', 'spam'])]

    # Track duplicates
    duplicates_count = df.duplicated(subset=['message']).sum()
    df = df.drop_duplicates(subset=['message'], keep='first').reset_index(drop=True)
    clean_rows = len(df)

    print(f"[*] Initial rows: {initial_rows}")
    print(f"[*] Dropped nulls: {initial_rows - after_dropna}")
    print(f"[*] Removed duplicate messages: {duplicates_count}")
    print(f"[*] Clean dataset size: {clean_rows}")

    # Dataset distribution
    label_counts = df['label'].value_counts()
    ham_count = int(label_counts.get('ham', 0))
    spam_count = int(label_counts.get('spam', 0))
    ham_pct = round((ham_count / clean_rows) * 100, 2)
    spam_pct = round((spam_count / clean_rows) * 100, 2)

    print(f"[*] Distribution -> Ham: {ham_count} ({ham_pct}%), Spam: {spam_count} ({spam_pct}%)")

    # Clean text column
    df['clean_message'] = df['message'].apply(clean_text)

    # Remove any empty cleaned messages
    df = df[df['clean_message'].str.len() > 0].reset_index(drop=True)

    # Binary target: ham = 0, spam = 1
    df['target'] = df['label'].map({'ham': 0, 'spam': 1})

    stats = {
        "initial_rows": initial_rows,
        "clean_rows": len(df),
        "duplicates_removed": int(duplicates_count),
        "ham_count": ham_count,
        "spam_count": spam_count,
        "ham_pct": ham_pct,
        "spam_pct": spam_pct
    }

    return df, stats


def plot_and_save_visualizations(df, stats, cm, metrics_dict):
    """
    Generates high-resolution visualization charts for the web application dashboard.
    """
    sns.set_theme(style="whitegrid", palette="muted")

    # 1. Class Distribution Pie / Donut Chart
    fig, ax = plt.subplots(figsize=(6, 5), dpi=150)
    colors = ['#10b981', '#ef4444']
    labels = [f"Ham ({stats['ham_pct']}%)", f"Spam ({stats['spam_pct']}%)"]
    counts = [stats['ham_count'], stats['spam_count']]
    
    wedges, texts, autotexts = ax.pie(
        counts, 
        labels=labels, 
        autopct='%1.1f%%', 
        startangle=140, 
        colors=colors,
        explode=(0.02, 0.08),
        textprops=dict(color="#1f2937", fontweight='bold')
    )
    for at in autotexts:
        at.set_color('white')
        at.set_fontweight('bold')
    ax.set_title("Dataset Class Distribution (Ham vs Spam)", fontsize=13, fontweight='bold', pad=15)
    plt.tight_layout()
    dist_path = os.path.join(STATIC_IMG_DIR, "class_distribution.png")
    fig.savefig(dist_path)
    plt.close(fig)
    print(f"[+] Saved distribution chart: {dist_path}")

    # 2. Confusion Matrix Heatmap
    fig, ax = plt.subplots(figsize=(5.5, 4.5), dpi=150)
    sns.heatmap(
        cm, 
        annot=True, 
        fmt="d", 
        cmap="Blues", 
        cbar=False,
        xticklabels=['Predicted Ham (0)', 'Predicted Spam (1)'],
        yticklabels=['Actual Ham (0)', 'Actual Spam (1)'],
        annot_kws={"size": 14, "weight": "bold"},
        ax=ax
    )
    ax.set_title("Model Confusion Matrix", fontsize=13, fontweight='bold', pad=15)
    ax.set_ylabel("True Category", fontweight='bold')
    ax.set_xlabel("Predicted Category", fontweight='bold')
    plt.tight_layout()
    cm_path = os.path.join(STATIC_IMG_DIR, "confusion_matrix.png")
    fig.savefig(cm_path)
    plt.close(fig)
    print(f"[+] Saved confusion matrix chart: {cm_path}")

    # 3. Model Performance Bar Chart
    fig, ax = plt.subplots(figsize=(6.5, 4.5), dpi=150)
    metrics_names = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    metrics_vals = [
        metrics_dict['accuracy'] * 100,
        metrics_dict['precision'] * 100,
        metrics_dict['recall'] * 100,
        metrics_dict['f1_score'] * 100
    ]
    bar_colors = ['#3b82f6', '#10b981', '#f59e0b', '#8b5cf6']
    bars = ax.bar(metrics_names, metrics_vals, color=bar_colors, width=0.55, edgecolor='#1e293b')
    ax.set_ylim(80, 105)
    ax.set_ylabel("Percentage (%)", fontweight='bold')
    ax.set_title("Model Evaluation Metrics (Test Set)", fontsize=13, fontweight='bold', pad=15)

    for bar in bars:
        h = bar.get_height()
        ax.annotate(f"{h:.2f}%",
                    xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 4),
                    textcoords="offset points",
                    ha='center', va='bottom',
                    fontweight='bold', fontsize=10)

    plt.tight_layout()
    metrics_bar_path = os.path.join(STATIC_IMG_DIR, "metrics_comparison.png")
    fig.savefig(metrics_bar_path)
    plt.close(fig)
    print(f"[+] Saved metrics chart: {metrics_bar_path}")


def train_and_evaluate():
    """
    Main training and evaluation pipeline.
    """
    # 1. Load and clean dataset
    df, stats = load_and_preprocess_dataset(DATASET_PATH)

    # 2. Train / Test Split (Stratified to maintain class ratio)
    X = df['clean_message']
    y = df['target']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        test_size=0.20, 
        random_state=42, 
        stratify=y
    )
    print(f"[*] Train set: {len(X_train)} samples | Test set: {len(X_test)} samples")

    # 3. TF-IDF Feature Extraction
    print("[*] Fitting TF-IDF Vectorizer...")
    vectorizer = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),
        stop_words='english',
        sublinear_tf=True
    )
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    # 4. Train Candidates (Multinomial Naive Bayes and Logistic Regression)
    print("[*] Training Multinomial Naive Bayes model...")
    nb_model = MultinomialNB(alpha=0.2)
    nb_model.fit(X_train_tfidf, y_train)

    print("[*] Training Logistic Regression benchmark...")
    lr_model = LogisticRegression(max_iter=1000, C=1.0, random_state=42)
    lr_model.fit(X_train_tfidf, y_train)

    # 5. Evaluate both models
    y_pred_nb = nb_model.predict(X_test_tfidf)
    y_pred_lr = lr_model.predict(X_test_tfidf)

    acc_nb = accuracy_score(y_test, y_pred_nb)
    prec_nb = precision_score(y_test, y_pred_nb, zero_division=0)
    rec_nb = recall_score(y_test, y_pred_nb, zero_division=0)
    f1_nb = f1_score(y_test, y_pred_nb, zero_division=0)
    cm_nb = confusion_matrix(y_test, y_pred_nb)

    acc_lr = accuracy_score(y_test, y_pred_lr)
    prec_lr = precision_score(y_test, y_pred_lr, zero_division=0)
    rec_lr = recall_score(y_test, y_pred_lr, zero_division=0)
    f1_lr = f1_score(y_test, y_pred_lr, zero_division=0)
    cm_lr = confusion_matrix(y_test, y_pred_lr)

    print("\n" + "=" * 60)
    print("MODEL EVALUATION COMPARISON:")
    print("=" * 60)
    print(f"Multinomial Naive Bayes  -> Acc: {acc_nb*100:.2f}% | Prec: {prec_nb*100:.2f}% | Rec: {rec_nb*100:.2f}% | F1: {f1_nb*100:.2f}%")
    print(f"Logistic Regression      -> Acc: {acc_lr*100:.2f}% | Prec: {prec_lr*100:.2f}% | Rec: {rec_lr*100:.2f}% | F1: {f1_lr*100:.2f}%")
    print("=" * 60)

    # We choose Multinomial Naive Bayes as primary production model
    chosen_model = nb_model
    model_name = "Multinomial Naive Bayes"
    cm = cm_nb
    acc = acc_nb
    prec = prec_nb
    rec = rec_nb
    f1 = f1_nb

    tn, fp, fn, tp = cm.ravel()

    print(f"\n[+] Selected Model: {model_name}")
    print(f"[*] Confusion Matrix -> TN: {tn}, FP: {fp}, FN: {fn}, TP: {tp}")
    print("\nDetailed Classification Report:")
    print(classification_report(y_test, y_pred_nb, target_names=['Ham', 'Spam']))

    # 6. Extract Curated Sample Messages for the UI
    ham_samples = df[df['label'] == 'ham']['message'].head(4).tolist()
    spam_samples = df[df['label'] == 'spam']['message'].head(4).tolist()

    # 7. Package metrics dictionary
    metrics_data = {
        "model_name": model_name,
        "accuracy": round(float(acc), 4),
        "precision": round(float(prec), 4),
        "recall": round(float(rec), 4),
        "f1_score": round(float(f1), 4),
        "accuracy_pct": round(float(acc) * 100, 2),
        "precision_pct": round(float(prec) * 100, 2),
        "recall_pct": round(float(rec) * 100, 2),
        "f1_pct": round(float(f1) * 100, 2),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp)
        },
        "comparison": {
            "naive_bayes": {
                "accuracy": round(float(acc_nb) * 100, 2),
                "precision": round(float(prec_nb) * 100, 2),
                "recall": round(float(rec_nb) * 100, 2),
                "f1": round(float(f1_nb) * 100, 2)
            },
            "logistic_regression": {
                "accuracy": round(float(acc_lr) * 100, 2),
                "precision": round(float(prec_lr) * 100, 2),
                "recall": round(float(rec_lr) * 100, 2),
                "f1": round(float(f1_lr) * 100, 2)
            }
        },
        "dataset_stats": stats,
        "sample_messages": {
            "spam": spam_samples,
            "ham": ham_samples
        }
    }

    # 8. Save models and metrics
    model_save_path = os.path.join(MODELS_DIR, "spam_model.pkl")
    vectorizer_save_path = os.path.join(MODELS_DIR, "tfidf_vectorizer.pkl")
    metrics_save_path = os.path.join(MODELS_DIR, "metrics.json")

    with open(model_save_path, "wb") as f:
        pickle.dump(chosen_model, f)
    print(f"[+] Saved model to: {model_save_path}")

    with open(vectorizer_save_path, "wb") as f:
        pickle.dump(vectorizer, f)
    print(f"[+] Saved TF-IDF vectorizer to: {vectorizer_save_path}")

    with open(metrics_save_path, "w", encoding="utf-8") as f:
        json.dump(metrics_data, f, indent=4)
    print(f"[+] Saved metrics JSON to: {metrics_save_path}")

    # 9. Generate charts
    plot_and_save_visualizations(df, stats, cm, metrics_data)

    print("\n[SUCCESS] Model training and evaluation successfully completed!")
    return metrics_data


if __name__ == "__main__":
    train_and_evaluate()
