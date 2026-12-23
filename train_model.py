"""Train and evaluate two multiclass text-classification baselines."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

from download_dataset import DATA_PATH, ensure_dataset
from nlp_utils import clean_text, ensure_nltk_resources

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
ARTIFACT_PATH = MODEL_DIR / "bbc_news_models.joblib"


def _evaluate(y_true, y_pred, labels):
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "weighted_precision": float(precision),
        "weighted_recall": float(recall),
        "weighted_f1": float(f1),
        "classification_report": classification_report(
            y_true, y_pred, labels=labels, output_dict=True, zero_division=0
        ),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def train_and_save(force: bool = False) -> dict:
    if ARTIFACT_PATH.exists() and not force:
        return joblib.load(ARTIFACT_PATH)

    ensure_nltk_resources()
    data_path = ensure_dataset()
    df = pd.read_csv(data_path)
    df = df[["text", "category"]].dropna().copy()
    df["category"] = df["category"].astype(str).str.lower().str.strip()
    df["clean_text"] = df["text"].astype(str).map(clean_text)
    df = df[df["clean_text"].str.len() > 0].reset_index(drop=True)

    labels = sorted(df["category"].unique().tolist())
    if len(labels) < 3:
        raise ValueError("The dataset must contain at least three categories for multiclass classification.")

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_text"], df["category"], test_size=0.20,
        random_state=42, stratify=df["category"]
    )

    # Model 1: Bag of Words counts + Multinomial Naive Bayes.
    bow_vectorizer = CountVectorizer(max_features=40000, ngram_range=(1, 2), min_df=2)
    X_train_bow = bow_vectorizer.fit_transform(X_train)
    X_test_bow = bow_vectorizer.transform(X_test)
    bow_classifier = MultinomialNB(alpha=0.35)
    bow_classifier.fit(X_train_bow, y_train)
    bow_predictions = bow_classifier.predict(X_test_bow)

    # Model 2: TF-IDF weights + Logistic Regression.
    tfidf_vectorizer = TfidfVectorizer(
        max_features=50000, ngram_range=(1, 2), min_df=2,
        sublinear_tf=True, max_df=0.98
    )
    X_train_tfidf = tfidf_vectorizer.fit_transform(X_train)
    X_test_tfidf = tfidf_vectorizer.transform(X_test)
    tfidf_classifier = LogisticRegression(max_iter=2000, C=4.0, random_state=42)
    tfidf_classifier.fit(X_train_tfidf, y_train)
    tfidf_predictions = tfidf_classifier.predict(X_test_tfidf)

    metrics = {
        "Bag of Words + Multinomial Naive Bayes": _evaluate(y_test, bow_predictions, labels),
        "TF-IDF + Logistic Regression": _evaluate(y_test, tfidf_predictions, labels),
    }
    best_model_name = max(metrics, key=lambda name: metrics[name]["weighted_f1"])

    # A compact, reproducible demonstration of the held-out evaluation split.
    eval_frame = pd.DataFrame({
        "actual": y_test.to_numpy(),
        "bow_prediction": bow_predictions,
        "tfidf_prediction": tfidf_predictions,
        "clean_text": X_test.to_numpy(),
    })

    artifacts = {
        "models": {
            "Bag of Words + Multinomial Naive Bayes": {
                "vectorizer": bow_vectorizer, "classifier": bow_classifier,
                "feature_type": "Bag of Words",
            },
            "TF-IDF + Logistic Regression": {
                "vectorizer": tfidf_vectorizer, "classifier": tfidf_classifier,
                "feature_type": "TF-IDF",
            },
        },
        "metrics": metrics,
        "labels": labels,
        "best_model_name": best_model_name,
        "dataset_rows": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "test_examples": eval_frame.head(25).to_dict(orient="records"),
        "dataset_name": "BBC News Topic Classification",
    }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifacts, ARTIFACT_PATH, compress=3)

    report_payload = {
        "dataset": artifacts["dataset_name"],
        "rows": artifacts["dataset_rows"],
        "classes": labels,
        "train_rows": artifacts["train_rows"],
        "test_rows": artifacts["test_rows"],
        "best_model": best_model_name,
        "metrics": metrics,
        "split": "80% train / 20% test; stratified; random_state=42",
    }
    with (REPORT_DIR / "evaluation.json").open("w", encoding="utf-8") as file:
        json.dump(report_payload, file, indent=2)
    eval_frame.to_csv(REPORT_DIR / "held_out_predictions.csv", index=False)

    print("\nTRAINING COMPLETE")
    print(f"Dataset rows: {len(df)} | Train: {len(X_train)} | Test: {len(X_test)}")
    print(f"Class labels: {', '.join(labels)}")
    for name, result in metrics.items():
        print(
            f"{name}: accuracy={result['accuracy']:.4f}, "
            f"weighted F1={result['weighted_f1']:.4f}"
        )
    print(f"Selected best model by weighted F1: {best_model_name}")
    print(f"Saved model: {ARTIFACT_PATH}")
    return artifacts


if __name__ == "__main__":
    import sys
    train_and_save(force="--force" in sys.argv)
