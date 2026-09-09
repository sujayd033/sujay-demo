"""Train a sentiment classification model on product reviews."""

import argparse

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.preprocess import preprocess_review
from src.utils import MODEL_PATH, SAMPLE_DATA, VECTORIZER_PATH, ensure_dirs


def load_data(path=SAMPLE_DATA) -> pd.DataFrame:
    """Load and validate review dataset."""
    df = pd.read_csv(path)
    required = {"review", "sentiment"}
    if not required.issubset(df.columns):
        raise ValueError(f"Dataset must contain columns: {required}")
    return df.dropna(subset=["review", "sentiment"])


def build_pipeline() -> Pipeline:
    """Create TF-IDF + Logistic Regression pipeline."""
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    preprocessor=preprocess_review,
                    max_features=5000,
                    ngram_range=(1, 2),
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )


def plot_confusion_matrix(y_true, y_pred, labels, output_path):
    """Save confusion matrix visualization."""
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
    )
    plt.title("Confusion Matrix — Sentiment Classification")
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def train(test_size: float = 0.2, random_state: int = 42):
    """Train model and save artifacts."""
    ensure_dirs()

    df = load_data()
    X = df["review"]
    y = df["sentiment"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    print("\n=== Sentiment Analysis — Training Results ===")
    print(f"Training samples : {len(X_train)}")
    print(f"Test samples     : {len(X_test)}")
    print(f"Accuracy         : {accuracy:.2%}\n")
    print(classification_report(y_test, y_pred))

    labels = sorted(y.unique())
    plot_confusion_matrix(
        y_test,
        y_pred,
        labels,
        output_path=str(MODEL_PATH.parent / "confusion_matrix.png"),
    )

    joblib.dump(pipeline.named_steps["classifier"], MODEL_PATH)
    joblib.dump(pipeline.named_steps["tfidf"], VECTORIZER_PATH)

    print(f"Model saved to     : {MODEL_PATH}")
    print(f"Vectorizer saved to: {VECTORIZER_PATH}")
    print(f"Confusion matrix   : {MODEL_PATH.parent / 'confusion_matrix.png'}")

    return pipeline


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train sentiment analysis model")
    parser.add_argument("--test-size", type=float, default=0.2)
    args = parser.parse_args()
    train(test_size=args.test_size)
