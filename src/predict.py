"""Predict sentiment for new product reviews."""

import argparse

import joblib
import pandas as pd

from src.utils import MODEL_PATH, VECTORIZER_PATH, ensure_dirs


def load_model():
    """Load trained classifier and vectorizer."""
    if not MODEL_PATH.exists() or not VECTORIZER_PATH.exists():
        raise FileNotFoundError(
            "Model not found. Run training first:\n  python main.py train"
        )
    classifier = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    return classifier, vectorizer


def predict_sentiment(review: str) -> dict:
    """Predict sentiment for a single review."""
    classifier, vectorizer = load_model()
    features = vectorizer.transform([review])
    prediction = classifier.predict(features)[0]
    probabilities = classifier.predict_proba(features)[0]
    classes = classifier.classes_

    return {
        "review": review,
        "sentiment": prediction,
        "confidence": float(max(probabilities)),
        "probabilities": dict(zip(classes, probabilities.tolist())),
    }


def predict_batch(reviews: list[str]) -> pd.DataFrame:
    """Predict sentiment for multiple reviews."""
    classifier, vectorizer = load_model()
    features = vectorizer.transform(reviews)
    predictions = classifier.predict(features)
    probas = classifier.predict_proba(features)

    results = []
    for i, review in enumerate(reviews):
        results.append(
            {
                "review": review,
                "sentiment": predictions[i],
                "confidence": float(max(probas[i])),
            }
        )
    return pd.DataFrame(results)


def main():
    parser = argparse.ArgumentParser(description="Predict review sentiment")
    parser.add_argument("review", nargs="?", help="Single review text to classify")
    parser.add_argument("--file", help="CSV file with a 'review' column")
    args = parser.parse_args()

    ensure_dirs()

    if args.file:
        df = pd.read_csv(args.file)
        if "review" not in df.columns:
            raise ValueError("CSV must contain a 'review' column")
        results = predict_batch(df["review"].tolist())
        print("\n=== Batch Predictions ===")
        print(results.to_string(index=False))
    elif args.review:
        result = predict_sentiment(args.review)
        print("\n=== Sentiment Prediction ===")
        print(f"Review    : {result['review']}")
        print(f"Sentiment : {result['sentiment']}")
        print(f"Confidence: {result['confidence']:.2%}")
        print("\nProbabilities:")
        for label, prob in result["probabilities"].items():
            print(f"  {label:10s}: {prob:.2%}")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
