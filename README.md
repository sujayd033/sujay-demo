# Sentiment Analysis on Product Reviews

A machine learning project that classifies product reviews as **positive**, **negative**, or **neutral** using TF-IDF vectorization and Logistic Regression.

## Project Structure

```
ml project 01/
├── data/
│   └── sample_reviews.csv      # Sample labeled review dataset
├── models/                     # Saved model artifacts (after training)
├── src/
│   ├── preprocess.py           # Text cleaning & lemmatization
│   ├── train.py                # Model training pipeline
│   ├── predict.py              # Inference on new reviews
│   └── utils.py                # Shared paths & helpers
├── main.py                     # CLI entry point
├── requirements.txt
└── README.md
```

## Setup

```bash
pip install -r requirements.txt
```

## Usage

### 1. Train the model

```bash
python main.py train
```

This will:
- Load reviews from `data/sample_reviews.csv`
- Preprocess text (clean, tokenize, lemmatize)
- Train a TF-IDF + Logistic Regression classifier
- Print accuracy and classification report
- Save the model to `models/` and a confusion matrix plot

### 2. Predict sentiment

**Single review:**
```bash
python main.py predict "This product is amazing, best purchase ever!"
```

**Batch from CSV:**
```bash
python main.py predict --file data/sample_reviews.csv
```

## How It Works

1. **Preprocessing** — Reviews are lowercased, stripped of special characters, and filtered with English stopword removal.
2. **Feature extraction** — TF-IDF vectors capture important unigrams and bigrams (up to 5000 features).
3. **Classification** — Logistic Regression with balanced class weights handles positive/negative/neutral labels.
4. **Evaluation** — Train/test split with stratification; metrics include accuracy, precision, recall, and F1-score.

## Extending the Project

- Replace `data/sample_reviews.csv` with a larger dataset (e.g., Amazon reviews)
- Try other classifiers: Naive Bayes, SVM, or fine-tuned transformers
- Add a web UI with Flask or Streamlit for interactive predictions
- Implement aspect-based sentiment analysis (e.g., sentiment toward "battery life" vs "design")

## Requirements

- Python 3.9+
- pandas, scikit-learn, matplotlib, seaborn, joblib
