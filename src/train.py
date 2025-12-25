import pandas as pd
import joblib

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report

from src.preprocess import process_csv, clean_text
from datetime import datetime
from pathlib import Path

MODEL_PATH = Path("models/sentiment_model.pkl")
MAX_FEATURES = 10000
NGRAM_RANGE = (1, 2)
REPORTS_DIR = Path("reports")
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
REPORT_PATH = REPORTS_DIR / f"classification_report_{timestamp}.txt"

def main():
    """
    Train and evaluate a sentiment analysis model using TF-IDF vectorization and Logistic Regression.
    This function performs the following steps:
    1. Loads and processes training data from a CSV file
    2. Splits the data into training and test sets (80/20 split)
    3. Creates a pipeline combining TF-IDF vectorization with Logistic Regression
    4. Trains the model on the training data
    5. Evaluates the model on the test set, printing accuracy and F1-score
    6. Generates and saves a detailed classification report
    7. Performs 5-fold cross-validation and reports mean/std F1-scores
    8. Saves the trained model to disk
    Returns:
        None
    """
    BASE_DIR = Path(__file__).resolve().parent
    DATA_PATH = BASE_DIR.parent / "data" / "train.csv"
    TEXT_COLUMN = "SentimentText"

    df = process_csv(
        csv_path=DATA_PATH,
        text_column=TEXT_COLUMN,
        output_path="data/processed/train_clean.csv"
    )

    X = df["SentimentText"]
    y = df["Sentiment"]

    # Split train/test
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Pipeline TF-IDF + LogisticRegression
    pipeline = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                max_features=MAX_FEATURES,
                ngram_range=NGRAM_RANGE,
                preprocessor=clean_text
            )
        ),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced"))
    ])

    # Train model
    pipeline.fit(X_train, y_train)

    # Evaluate model
    y_pred = pipeline.predict(X_test)
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print(f"F1-score: {f1_score(y_test, y_pred):.4f}")
    report = classification_report(y_test, y_pred)

    print("\nClassification Report:")
    print(report)

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(report)


    # Cross-validation
    scores = cross_val_score(
        pipeline,
        X,
        y,
        cv=5,
        scoring="f1"
    )

    print(f"CV F1 mean: {scores.mean():.4f}")
    print(f"CV F1 std: {scores.std():.4f}")


    # Save model
    joblib.dump(pipeline, MODEL_PATH)
    print("Model saved to ", MODEL_PATH)


if __name__ == "__main__":
    main()