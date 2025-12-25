# Sentiment Analysis API (NLP)

Binary sentiment analysis API (positive / negative) built with **FastAPI** and a **classic Machine Learning model (TF-IDF + Logistic Regression)**.

The project covers the complete lifecycle of an applied ML system:
- data preparation
- model training and validation
- model persistence
- deployment as a REST API

---

## Quick Start

- .\venv\Scripts\Activate.ps1
- pip install -r requirements.txt
- uvicorn app.main:app --reload
- pytest

## Features

- Sentiment classification for short text (tweets / sentences)
- NLP pipeline with **TF-IDF + n-grams**
- Model trained and validated using **F1-score**
- REST API built with **FastAPI**
- Input validation with **Pydantic**
- Automatic documentation (`/docs`)
- Health check endpoint

---

## Dataset

Sentiment analysis dataset with the following columns:

| Column           | Description |
|------------------|-------------|
| `Sentiment`      | Binary label (0 = negative, 1 = positive) |
| `SentimentText`  | Input text |

The dataset is cleaned and normalized before training.

---

## Model

### Pipeline
- **Preprocessing**: text cleaning
- **Vectorization**: TF-IDF  
  - `max_features=10000`
  - `ngram_range=(1, 2)`
- **Classifier**: Logistic Regression

### Metrics (test set)
Accuracy: 0.77  
F1-score: 0.79

### Cross-validation
CV F1 mean: 0.79  
CV F1 std: 0.01

The final model is saved as:
models/sentiment_model.pkl

---

## Project Structure

ml-inference-api/  
├─ app/  
│ ├─ main.py  
│ └─ schemas.py  
├─ src/  
│ ├─ preprocess.py  
│ └─ train.py  
├─ data/  
├─ models/  
│ └─ sentiment_model.pkl  
├─ reports/  
├─ tests/  
├─ venv/  
├─ README.md  
└─ requirements.txt  

---

## Installation and Execution

- Create virtual environment

  python -m venv venv  
  .\venv\Scripts\Activate.ps1  

- Install dependencies  
  pip install -r requirements.txt  

- Train the model  
  python -m src.train  

  Generating the file models/sentiment_model.pkl

- Run the API  
  uvicorn app.main:app --reload  

  The API will be available at:  
  http://127.0.0.1:8000  

  Interactive documentation:  
  http://127.0.0.1:8000/docs  

## API Usage

Test API Key (local): super-secret-key  
Header: X-API-Key

- Prediction endpoint

    POST /predict

    Request  
    {
      "text": "I really love this product!"
    }

    Response  
    {
      "sentiment": "positive",
      "confidence": 0.87
    }

- Batch prediction endpoint

    POST /predict-batch

    Request  
    {
      "texts": [
        "I really love this product!",
        "This is terrible",
        "It works fine"
      ]
    }

    Response  
    {
      "results":
      [
        {
          "sentiment": "positive",
          "confidence": 0.8541079430238173
        },
        {
          "sentiment": "negative",
          "confidence": 0.8903428090255677
        },
        {
          "sentiment": "positive",
          "confidence": 0.9262679873020745
        }
      ]
    }

- Health check

    GET /health

    {
      "status": "ok"
    }

## Technologies Used

Python 3.11  
pandas  
scikit-learn  
FastAPI  
Pydantic  
joblib  
Uvicorn  

## Possible Improvements

- Add automated tests
- Dockerize the application
- Compare with more advanced models (SVM, transformers)
- Logging and monitoring

## Author

Alberto Nadal López  
Project developed as part of a professional transition towards a Machine Learning Engineer role, applying engineering best practices and applied ML principles.
