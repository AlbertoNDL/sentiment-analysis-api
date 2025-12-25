from pathlib import Path
import joblib

from fastapi import FastAPI, Depends, Request
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException

from slowapi import Limiter
from slowapi.middleware import SlowAPIMiddleware
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from app.config import settings
from app.schemas import SentimentRequest, SentimentResponse, SentimentBatchRequest, SentimentBatchResponse, SentimentBatchItem
from app.security import get_api_key
from app.errors import http_exception_handler, validation_exception_handler, generic_exception_handler
from src.preprocess import clean_text

# --------------------------------------------------
# Limiter (rate limit por X-API-Key o IP)
# --------------------------------------------------
def rate_limit_key(request: Request):
    return request.headers.get("X-API-Key") or get_remote_address(request)

limiter = Limiter(key_func=rate_limit_key)

# --------------------------------------------------
# FastAPI app
# --------------------------------------------------
app = FastAPI(
    title="Sentiment Analysis API",
    version="1.0.0",
    description=(
        "Sentiment analysis API.\n\n"
        "### Authentication\n"
        "Use header `X-API-Key`.\n\n"
        "**Test API Key:** `super-secret-key`"
    )
)
app.state.limiter = limiter
app.add_middleware(SlowAPIMiddleware)

# --------------------------------------------------
# Exception handlers
# --------------------------------------------------
app.add_exception_handler(StarletteHTTPException, http_exception_handler)
app.add_exception_handler(RequestValidationError, validation_exception_handler)
app.add_exception_handler(Exception, generic_exception_handler)

@app.exception_handler(RateLimitExceeded)
async def rate_limit_handler(request: Request, exc: RateLimitExceeded):
    """
    Handle rate limit exceeded exceptions.

    This async handler is invoked when a request exceeds the configured rate limit.
    It returns a standardized JSON response indicating that the rate limit has been
    exceeded and instructs the client to retry after some time.

    Args:
        request (Request): The incoming HTTP request that triggered the rate limit.
        exc (RateLimitExceeded): The rate limit exception that was raised.

    Returns:
        JSONResponse: A JSON response with status code 429 (Too Many Requests) and
                      a detail message instructing the client to retry later.
    """
    return JSONResponse(
        status_code=429,
        content={"detail": "Rate limit exceeded. Try again later."}
    )

# --------------------------------------------------
# Load model
# --------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "sentiment_model.pkl"

try:
    model = joblib.load(MODEL_PATH)
except Exception as e:
    raise RuntimeError(f"Error loading model: {e}")

# --------------------------------------------------
# Health check endpoint
# --------------------------------------------------
@app.get("/health", tags=["System"])
async def health():
    """
    Health check endpoint.

    Returns:
        dict: A dictionary containing the health status of the service.
            - status (str): The status of the service, returns "ok" if healthy.
    """
    return {"status": "ok"}

# --------------------------------------------------
# Predict endpoint
# --------------------------------------------------
@app.post(
    f"{settings.API_PREFIX}/predict",
    response_model=SentimentResponse,
    tags=["Inference"],
)
@limiter.limit("10/minute")
async def predict(
    request: Request,
    payload: SentimentRequest,
    api_key: str = Depends(get_api_key),
):
    """
    Predict sentiment for a given text input.
    This endpoint performs sentiment analysis on the provided text by:
    1. Cleaning the input text
    2. Using the model to generate probability predictions
    3. Determining the sentiment label and confidence score
    Args:
        request (Request): The HTTP request object.
        payload (SentimentRequest): Request payload containing the text to analyze.
        api_key (str): API key for authentication, automatically extracted via dependency injection.
    Returns:
        SentimentResponse: Response object containing:
            - sentiment (str): The predicted sentiment label ("positive" or "negative")
            - confidence (float): The confidence score (probability) of the prediction
    Raises:
        HTTPException: If the API key is invalid or missing.
    Note:
        - Logs successful predictions with sentiment information
        - Requires valid API key authentication
    """
    cleaned = clean_text(payload.text)

    probabilities = model.predict_proba([cleaned])[0]
    positive = float(probabilities[1])
    negative = float(probabilities[0])

    sentiment = "positive" if positive >= negative else "negative"
    confidence = max(positive, negative)

    return SentimentResponse(
        sentiment=sentiment,
        confidence=confidence,
    )

# --------------------------------------------------
# Predict (batch) endpoint
# --------------------------------------------------
@app.post(
    f"{settings.API_PREFIX}/predict-batch",
    response_model=SentimentBatchResponse,
    tags=["Inference"],
)
@limiter.limit("5/minute")
async def predict_batch(
    request: Request,
    payload: SentimentBatchRequest,
    api_key: str = Depends(get_api_key),
):
    """
    Predict sentiment for a batch of texts.

    - Cleans all input texts
    - Runs a single batch inference
    - Returns sentiment and confidence per item
    """
    cleaned_texts = [clean_text(text) for text in payload.texts]

    probabilities = model.predict_proba(cleaned_texts)

    results = []
    for probs in probabilities:
        positive = float(probs[1])
        negative = float(probs[0])

        sentiment = "positive" if positive >= negative else "negative"
        confidence = max(positive, negative)

        results.append(
            SentimentBatchItem(
                sentiment=sentiment,
                confidence=confidence,
            )
        )

    return SentimentBatchResponse(results=results)