from pydantic import BaseModel, Field
from typing import List

class SentimentRequest(BaseModel):
    """
    Pydantic model for sentiment analysis request.

    Attributes:
        text (str): The input text to be analyzed for sentiment.
            Must be between 3 and 5000 characters in length.
    """
    text: str = Field(
        min_length=3,
        max_length=5000,
        description="Text to analyze",
        example="I really love this product!"
    )


class SentimentResponse(BaseModel):
    """
    Response model for sentiment analysis predictions.

    Attributes:
        sentiment (str): The predicted sentiment classification.
            Examples: "positive", "negative"
        confidence (float): The confidence score of the prediction.
            A value between 0.0 and 1.0 (inclusive), where 1.0 represents
            maximum confidence in the prediction.
    """
    sentiment: str = Field(
        description="Predicted sentiment",
        examples=["positive", "negative"]
    )
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="Prediction confidence"
    )

class SentimentBatchRequest(BaseModel):
    """
    Schema for batch sentiment analysis requests.

    Attributes:
        texts: A non-empty list of text strings to be analyzed for sentiment.
               Must contain at least one item.
    """
    texts: List[str] = Field(
        min_items=1,
        description="List of texts to analyze",
        example=[
            "I really love this product!",
            "This is terrible",
            "It works fine"
        ]
    )


class SentimentBatchItem(BaseModel):
    """
    Represents a single sentiment analysis result in a batch operation.

    Attributes:
        sentiment (str): The predicted sentiment label (e.g., 'positive', 'negative', 'neutral').
        confidence (float): The confidence score of the prediction, typically a value between 0.0 and 1.0.
    """
    sentiment: str
    confidence: float


class SentimentBatchResponse(BaseModel):
    """
    Response model for batch sentiment analysis operations.

    This model encapsulates the results of processing multiple sentiment analysis requests
    in a single batch operation.

    Attributes:
        results (List[SentimentBatchItem]): A list of sentiment analysis results, where each
            item corresponds to a single input from the batch request. Each item contains the
            sentiment prediction and associated metadata for its corresponding input.

    Example:
        >>> response = SentimentBatchResponse(
        ...     results=[
        ...         SentimentBatchItem(text="Great product!", sentiment="positive", confidence=0.95),
        ...         SentimentBatchItem(text="Terrible experience", sentiment="negative", confidence=0.87)
        ...     ]
        ... )
    """
    results: List[SentimentBatchItem]
