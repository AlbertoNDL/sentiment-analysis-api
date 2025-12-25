from fastapi import Depends, HTTPException, status
from fastapi.security import APIKeyHeader
from app.config import settings

api_key_header = APIKeyHeader(
    name="X-API-Key",  # IMPORTANTE: literal, no dinámico
    auto_error=False,
    description="Use test API key: super-secret-key"
)

def get_api_key(api_key: str = Depends(api_key_header)) -> str:
    """
    Validate and retrieve the API key from the request header.
    This function checks if the provided API key is valid by comparing it against
    the configured API key in settings. If the API key is missing or invalid,
    an HTTP 401 Unauthorized exception is raised.
    Args:
        api_key (str): The API key extracted from the request header via dependency injection.
    Returns:
        str: The validated API key.
    Raises:
        HTTPException: If the API key is None or does not match the configured API_KEY.
                       Status code: 401 UNAUTHORIZED
                       Detail: "Invalid or missing API key"
    """
    if api_key is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key",
        )

    if api_key != settings.API_KEY:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key",
        )

    return api_key
