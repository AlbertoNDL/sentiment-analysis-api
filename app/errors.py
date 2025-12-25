from fastapi import Request
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException


def http_exception_handler(request: Request, exc: StarletteHTTPException):
    """
    Handle HTTP exceptions and return a JSON response with error details.
    
    Args:
        request (Request): The incoming HTTP request object.
        exc (StarletteHTTPException): The HTTP exception containing status code and detail message.
    
    Returns:
        JSONResponse: A JSON response with the exception status code and error message in the format {"error": detail}.
    """
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": exc.detail},
    )


def validation_exception_handler(request: Request, exc: RequestValidationError):
    """
    Handle validation errors from request data.
    
    Catches RequestValidationError exceptions and returns a standardized JSON response
    with a 422 Unprocessable Entity status code and detailed error information.
    
    Args:
        request (Request): The incoming HTTP request object.
        exc (RequestValidationError): The validation error exception containing error details.
    
    Returns:
        JSONResponse: A JSON response with status code 422 and error details.
            Content format: {"error": "Validation error", "details": [...]}
    """
    return JSONResponse(
        status_code=422,
        content={"error": "Validation error", "details": exc.errors()},
    )


def generic_exception_handler(request: Request, exc: Exception):
    """
    Handle generic exceptions and return a standardized JSON error response.
    
    This exception handler catches any unhandled exception that occurs during
    request processing and returns a generic error message to the client.
    
    Args:
        request (Request): The incoming HTTP request object.
        exc (Exception): The exception that was raised during request processing.
    
    Returns:
        JSONResponse: A JSON response with HTTP 500 status code and a generic
                     error message indicating an internal server error.
    """
    return JSONResponse(
        status_code=500,
        content={"error": "Internal server error"},
    )
