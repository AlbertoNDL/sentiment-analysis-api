from slowapi import Limiter
from slowapi.util import get_remote_address
from fastapi import Request

def rate_limit_key(request: Request):
    """
    Generate a rate limit key based on the request's API key or remote address.
        
    Attempts to extract an API key from the request headers. If no API key is
    present, falls back to using the client's remote IP address as the rate
    limit identifier.
        
    Args:
        request (Request): The incoming HTTP request object.
        
    Returns:
        str: The API key from the "X-API-Key" header, or the remote IP address
        if no API key is provided.
    """
    return request.headers.get("X-API-Key") or get_remote_address(request)

limiter = Limiter(key_func=get_remote_address)