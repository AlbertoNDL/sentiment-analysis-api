from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    """
    Settings configuration class for the API.
    This class defines the core configuration parameters for the application,
    including API versioning, authentication, and environment variable loading.
    Attributes:
        API_PREFIX (str): The API version prefix used in all route paths. Defaults to "/v1".
        API_KEY_NAME (str): The HTTP header name for API key authentication. Defaults to "X-API-Key".
        API_KEY (str): The secret API key used for request validation. Defaults to "super-secret-key".
    Config:
        env_file (str): Path to the environment file (.env) for loading configuration from file.
    """
    API_PREFIX: str = "/v1"
    API_KEY_NAME: str = "X-API-Key"
    API_KEY: str = "super-secret-key"

    class Config:
        env_file = ".env"

settings = Settings()
