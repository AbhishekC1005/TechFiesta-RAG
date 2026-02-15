from pydantic_settings import BaseSettings
from functools import lru_cache


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # Pinecone Configuration
    PINECONE_API_KEY: str
    PINECONE_INDEX_NAME: str = "rag-documents"
    PINECONE_ENVIRONMENT: str = "us-east-1"

    # Cloudinary Configuration
    CLOUDINARY_CLOUD_NAME: str
    CLOUDINARY_API_KEY: str
    CLOUDINARY_API_SECRET: str

    # OpenAI Configuration
    OPENAI_API_KEY: str

    # App Configuration
    APP_HOST: str = "0.0.0.0"
    APP_PORT: int = 8000
    VECTOR_DIMENSION: int = 1536

    class Config:
        env_file = ".env"
        case_sensitive = True


@lru_cache()
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()
