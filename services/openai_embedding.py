import logging
from typing import List
from openai import OpenAI
from config import get_settings

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class OpenAIEmbeddingService:
    """Service for generating OpenAI embeddings for text."""

    def __init__(self):
        """Initialize OpenAI client."""
        settings = get_settings()
        self.client = OpenAI(api_key=settings.OPENAI_API_KEY)
        self.model = "text-embedding-3-small"
        logger.info(f"OpenAI Embedding Service initialized with model: {self.model}")

    def get_text_embedding(self, text: str) -> List[float]:
        """
        Generate OpenAI embedding for text.

        Args:
            text: Input text string

        Returns:
            List of float values representing the embedding vector
        """
        try:
            # Limit text to 8000 tokens for API
            text = text[:8000]
            response = self.client.embeddings.create(
                model=self.model,
                input=text
            )
            embedding = response.data[0].embedding
            return embedding
        except Exception as e:
            logger.error(f"Error generating text embedding: {e}")
            raise
