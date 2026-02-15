from pinecone import Pinecone, ServerlessSpec
from pinecone import __version__ as pinecone_version
from config import get_settings
from typing import List, Dict, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class PineconeService:
    """Service for interacting with Pinecone vector database."""

    def __init__(self):
        """Initialize Pinecone client and ensure index exists."""
        settings = get_settings()
        self.api_key = settings.PINECONE_API_KEY
        self.index_name = settings.PINECONE_INDEX_NAME
        self.dimension = settings.VECTOR_DIMENSION
        self.environment = settings.PINECONE_ENVIRONMENT

        # Initialize Pinecone client
        self.pc = Pinecone(api_key=self.api_key)

        # Ensure index exists
        self._ensure_index_exists()

        # Get index reference
        self.index = self.pc.Index(self.index_name)
        logger.info(f"Connected to Pinecone index: {self.index_name}")

    def _ensure_index_exists(self):
        """Create index if it doesn't exist."""
        try:
            # Check if index exists
            existing_indexes = self.pc.list_indexes()
            index_names = [index.name for index in existing_indexes]

            if self.index_name not in index_names:
                logger.info(f"Creating new Pinecone index: {self.index_name}")

                # Create index with serverless spec
                self.pc.create_index(
                    name=self.index_name,
                    dimension=self.dimension,
                    metric="cosine",
                    spec=ServerlessSpec(
                        cloud="aws",
                        region=self.environment
                    )
                )
                logger.info(f"Index '{self.index_name}' created successfully")
            else:
                logger.info(f"Index '{self.index_name}' already exists")

        except Exception as e:
            logger.error(f"Error ensuring index exists: {e}")
            raise

    def upsert_vectors(self, vectors: List[Dict], namespace: str = "default") -> bool:
        """
        Upsert vectors to Pinecone.

        Args:
            vectors: List of vector dictionaries with 'id', 'values', and 'metadata'
            namespace: Namespace to store vectors in

        Returns:
            True if successful
        """
        try:
            logger.info(f"Upserting {len(vectors)} vectors to namespace '{namespace}'")

            # Batch upserts in groups of 100
            batch_size = 100
            for i in range(0, len(vectors), batch_size):
                batch = vectors[i:i + batch_size]
                self.index.upsert(vectors=batch, namespace=namespace)
                logger.info(f"Upserted batch {i//batch_size + 1} ({len(batch)} vectors)")

            logger.info(f"Successfully upserted all {len(vectors)} vectors")
            return True

        except Exception as e:
            logger.error(f"Error upserting vectors: {e}")
            raise

    def query_vectors(
        self,
        query_vector: List[float],
        user_id: str,
        top_k: int = 5,
        namespace: str = "default"
    ) -> List[Dict]:
        """
        Query vectors with user-based access control filter.

        Args:
            query_vector: The query embedding vector
            user_id: User ID for access control (filters results)
            top_k: Number of results to return
            namespace: Namespace to query

        Returns:
            List of matching vectors with scores and metadata
        """
        try:
            logger.info(f"Querying vectors for user: {user_id}, top_k: {top_k}")

            # Query with metadata filter for access control
            results = self.index.query(
                vector=query_vector,
                top_k=top_k,
                namespace=namespace,
                filter={"user_id": {"$eq": user_id}},
                include_metadata=True
            )

            logger.info(f"Query returned {len(results.matches)} results")
            return results.matches

        except Exception as e:
            logger.error(f"Error querying vectors: {e}")
            raise

    def delete_vectors_by_document(
        self,
        document_id: str,
        namespace: str = "default"
    ) -> int:
        """
        Delete all vectors for a specific document.

        Args:
            document_id: Document ID to delete
            namespace: Namespace to delete from

        Returns:
            Number of vectors deleted
        """
        try:
            logger.info(f"Deleting vectors for document: {document_id}")

            # Delete by metadata filter
            self.index.delete(filter={"document_id": {"$eq": document_id}}, namespace=namespace)
            logger.info(f"Deleted vectors for document: {document_id}")
            
            return 1 # Return 1 to indicate success, as exact count is not available in delete-by-filter

        except Exception as e:
            logger.error(f"Error deleting vectors: {e}")
            raise

    def delete_vectors_by_user(
        self,
        user_id: str,
        namespace: str = "default"
    ) -> bool:
        """
        Delete all vectors for a specific user.

        Args:
            user_id: User ID to delete
            namespace: Namespace to delete from

        Returns:
            True if successful
        """
        try:
            logger.info(f"Deleting all vectors for user: {user_id}")

            self.index.delete(
                filter={"user_id": {"$eq": user_id}},
                namespace=namespace
            )

            logger.info(f"Deleted all vectors for user: {user_id}")
            return True

        except Exception as e:
            logger.error(f"Error deleting user vectors: {e}")
            raise

    def get_index_stats(self) -> Dict:
        """Get statistics about the index."""
        try:
            stats = self.index.describe_index_stats()
            return {
                "total_vectors": stats.total_vector_count,
                "dimension": stats.dimension,
                "index_fullness": stats.index_fullness if hasattr(stats, 'index_fullness') else None
            }
        except Exception as e:
            logger.error(f"Error getting index stats: {e}")
            raise

    def fetch_vector(self, vector_id: str, namespace: str = "default") -> Optional[Dict]:
        """Fetch a specific vector by ID."""
        try:
            result = self.index.fetch(ids=[vector_id], namespace=namespace)
            return result.vectors.get(vector_id)
        except Exception as e:
            logger.error(f"Error fetching vector: {e}")
            return None
