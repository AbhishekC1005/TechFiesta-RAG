import fitz  # PyMuPDF
import logging
from typing import List, Dict
import os

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DocumentProcessor:
    """Service for processing PDF documents - text only."""

    def __init__(self, embedding_service):
        """Initialize with embedding service."""
        self.embedding_service = embedding_service

    def process_file(
        self,
        file_bytes: bytes,
        filename: str,
        document_id: str,
        user_id: str,
        cloudinary_url: str
    ) -> List[Dict]:
        """
        Process a PDF file and extract text chunks with embeddings.

        Args:
            file_bytes: File content in bytes
            filename: Original filename
            document_id: Unique document ID
            user_id: User ID for access control
            cloudinary_url: URL of the file in Cloudinary

        Returns:
            List of chunk dictionaries with embeddings and metadata
        """
        if not filename.lower().endswith('.pdf'):
            raise ValueError("Only PDF files are supported")

        return self._process_pdf(file_bytes, filename, document_id, user_id, cloudinary_url)

    def _process_pdf(
        self,
        file_bytes: bytes,
        filename: str,
        document_id: str,
        user_id: str,
        cloudinary_url: str
    ) -> List[Dict]:
        """Process PDF file - extract text chunks from each page."""
        chunks = []

        try:
            pdf_document = fitz.open(stream=file_bytes, filetype="pdf")
            logger.info(f"Processing PDF: {filename} with {len(pdf_document)} pages")

            for page_num in range(len(pdf_document)):
                page = pdf_document[page_num]
                page_number = page_num + 1

                # Extract text from page
                text_content = page.get_text().strip()

                if text_content:
                    # Create text chunk with embedding
                    text_embedding = self.embedding_service.get_text_embedding(text_content)

                    chunk = {
                        "id": f"{document_id}_text_page_{page_number}",
                        "values": text_embedding,
                        "metadata": {
                            "document_id": document_id,
                            "user_id": user_id,
                            "cloudinary_url": cloudinary_url,
                            "filename": filename,
                            "chunk_index": len(chunks),
                            "page_number": page_number,
                            "text_content": text_content[:1000],
                        }
                    }
                    chunks.append(chunk)

            pdf_document.close()
            logger.info(f"Processing complete. Created {len(chunks)} text chunks")
            return chunks

        except Exception as e:
            logger.error(f"Error processing PDF: {e}")
            raise
