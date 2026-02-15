from fastapi import FastAPI, File, UploadFile, HTTPException, Form
from fastapi.middleware.cors import CORSMiddleware
from typing import Optional
import uuid
import logging

from config import get_settings
from models.schemas import (
    UploadResponse, ProcessRequest, ProcessResponse,
    QueryRequest, QueryResponse, DeleteResponse, ChunkResult
)
from services.openai_embedding import OpenAIEmbeddingService
from services.cloudinary_service import CloudinaryService
from services.vector_store import PineconeService
from services.document_processor import DocumentProcessor

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

app = FastAPI(
    title="RAG API - Text Only",
    description="Text-only RAG using OpenAI embeddings and Pinecone",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

embedding_service: Optional[OpenAIEmbeddingService] = None
cloudinary_service: Optional[CloudinaryService] = None
pinecone_service: Optional[PineconeService] = None
document_processor: Optional[DocumentProcessor] = None


@app.on_event("startup")
async def startup_event():
    """Initialize services."""
    global embedding_service, cloudinary_service, pinecone_service, document_processor

    logger.info("Initializing services...")
    embedding_service = OpenAIEmbeddingService()
    cloudinary_service = CloudinaryService()
    pinecone_service = PineconeService()
    document_processor = DocumentProcessor(embedding_service)
    logger.info("Services initialized!")


@app.get("/")
async def root():
    return {
        "message": "RAG API - Text Only",
        "endpoints": {
            "upload": "POST /upload - Upload PDF",
            "process": "POST /process - Process and create embeddings",
            "query": "POST /query - Search documents",
            "delete": "DELETE /delete/{document_id} - Delete document"
        }
    }


@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "services": {
            "embedding": embedding_service is not None,
            "cloudinary": cloudinary_service is not None,
            "pinecone": pinecone_service is not None
        }
    }


@app.post("/upload", response_model=UploadResponse)
async def upload_file(file: UploadFile = File(...)):
    """Upload PDF file to Cloudinary."""
    try:
        if not file.filename.lower().endswith('.pdf'):
            raise HTTPException(status_code=400, detail="Only PDF files are supported")

        file_content = await file.read()
        if len(file_content) == 0:
            raise HTTPException(status_code=400, detail="Empty file")

        upload_result = cloudinary_service.upload_file(file_content, file.filename)
        if not upload_result.get("success"):
            raise HTTPException(status_code=500, detail="Upload failed")

        document_id = str(uuid.uuid4())
        logger.info(f"File uploaded: {document_id}")

        return UploadResponse(
            success=True,
            message="File uploaded successfully",
            document_id=document_id,
            cloudinary_url=upload_result["url"],
            filename=file.filename
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Upload error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/process", response_model=ProcessResponse)
async def process_document(
    cloudinary_url: str = Form(...),
    user_id: str = Form(...),
    filename: str = Form(default="document.pdf")
):
    """Process PDF and create embeddings."""
    try:
        document_id = str(uuid.uuid4())

        file_bytes = cloudinary_service.download_file(cloudinary_url)
        logger.info(f"Processing: {filename}")

        chunks = document_processor.process_file(
            file_bytes=file_bytes,
            filename=filename,
            document_id=document_id,
            user_id=user_id,
            cloudinary_url=cloudinary_url
        )

        if not chunks:
            raise HTTPException(status_code=400, detail="No content extracted")

        pinecone_service.upsert_vectors(chunks, namespace=user_id)
        logger.info(f"Processed: {document_id}, {len(chunks)} chunks")

        return ProcessResponse(
            success=True,
            message=f"Created {len(chunks)} chunks",
            document_id=document_id,
            chunks_created=len(chunks)
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Process error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/query", response_model=QueryResponse)
async def query_documents(request: QueryRequest):
    """Query documents."""
    try:
        logger.info(f"Query: {request.query}")

        query_embedding = embedding_service.get_text_embedding(request.query)
        results = pinecone_service.query_vectors(
            query_vector=query_embedding,
            user_id=request.user_id,
            top_k=request.top_k,
            namespace=request.user_id
        )

        formatted_results = [
            ChunkResult(
                score=match.score,
                text=match.metadata.get("text_content"),
                page_number=match.metadata.get("page_number"),
                metadata={
                    "document_id": match.metadata.get("document_id"),
                    "filename": match.metadata.get("filename")
                }
            )
            for match in results
        ]

        return QueryResponse(
            success=True,
            query=request.query,
            user_id=request.user_id,
            results=formatted_results,
            total_results=len(formatted_results)
        )

    except Exception as e:
        logger.error(f"Query error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/delete/{document_id}", response_model=DeleteResponse)
async def delete_document(document_id: str, user_id: str):
    """Delete document."""
    try:
        deleted_count = pinecone_service.delete_vectors_by_document(
            document_id=document_id,
            namespace=user_id
        )

        return DeleteResponse(
            success=True,
            message="Deleted successfully",
            deleted_chunks=deleted_count
        )

    except Exception as e:
        logger.error(f"Delete error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    settings = get_settings()
    uvicorn.run("main:app", host=settings.APP_HOST, port=settings.APP_PORT, reload=True)
