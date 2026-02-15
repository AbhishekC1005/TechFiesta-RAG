# RAG API with OpenAI Embeddings

A FastAPI-based RAG (Retrieval-Augmented Generation) API that uses OpenAI's embedding models for text, Pinecone as a vector database, and Cloudinary for file storage.

## Features

- **Text Embeddings**: Uses OpenAI (`text-embedding-3-small`) for high-quality text representations.
- **Vector Storage**: Pinecone vector database for efficient similarity search.
- **File Storage**: Cloudinary for storing original PDF documents.
- **Access Control**: User-based filtering ensures users only access their own documents.
- **Document Support**: PDFs (text extraction only).
- **4 REST Endpoints**: Upload, Process, Query, Delete.

## Architecture

1. **Upload**: PDF -> Cloudinary.
2. **Process**: Cloudinary -> Text Extraction -> OpenAI Embedding -> Pinecone (with metadata).
3. **Query**: Text Query -> OpenAI Embedding -> Pinecone Search (filtered by user) -> Text Chunks.

## Prerequisites

- Python 3.8+
- OpenAI API Key
- Pinecone API Key
- Cloudinary Account

## Setup

1. **Clone and Setup Virtual Env**:
   ```bash
   python -m venv venv
   # Windows: venv\Scripts\activate
   # Linux/Mac: source venv/bin/activate
   ```

2. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Environment Variables**:
   Create a `.env` file:
   ```env
   PINECONE_API_KEY=your_key
   PINECONE_INDEX_NAME=rag-documents
   PINECONE_ENVIRONMENT=us-east-1
   
   CLOUDINARY_CLOUD_NAME=your_cloud
   CLOUDINARY_API_KEY=your_key
   CLOUDINARY_API_SECRET=your_secret
   
   OPENAI_API_KEY=your_openai_key
   ```

## Running the API

```bash
python main.py
```
Access at: `http://localhost:8000/docs`

## API Usage

### 1. Upload (`POST /upload`)
Upload a PDF to Cloudinary. Returns a `cloudinary_url`.

### 2. Process (`POST /process`)
Extract text and generate embeddings.
- `cloudinary_url`: From upload step.
- `user_id`: Your unique user ID.

### 3. Query (`POST /query`)
Search your documents.
- `query`: "What is X?"
- `user_id`: Must match processing user ID.

### 4. Delete (`DELETE /delete/{id}`)
Remove a document's embeddings.
