# RAG Learning - Professional RAG System

A professional Retrieval-Augmented Generation (RAG) system built with FastAPI, ChromaDB, and HuggingFace models.

## Features

- **PDF Processing**: Extract and chunk text from PDF documents
- **Vector Storage**: Persistent ChromaDB for document embeddings
- **Text Chunking**: Intelligent chunking with configurable size and overlap
- **HuggingFace Models**: Uses SentenceTransformers for embeddings and T5 for generation
- **FastAPI Endpoints**: RESTful API for document upload and querying
- **Professional Structure**: Clean, modular codebase with proper error handling

## Project Structure

```
RAG-learning/
├── app/
│   ├── api/
│   │   └── routes.py          # FastAPI routes
│   ├── core/
│   │   ├── config.py          # Configuration management
│   │   └── logger.py          # Logging setup
│   ├── models/
│   │   └── schemas.py         # Pydantic models
│   └── services/
│       ├── pdf_processor.py   # PDF extraction and chunking
│       ├── vector_store.py    # ChromaDB management
│       └── rag_service.py     # RAG pipeline
├── data/                      # Uploaded PDF files
├── chroma_db/                 # ChromaDB persistent storage
├── main.py                    # FastAPI application entry point
├── requirements.txt           # Python dependencies
├── .env.example              # Environment variables template
└── README.md                 # This file
```

## Installation

1. **Clone the repository** (if applicable)

2. **Create a virtual environment**:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**:
```bash
pip install -r requirements.txt
```

4. **Set up environment variables**:
   - Copy `.env.example` to `.env` (or create `.env` manually)
   - Edit `.env` with your preferred settings
   - Default settings work out of the box, but you can customize:
     - Embedding model name
     - LLM model name
     - Chunk size and overlap
     - API host and port

## Configuration

Edit the `.env` file to configure:

- **Embedding Model**: `EMBEDDING_MODEL_NAME` (default: `sentence-transformers/all-MiniLM-L6-v2`)
- **LLM Model**: `LLM_MODEL_NAME` (default: `google/flan-t5-base`)
- **ChromaDB Path**: `CHROMA_DB_PATH` (default: `./chroma_db`)
- **Chunking**: `CHUNK_SIZE` and `CHUNK_OVERLAP`
- **API**: `API_HOST` and `API_PORT`

## Usage

### Start the API Server

```bash
python main.py
```

Or using uvicorn directly:

```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

The API will be available at `http://localhost:8000`

### API Endpoints

#### 1. Health Check
```bash
GET /api/v1/health
```

#### 2. Upload PDF Document
```bash
POST /api/v1/upload
Content-Type: multipart/form-data

# Using curl:
curl -X POST "http://localhost:8000/api/v1/upload" \
  -F "file=@document.pdf"
```

#### 3. Query RAG System
```bash
POST /api/v1/query
Content-Type: application/json

{
  "query": "What is the main topic of the document?",
  "top_k": 3
}
```

#### 4. Get Collection Info
```bash
GET /api/v1/collection/info
```

#### 5. Reset Collection
```bash
DELETE /api/v1/collection/reset
```

### API Documentation

Interactive API documentation is available at:
- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`

## Example Usage

### Python Client Example

```python
import requests

# Upload a PDF
with open("document.pdf", "rb") as f:
    response = requests.post(
        "http://localhost:8000/api/v1/upload",
        files={"file": f}
    )
print(response.json())

# Query the RAG system
query_response = requests.post(
    "http://localhost:8000/api/v1/query",
    json={
        "query": "What is the main topic?",
        "top_k": 3
    }
)
print(query_response.json())
```

## How It Works

1. **Document Upload**: PDF files are uploaded and processed
2. **Text Extraction**: Text is extracted from each page
3. **Chunking**: Text is split into chunks with overlap
4. **Embedding**: Chunks are embedded using HuggingFace SentenceTransformers
5. **Storage**: Embeddings are stored in ChromaDB with metadata
6. **Query**: User queries are embedded and similar chunks are retrieved
7. **Generation**: Retrieved context is used with LLM to generate answers

## Technologies

- **FastAPI**: Modern web framework for building APIs
- **ChromaDB**: Vector database with persistence
- **HuggingFace Transformers**: Pre-trained models for embeddings and generation
- **PyPDF2**: PDF text extraction
- **Pydantic**: Data validation
- **Uvicorn**: ASGI server

## Notes

- First run will download HuggingFace models (may take time)
- ChromaDB data persists in the `chroma_db/` directory
- PDF files are stored in the `data/` directory
- Adjust `CHUNK_SIZE` and `CHUNK_OVERLAP` based on your document types

## License

MIT
