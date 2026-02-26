"""
FastAPI routes for the RAG application.
"""
from fastapi import APIRouter, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from pathlib import Path
import aiofiles

from app.models.schemas import (
    QueryRequest,
    QueryResponse,
    DocumentUploadResponse,
    HealthResponse
)
from app.services.pdf_processor import PDFProcessor
from app.services.vector_store import VectorStore
from app.services.rag_service import RAGService
from app.core.config import settings
from app.core.logger import setup_logger

logger = setup_logger(__name__)

# Initialize services
vector_store = VectorStore()
rag_service = RAGService(vector_store=vector_store)
pdf_processor = PDFProcessor()

# Create router
router = APIRouter()


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy",
        message="RAG service is running",
        version=settings.api_version
    )


@router.post("/upload", response_model=DocumentUploadResponse)
async def upload_document(file: UploadFile = File(...)):
    """
    Upload and process a PDF document.
    
    Args:
        file: PDF file to upload
        
    Returns:
        Upload response with processing information
    """
    # Validate file type
    if not file.filename.endswith('.pdf'):
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are supported"
        )
    
    try:
        # Save uploaded file
        file_path = settings.data_dir / file.filename
        
        async with aiofiles.open(file_path, 'wb') as f:
            content = await file.read()
            await f.write(content)
        
        logger.info(f"Saved uploaded file: {file_path}")
        
        # Process PDF
        chunks = pdf_processor.process_pdf(file_path)
        
        if not chunks:
            raise HTTPException(
                status_code=400,
                detail="No text could be extracted from the PDF"
            )
        
        # Add to vector store
        chunks_added = vector_store.add_documents(chunks)
        
        logger.info(f"Processed {chunks_added} chunks from {file.filename}")
        
        return DocumentUploadResponse(
            message="Document processed successfully",
            document_name=file.filename,
            chunks_processed=chunks_added,
            collection_name=settings.collection_name
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error processing document: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Error processing document: {str(e)}"
        )


@router.post("/query", response_model=QueryResponse)
async def query_rag(request: QueryRequest):
    """
    Query the RAG system.
    
    Args:
        request: Query request with question and parameters
        
    Returns:
        Query response with answer and sources
    """
    try:
        result = rag_service.query(
            query=request.query,
            top_k=request.top_k
        )
        
        return QueryResponse(**result)
        
    except Exception as e:
        logger.error(f"Error processing query: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Error processing query: {str(e)}"
        )


@router.get("/collection/info")
async def get_collection_info():
    """Get information about the vector store collection."""
    try:
        info = vector_store.get_collection_info()
        return JSONResponse(content=info)
    except Exception as e:
        logger.error(f"Error getting collection info: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Error getting collection info: {str(e)}"
        )


@router.delete("/collection/reset")
async def reset_collection():
    """Reset the collection (delete all documents)."""
    try:
        success = vector_store.delete_collection()
        if success:
            return JSONResponse(
                content={"message": "Collection reset successfully"}
            )
        else:
            raise HTTPException(
                status_code=500,
                detail="Failed to reset collection"
            )
    except Exception as e:
        logger.error(f"Error resetting collection: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Error resetting collection: {str(e)}"
        )
