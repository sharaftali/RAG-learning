"""
Pydantic models for API request/response validation.
"""
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any


class QueryRequest(BaseModel):
    """Request model for querying the RAG system."""
    query: str = Field(..., description="The question or query to search for", min_length=1)
    top_k: int = Field(default=3, description="Number of top documents to retrieve", ge=1, le=10)
    
    class Config:
        json_schema_extra = {
            "example": {
                "query": "What is the main topic of the document?",
                "top_k": 3
            }
        }


class QueryResponse(BaseModel):
    """Response model for RAG queries."""
    query: str
    answer: str
    sources: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="List of source documents with metadata"
    )
    metadata: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Additional metadata about the query"
    )
    
    class Config:
        json_schema_extra = {
            "example": {
                "query": "What is the main topic?",
                "answer": "The main topic is...",
                "sources": [
                    {
                        "content": "Document excerpt...",
                        "page": 1,
                        "score": 0.85
                    }
                ]
            }
        }


class DocumentUploadResponse(BaseModel):
    """Response model for document upload."""
    message: str
    document_name: str
    chunks_processed: int
    collection_name: str
    
    class Config:
        json_schema_extra = {
            "example": {
                "message": "Document processed successfully",
                "document_name": "example.pdf",
                "chunks_processed": 15,
                "collection_name": "pdf_documents"
            }
        }


class HealthResponse(BaseModel):
    """Response model for health check."""
    status: str
    message: str
    version: str
    
    class Config:
        json_schema_extra = {
            "example": {
                "status": "healthy",
                "message": "Service is running",
                "version": "1.0.0"
            }
        }
