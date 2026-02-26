"""
Configuration management for the RAG application.
"""
from pydantic_settings import BaseSettings
from typing import Optional
import os
from pathlib import Path


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""
    
    # HuggingFace Model Configuration
    embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    llm_model_name: str = "google/flan-t5-base"
    
    # ChromaDB Configuration
    chroma_db_path: str = "./chroma_db"
    collection_name: str = "pdf_documents"
    
    # Chunking Configuration
    chunk_size: int = 1000
    chunk_overlap: int = 200
    
    # API Configuration
    api_host: str = "0.0.0.0"
    api_port: int = 8001
    api_title: str = "RAG Learning API"
    api_version: str = "1.0.0"
    
    # Logging
    log_level: str = "INFO"
    
    # Project paths
    project_root: Path = Path(__file__).parent.parent.parent
    data_dir: Path = project_root / "data"
    chroma_db_dir: Path = project_root / "chroma_db"
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False
        
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # Ensure directories exist
        self.data_dir.mkdir(exist_ok=True)
        self.chroma_db_dir.mkdir(exist_ok=True)
        # Update chroma_db_path to use absolute path
        if not os.path.isabs(self.chroma_db_path):
            self.chroma_db_path = str(self.chroma_db_dir)


# Global settings instance
settings = Settings()
