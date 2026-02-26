"""
PDF processing service for extracting and chunking text from PDF files.
"""
from pathlib import Path
from typing import List, Dict, Any
import PyPDF2
from app.core.config import settings
from app.core.logger import setup_logger

logger = setup_logger(__name__)


class PDFProcessor:
    """Service for processing PDF files."""
    
    def __init__(
        self,
        chunk_size: int = None,
        chunk_overlap: int = None
    ):
        """
        Initialize PDF processor.
        
        Args:
            chunk_size: Size of text chunks
            chunk_overlap: Overlap between chunks
        """
        self.chunk_size = chunk_size or settings.chunk_size
        self.chunk_overlap = chunk_overlap or settings.chunk_overlap
        
    def extract_text_from_pdf(self, pdf_path: Path) -> List[Dict[str, Any]]:
        """
        Extract text from PDF file with page information.
        
        Args:
            pdf_path: Path to PDF file
            
        Returns:
            List of dictionaries containing text and page number
        """
        try:
            pages_content = []
            
            with open(pdf_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                total_pages = len(pdf_reader.pages)
                
                logger.info(f"Processing PDF: {pdf_path.name} ({total_pages} pages)")
                
                for page_num, page in enumerate(pdf_reader.pages, start=1):
                    try:
                        text = page.extract_text()
                        if text.strip():  # Only add non-empty pages
                            pages_content.append({
                                "text": text,
                                "page": page_num,
                                "source": pdf_path.name
                            })
                    except Exception as e:
                        logger.warning(f"Error extracting text from page {page_num}: {e}")
                        continue
                        
            logger.info(f"Extracted text from {len(pages_content)} pages")
            return pages_content
            
        except Exception as e:
            logger.error(f"Error processing PDF {pdf_path}: {e}")
            raise
    
    def chunk_text(
        self,
        text: str,
        page: int,
        source: str,
        chunk_id: int = None
    ) -> List[Dict[str, Any]]:
        """
        Split text into chunks with overlap.
        
        Args:
            text: Text to chunk
            page: Page number
            source: Source document name
            chunk_id: Optional chunk identifier
            
        Returns:
            List of text chunks with metadata
        """
        if not text.strip():
            return []
        
        chunks = []
        start = 0
        chunk_index = 0
        
        while start < len(text):
            # Calculate end position
            end = start + self.chunk_size
            
            # Extract chunk
            chunk_text = text[start:end]
            
            # Try to break at sentence boundary if not at end
            if end < len(text):
                # Look for sentence endings
                last_period = chunk_text.rfind('.')
                last_newline = chunk_text.rfind('\n')
                break_point = max(last_period, last_newline)
                
                if break_point > self.chunk_size * 0.5:  # Only break if reasonable
                    chunk_text = chunk_text[:break_point + 1]
                    end = start + break_point + 1
            
            if chunk_text.strip():
                chunks.append({
                    "text": chunk_text.strip(),
                    "page": page,
                    "source": source,
                    "chunk_index": chunk_id if chunk_id is not None else chunk_index,
                    "start_char": start,
                    "end_char": end
                })
                chunk_index += 1
            
            # Move start position with overlap
            start = end - self.chunk_overlap
            if start >= end:  # Prevent infinite loop
                start = end
        
        return chunks
    
    def process_pdf(self, pdf_path: Path) -> List[Dict[str, Any]]:
        """
        Process PDF file: extract text and chunk it.
        
        Args:
            pdf_path: Path to PDF file
            
        Returns:
            List of chunks with metadata
        """
        # Extract text from PDF
        pages_content = self.extract_text_from_pdf(pdf_path)
        
        # Chunk each page
        all_chunks = []
        global_chunk_id = 0
        
        for page_data in pages_content:
            chunks = self.chunk_text(
                text=page_data["text"],
                page=page_data["page"],
                source=page_data["source"],
                chunk_id=global_chunk_id
            )
            all_chunks.extend(chunks)
            global_chunk_id += len(chunks)
        
        logger.info(f"Created {len(all_chunks)} chunks from {pdf_path.name}")
        return all_chunks
