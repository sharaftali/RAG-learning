"""
RAG (Retrieval-Augmented Generation) service.
"""
from typing import List, Dict, Any
from transformers import pipeline
from app.services.vector_store import VectorStore
from app.core.config import settings
from app.core.logger import setup_logger

logger = setup_logger(__name__)


class RAGService:
    """Service for RAG operations."""
    
    def __init__(self, vector_store: VectorStore = None):
        """
        Initialize RAG service.
        
        Args:
            vector_store: Vector store instance
        """
        self.vector_store = vector_store or VectorStore()
        
        # Initialize LLM for generation
        logger.info(f"Loading LLM model: {settings.llm_model_name}")
        try:
            self.llm = pipeline(
                "text2text-generation",
                model=settings.llm_model_name,
                device=-1  # Use CPU by default, set to 0 for GPU if available
            )
            logger.info("LLM model loaded successfully")
        except Exception as e:
            logger.warning(f"Could not load LLM model: {e}. Using simple retrieval mode.")
            self.llm = None
    
    def generate_answer(
        self,
        query: str,
        context: str,
        max_length: int = 512
    ) -> str:
        """
        Generate answer using LLM with context.
        
        Args:
            query: User query
            context: Retrieved context
            max_length: Maximum answer length
            
        Returns:
            Generated answer
        """
        if self.llm is None:
            # Fallback: return context if LLM is not available
            return context[:max_length]
        
        try:
            # Create prompt
            prompt = f"Context: {context}\n\nQuestion: {query}\n\nAnswer:"
            
            # Generate answer
            result = self.llm(
                prompt,
                max_length=max_length,
                num_return_sequences=1,
                temperature=0.7,
                do_sample=True
            )
            
            answer = result[0]["generated_text"].strip()
            return answer
            
        except Exception as e:
            logger.error(f"Error generating answer: {e}")
            # Fallback to context
            return context[:max_length]
    
    def query(
        self,
        query: str,
        top_k: int = 3
    ) -> Dict[str, Any]:
        """
        Process a query using RAG.
        
        Args:
            query: User query
            top_k: Number of documents to retrieve
            
        Returns:
            Dictionary with answer, sources, and metadata
        """
        try:
            # Retrieve relevant documents
            logger.info(f"Retrieving documents for query: {query[:50]}...")
            retrieved_docs = self.vector_store.search(query=query, top_k=top_k)
            
            if not retrieved_docs:
                return {
                    "query": query,
                    "answer": "I couldn't find any relevant information in the documents.",
                    "sources": [],
                    "metadata": {
                        "retrieved_count": 0
                    }
                }
            
            # Combine context from retrieved documents
            context_parts = []
            for doc in retrieved_docs:
                context_parts.append(doc["content"])
            
            context = "\n\n".join(context_parts)
            
            # Generate answer
            logger.info("Generating answer...")
            answer = self.generate_answer(query=query, context=context)
            
            # Format sources
            sources = [
                {
                    "content": doc["content"][:200] + "..." if len(doc["content"]) > 200 else doc["content"],
                    "page": doc["metadata"].get("page", 0),
                    "source": doc["metadata"].get("source", "unknown"),
                    "score": round(doc["score"], 4)
                }
                for doc in retrieved_docs
            ]
            
            return {
                "query": query,
                "answer": answer,
                "sources": sources,
                "metadata": {
                    "retrieved_count": len(retrieved_docs),
                    "top_score": round(retrieved_docs[0]["score"], 4) if retrieved_docs else 0.0
                }
            }
            
        except Exception as e:
            logger.error(f"Error processing query: {e}")
            raise
