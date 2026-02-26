"""
Vector store service using ChromaDB with persistence.
"""
import chromadb
from chromadb.config import Settings as ChromaSettings
from pathlib import Path
from typing import List, Dict, Any, Optional
from sentence_transformers import SentenceTransformer
import uuid
from app.core.config import settings
from app.core.logger import setup_logger

logger = setup_logger(__name__)


class VectorStore:
    """Service for managing vector storage with ChromaDB."""
    
    def __init__(self):
        """Initialize ChromaDB client with persistence."""
        self.db_path = Path(settings.chroma_db_path)
        self.collection_name = settings.collection_name
        
        # Initialize embedding model
        logger.info(f"Loading embedding model: {settings.embedding_model_name}")
        self.embedding_model = SentenceTransformer(settings.embedding_model_name)
        embedding_dimension = self.embedding_model.get_sentence_embedding_dimension()
        logger.info(f"Embedding dimension: {embedding_dimension}")
        
        # Initialize ChromaDB client with persistence
        self.client = chromadb.PersistentClient(
            path=str(self.db_path),
            settings=ChromaSettings(
                anonymized_telemetry=False,
                allow_reset=True
            )
        )
        
        # Get or create collection
        self.collection = self._get_or_create_collection()
        logger.info(f"Vector store initialized at: {self.db_path}")
    
    def _get_or_create_collection(self):
        """Get existing collection or create a new one."""
        try:
            # Try to get existing collection
            collection = self.client.get_collection(name=self.collection_name)
            logger.info(f"Loaded existing collection: {self.collection_name}")
            return collection
        except Exception:
            # Create new collection if it doesn't exist
            collection = self.client.create_collection(
                name=self.collection_name,
                metadata={"description": "PDF documents collection"}
            )
            logger.info(f"Created new collection: {self.collection_name}")
            return collection
    
    def _get_embeddings(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings using SentenceTransformer.
        
        Args:
            texts: List of texts to embed
            
        Returns:
            List of embedding vectors
        """
        embeddings = self.embedding_model.encode(
            texts,
            convert_to_numpy=True,
            show_progress_bar=False
        )
        return embeddings.tolist()
    
    def add_documents(
        self,
        chunks: List[Dict[str, Any]],
        batch_size: int = 100
    ) -> int:
        """
        Add documents to the vector store.
        
        Args:
            chunks: List of document chunks with metadata
            batch_size: Number of documents to add per batch
            
        Returns:
            Number of documents added
        """
        if not chunks:
            logger.warning("No chunks provided to add")
            return 0
        
        total_added = 0
        
        # Process in batches
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i:i + batch_size]
            
            ids = [str(uuid.uuid4()) for _ in batch]
            texts = [chunk["text"] for chunk in batch]
            metadatas = [
                {
                    "page": chunk.get("page", 0),
                    "source": chunk.get("source", "unknown"),
                    "chunk_index": chunk.get("chunk_index", 0),
                    "start_char": chunk.get("start_char", 0),
                    "end_char": chunk.get("end_char", 0)
                }
                for chunk in batch
            ]
            
            # Generate embeddings
            embeddings = self._get_embeddings(texts)
            
            try:
                self.collection.add(
                    ids=ids,
                    embeddings=embeddings,
                    documents=texts,
                    metadatas=metadatas
                )
                total_added += len(batch)
                logger.info(f"Added batch {i//batch_size + 1}: {len(batch)} documents")
            except Exception as e:
                logger.error(f"Error adding batch: {e}")
                raise
        
        logger.info(f"Total documents added: {total_added}")
        return total_added
    
    def search(
        self,
        query: str,
        top_k: int = 3,
        filter_metadata: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        Search for similar documents.
        
        Args:
            query: Query text
            top_k: Number of results to return
            filter_metadata: Optional metadata filters
            
        Returns:
            List of similar documents with scores and metadata
        """
        try:
            # Generate query embedding
            query_embedding = self._get_embeddings([query])[0]
            
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k,
                where=filter_metadata
            )
            
            # Format results
            formatted_results = []
            if results["documents"] and len(results["documents"]) > 0:
                documents = results["documents"][0]
                metadatas = results["metadatas"][0] if results["metadatas"] else []
                distances = results["distances"][0] if results["distances"] else []
                
                for idx, doc in enumerate(documents):
                    formatted_results.append({
                        "content": doc,
                        "metadata": metadatas[idx] if idx < len(metadatas) else {},
                        "score": 1 - distances[idx] if idx < len(distances) else 0.0,
                        "distance": distances[idx] if idx < len(distances) else 1.0
                    })
            
            logger.info(f"Found {len(formatted_results)} results for query")
            return formatted_results
            
        except Exception as e:
            logger.error(f"Error searching vector store: {e}")
            raise
    
    def get_collection_info(self) -> Dict[str, Any]:
        """Get information about the collection."""
        try:
            count = self.collection.count()
            return {
                "collection_name": self.collection_name,
                "document_count": count,
                "db_path": str(self.db_path)
            }
        except Exception as e:
            logger.error(f"Error getting collection info: {e}")
            return {
                "collection_name": self.collection_name,
                "document_count": 0,
                "db_path": str(self.db_path),
                "error": str(e)
            }
    
    def delete_collection(self) -> bool:
        """Delete the collection (use with caution)."""
        try:
            self.client.delete_collection(name=self.collection_name)
            logger.warning(f"Deleted collection: {self.collection_name}")
            # Recreate empty collection
            self.collection = self._get_or_create_collection()
            return True
        except Exception as e:
            logger.error(f"Error deleting collection: {e}")
            return False

# sf