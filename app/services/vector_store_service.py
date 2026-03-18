import os
from typing import Dict, List, Any, Optional
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams
try:
    from langchain_community.vectorstores import Qdrant
    from langchain_community.embeddings import HuggingFaceEmbeddings
    from langchain.schema import Document
except ImportError:
    # Fallback for older LangChain versions
    from langchain.vectorstores import Qdrant
    from langchain.embeddings import HuggingFaceEmbeddings
    from langchain.schema import Document

from app.core.config import settings


class VectorStoreService:
    """
    Service for managing Qdrant vector store with multi-collection support.
    Each document category has its own collection.
    """
    
    def __init__(self):
        self.embedding_model = HuggingFaceEmbeddings(
            model_name=settings.EMBEDDING_MODEL
        )
        
        # Initialize Qdrant client
        self.client = self._init_qdrant_client()
        
        # Initialize collections for each category
        self.collections: Dict[str, Qdrant] = {}
        self._ensure_collections_exist()
    
    def _init_qdrant_client(self) -> QdrantClient:
        """Initialize Qdrant client"""
        if settings.QDRANT_API_KEY:
            return QdrantClient(
                url=f"http://{settings.QDRANT_HOST}:{settings.QDRANT_PORT}",
                api_key=settings.QDRANT_API_KEY
            )
        else:
            return QdrantClient(
                host=settings.QDRANT_HOST,
                port=settings.QDRANT_PORT
            )
    
    def _get_collection_name(self, category: str) -> str:
        """Get collection name for a category"""
        return f"{settings.QDRANT_COLLECTION_PREFIX}{category}"
    
    def _ensure_collections_exist(self):
        """Ensure all category collections exist, create if they don't"""
        # Get embedding dimension
        embedding_dimension = self.embedding_model.client.get_sentence_embedding_dimension()
        
        for category in settings.DOCUMENT_CATEGORIES:
            collection_name = self._get_collection_name(category)
            
            # Check if collection exists
            try:
                collections = self.client.get_collections()
                collection_exists = any(
                    col.name == collection_name for col in collections.collections
                )
                
                if not collection_exists:
                    # Create collection
                    self.client.create_collection(
                        collection_name=collection_name,
                        vectors_config=VectorParams(
                            size=embedding_dimension,
                            distance=Distance.COSINE
                        )
                    )
                
                # Initialize LangChain Qdrant wrapper for this collection
                self.collections[category] = Qdrant(
                    client=self.client,
                    collection_name=collection_name,
                    embeddings=self.embedding_model
                )
            except Exception as e:
                # Collection might already exist or other error
                # Try to initialize LangChain wrapper anyway
                try:
                    self.collections[category] = Qdrant(
                        client=self.client,
                        collection_name=collection_name,
                        embeddings=self.embedding_model
                    )
                except Exception as init_error:
                    raise RuntimeError(
                        f"Failed to initialize collection {collection_name}: {init_error}"
                    )
    
    def add_documents(
        self,
        texts: List[str],
        category: str,
        metadatas: Optional[List[Dict[str, Any]]] = None
    ) -> List[str]:
        """
        Add documents to a specific category collection
        
        Args:
            texts: List of text documents to add
            category: Document category (must be in DOCUMENT_CATEGORIES)
            metadatas: Optional list of metadata dictionaries
            
        Returns:
            List of document IDs
        """
        if category not in settings.DOCUMENT_CATEGORIES:
            raise ValueError(
                f"Category '{category}' not in allowed categories: {settings.DOCUMENT_CATEGORIES}"
            )
        
        if category not in self.collections:
            raise RuntimeError(f"Collection for category '{category}' not initialized")
        
        # Ensure metadatas match texts length
        if metadatas is None:
            metadatas = [{} for _ in range(len(texts))]
        elif len(metadatas) != len(texts):
            raise ValueError("metadatas must have same length as texts")
        
        # Add category to metadata (create copies to avoid mutating input)
        metadatas = [
            {**metadata, "category": category}
            for metadata in metadatas
        ]
        
        # Add documents using LangChain
        doc_ids = self.collections[category].add_texts(
            texts=texts,
            metadatas=metadatas
        )
        
        return doc_ids
    
    def get_retriever(
        self,
        category: str,
        search_kwargs: Optional[Dict[str, Any]] = None
    ):
        """
        Get a retriever for a specific category collection
        
        Args:
            category: Document category
            search_kwargs: Optional search parameters (e.g., {"k": 5})
            
        Returns:
            LangChain retriever
        """
        if category not in settings.DOCUMENT_CATEGORIES:
            raise ValueError(
                f"Category '{category}' not in allowed categories: {settings.DOCUMENT_CATEGORIES}"
            )
        
        if category not in self.collections:
            raise RuntimeError(f"Collection for category '{category}' not initialized")
        
        default_kwargs = {"k": settings.RETRIEVAL_TOP_K}
        if search_kwargs:
            default_kwargs.update(search_kwargs)
        
        return self.collections[category].as_retriever(search_kwargs=default_kwargs)
    
    def get_multi_category_retrievers(
        self,
        categories: List[str],
        search_kwargs: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Get retrievers for multiple categories
        
        Args:
            categories: List of document categories
            search_kwargs: Optional search parameters
            
        Returns:
            Dictionary mapping category to retriever
        """
        retrievers = {}
        for category in categories:
            if category in settings.DOCUMENT_CATEGORIES:
                retrievers[category] = self.get_retriever(category, search_kwargs)
        return retrievers
    
    def similarity_search(
        self,
        query: str,
        category: str,
        k: Optional[int] = None
    ) -> List[Document]:
        """
        Perform similarity search in a specific category collection
        
        Args:
            query: Query text
            category: Document category
            k: Number of results to return
            
        Returns:
            List of Document objects
        """
        if category not in self.collections:
            raise RuntimeError(f"Collection for category '{category}' not initialized")
        
        k = k or settings.RETRIEVAL_TOP_K
        return self.collections[category].similarity_search(query, k=k)
    
    def similarity_search_with_score(
        self,
        query: str,
        category: str,
        k: Optional[int] = None
    ) -> List[tuple]:
        """
        Perform similarity search with scores in a specific category collection
        
        Args:
            query: Query text
            category: Document category
            k: Number of results to return
            
        Returns:
            List of (Document, score) tuples
        """
        if category not in self.collections:
            raise RuntimeError(f"Collection for category '{category}' not initialized")
        
        k = k or settings.RETRIEVAL_TOP_K
        return self.collections[category].similarity_search_with_score(query, k=k)
    
    def delete_collection(self, category: str):
        """Delete a category collection (use with caution)"""
        collection_name = self._get_collection_name(category)
        self.client.delete_collection(collection_name)
        if category in self.collections:
            del self.collections[category]
    
    def get_collection_info(self, category: str) -> Dict[str, Any]:
        """Get information about a collection"""
        collection_name = self._get_collection_name(category)
        collection_info = self.client.get_collection(collection_name)
        return {
            "name": collection_name,
            "vectors_count": collection_info.vectors_count,
            "points_count": collection_info.points_count,
            "config": collection_info.config.dict() if hasattr(collection_info.config, 'dict') else str(collection_info.config)
        }

