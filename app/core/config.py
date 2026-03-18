import os
from typing import List
from pydantic import BaseModel
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    PROJECT_NAME: str = "LLMOps RAG Pipeline"
    API_V1_STR: str = "/api/v1"
    
    # LLM Settings
    MODEL_NAME: str = "microsoft/Phi-3-mini-4k-instruct"
    EMBEDDING_MODEL: str = "sentence-transformers/all-mpnet-base-v2"
    LLM_BACKEND: str = os.getenv("LLM_BACKEND", "huggingface")  # huggingface or ollama
    
    # Vector DB Settings (ChromaDB - legacy)
    VECTOR_DB_PATH: str = "data/vectordb"
    
    # Qdrant Settings
    QDRANT_HOST: str = os.getenv("QDRANT_HOST", "localhost")
    QDRANT_PORT: int = int(os.getenv("QDRANT_PORT", "6333"))
    QDRANT_API_KEY: str = os.getenv("QDRANT_API_KEY", "")
    QDRANT_COLLECTION_PREFIX: str = "rag_collection_"
    
    # Document Categories
    DOCUMENT_CATEGORIES: List[str] = ["technical_docs", "financial_data", "general_knowledge"]
    
    # Ollama Settings
    OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    OLLAMA_MODEL: str = os.getenv("OLLAMA_MODEL", "phi3")
    
    # Routing Agent Settings
    ROUTING_CONFIDENCE_THRESHOLD: float = 0.7
    ROUTING_MULTI_CATEGORY_THRESHOLD: float = 0.3
    
    # Fact-Checking Agent Settings
    FACT_CHECK_SIMILARITY_THRESHOLD: float = 0.75
    FACT_CHECK_CONFIDENCE_THRESHOLD: float = 0.65
    
    # Synthesis Agent Settings
    SYNTHESIS_MAX_SOURCES: int = 10
    SYNTHESIS_CONFLICT_RESOLUTION: str = "weighted_majority"  # weighted_majority, first_source, merge
    
    # Retrieval Settings
    RETRIEVAL_TOP_K: int = 5
    
    # Experiment Tracking
    COMET_API_KEY: str = os.getenv("COMET_API_KEY", "")
    COMET_PROJECT_NAME: str = "llmops-rag-pipeline"
    
    model_config = SettingsConfigDict(env_file=".env")

settings = Settings()
