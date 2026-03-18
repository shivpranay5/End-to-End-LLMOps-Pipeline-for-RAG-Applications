"""
LLM Factory for creating LLM instances from different backends (Ollama, HuggingFace)
"""
from typing import Optional
from langchain.llms import HuggingFacePipeline
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline

try:
    from langchain_community.llms import Ollama
except ImportError:
    Ollama = None

from app.core.config import settings


class LLMFactory:
    """Factory for creating LLM instances based on configuration"""
    
    @staticmethod
    def create_llm(
        backend: Optional[str] = None,
        model_name: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 512
    ):
        """
        Create an LLM instance based on backend configuration
        
        Args:
            backend: 'ollama' or 'huggingface' (defaults to settings.LLM_BACKEND)
            model_name: Model name (defaults to settings model names)
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            
        Returns:
            LangChain LLM instance
        """
        backend = backend or settings.LLM_BACKEND
        
        if backend.lower() == "ollama":
            return LLMFactory._create_ollama_llm(
                model_name=model_name,
                temperature=temperature,
                max_tokens=max_tokens
            )
        else:
            return LLMFactory._create_huggingface_llm(
                model_name=model_name,
                temperature=temperature,
                max_tokens=max_tokens
            )
    
    @staticmethod
    def _create_ollama_llm(
        model_name: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 512
    ):
        """Create Ollama LLM instance"""
        if Ollama is None:
            raise ImportError(
                "Ollama not available. Install with: pip install ollama langchain-community"
            )
        
        model_name = model_name or settings.OLLAMA_MODEL
        
        return Ollama(
            base_url=settings.OLLAMA_BASE_URL,
            model=model_name,
            temperature=temperature,
            num_predict=max_tokens
        )
    
    @staticmethod
    def _create_huggingface_llm(
        model_name: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 512
    ):
        """Create HuggingFace LLM instance"""
        model_name = model_name or settings.MODEL_NAME
        
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            device_map="auto",
        )
        
        text_pipeline = pipeline(
            "text-generation",
            model=model,
            tokenizer=tokenizer,
            max_new_tokens=max_tokens,
            temperature=temperature
        )
        
        return HuggingFacePipeline(pipeline=text_pipeline)

