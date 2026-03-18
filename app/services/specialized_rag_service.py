from typing import Dict, List, Any, Optional
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain.llms import HuggingFacePipeline
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline

from app.core.config import settings
from app.services.vector_store_service import VectorStoreService
from app.services.prompt_service import PromptService
from langchain_community.llms import Ollama

class SpecializedRAGService:
    """
    Specialized RAG service for category-specific document retrieval and generation.
    Each category can have its own retrieval strategy and prompt templates.
    """
    
    def __init__(self, vector_store_service: Optional[VectorStoreService] = None):
        self.vector_store_service = vector_store_service or VectorStoreService()
        self.prompt_service = PromptService()
        self.llm = self._init_llm()
    
    def _init_llm(self):
        from app.utils.llm_factory import LLMFactory
        return LLMFactory.create_llm()
    
    def _get_category_prompt_template(self, category: str) -> PromptTemplate:
        """Get category-specific prompt template"""
        category_templates = {
            "technical_docs": """
            You are a technical documentation assistant. Answer the question based on the technical documentation provided.
            
            Context:
            {context}
            
            Question: {query}
            
            Provide a clear, accurate technical answer based solely on the context:
            """,
            "financial_data": """
            You are a financial data analyst. Answer the question based on the financial data and information provided.
            
            Context:
            {context}
            
            Question: {query}
            
            Provide a precise, data-driven financial answer based solely on the context:
            """,
            "general_knowledge": """
            Answer the question based on the context provided.
            
            Context:
            {context}
            
            Question: {query}
            
            Answer:
            """
        }
        
        template_str = category_templates.get(
            category,
            category_templates["general_knowledge"]
        )
        
        return PromptTemplate(
            template=template_str,
            input_variables=["context", "query"]
        )
    
    def process_query(
        self,
        question: str,
        category: str,
        experiment_id: Optional[str] = None,
        search_kwargs: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Process a query for a specific document category
        
        Args:
            question: User question
            category: Document category
            experiment_id: Optional experiment ID for tracking
            search_kwargs: Optional search parameters
            
        Returns:
            Dictionary with answer, sources, and metadata
        """
        if category not in settings.DOCUMENT_CATEGORIES:
            raise ValueError(
                f"Category '{category}' not in allowed categories: {settings.DOCUMENT_CATEGORIES}"
            )
        
        # Get retriever for this category
        retriever = self.vector_store_service.get_retriever(
            category,
            search_kwargs=search_kwargs
        )
        
        # Get prompt template
        prompt_template = self._get_category_prompt_template(category)
        if experiment_id:
            # Try to get experiment-specific prompt, fallback to category template
            try:
                prompt_template = self.prompt_service.get_prompt_template(experiment_id)
            except:
                pass  # Use category template
        
        # Create QA chain
        qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=retriever,
            chain_type_kwargs={"prompt": prompt_template},
            return_source_documents=True
        )
        
        # Run the chain
        result = qa_chain({"query": question})
        
        # Format the response
        sources = [
            {
                "content": doc.page_content,
                "metadata": doc.metadata
            }
            for doc in result["source_documents"]
        ]
        
        return {
            "answer": result["result"],
            "sources": sources,
            "category": category,
            "metadata": {
                "model": settings.MODEL_NAME,
                "prompt_template": prompt_template.template,
                "category": category
            }
        }
    
    def process_multi_category_query(
        self,
        question: str,
        categories: List[str],
        experiment_id: Optional[str] = None
    ) -> Dict[str, Dict[str, Any]]:
        """
        Process a query across multiple categories
        
        Args:
            question: User question
            categories: List of document categories to search
            experiment_id: Optional experiment ID for tracking
            
        Returns:
            Dictionary mapping category to response
        """
        results = {}
        for category in categories:
            if category in settings.DOCUMENT_CATEGORIES:
                try:
                    results[category] = self.process_query(
                        question=question,
                        category=category,
                        experiment_id=experiment_id
                    )
                except Exception as e:
                    results[category] = {
                        "error": str(e),
                        "category": category
                    }
        
        return results

