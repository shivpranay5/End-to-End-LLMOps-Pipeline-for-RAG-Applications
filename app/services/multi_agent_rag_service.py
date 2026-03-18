"""
Multi-Agent RAG Service that orchestrates the complete multi-agent workflow
"""
from typing import Dict, List, Any, Optional

from app.agents.orchestration_graph import MultiAgentOrchestrationGraph
from app.agents.routing_agent import RoutingAgent
from app.agents.fact_checking_agent import FactCheckingAgent
from app.agents.synthesis_agent import SynthesisAgent
from app.services.specialized_rag_service import SpecializedRAGService
from app.services.vector_store_service import VectorStoreService
from app.services.experiment_service import ExperimentService
from app.core.config import settings


class MultiAgentRAGService:
    """
    Main service for multi-agent RAG system.
    Orchestrates routing, retrieval, generation, fact-checking, and synthesis.
    """
    
    def __init__(
        self,
        routing_agent: Optional[RoutingAgent] = None,
        fact_checking_agent: Optional[FactCheckingAgent] = None,
        synthesis_agent: Optional[SynthesisAgent] = None,
        specialized_rag_service: Optional[SpecializedRAGService] = None,
        vector_store_service: Optional[VectorStoreService] = None,
        experiment_service: Optional[ExperimentService] = None
    ):
        # Initialize services
        self.vector_store_service = vector_store_service or VectorStoreService()
        self.specialized_rag_service = specialized_rag_service or SpecializedRAGService(
            vector_store_service=self.vector_store_service
        )
        self.experiment_service = experiment_service or ExperimentService()
        
        # Initialize agents
        self.routing_agent = routing_agent or RoutingAgent()
        self.fact_checking_agent = fact_checking_agent or FactCheckingAgent()
        self.synthesis_agent = synthesis_agent or SynthesisAgent()
        
        # Initialize orchestration graph
        self.orchestration_graph = MultiAgentOrchestrationGraph(
            routing_agent=self.routing_agent,
            fact_checking_agent=self.fact_checking_agent,
            synthesis_agent=self.synthesis_agent,
            specialized_rag_service=self.specialized_rag_service
        )
    
    async def process_query(
        self,
        question: str,
        category_hints: Optional[List[str]] = None,
        experiment_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Process a query through the multi-agent RAG system
        
        Args:
            question: User question
            category_hints: Optional list of category hints for routing
            experiment_id: Optional experiment ID for experiment tracking
            
        Returns:
            Complete response with answer, routing info, fact-check results, etc.
        """
        # Process through orchestration graph
        result = await self.orchestration_graph.process(
            query=question,
            category_hints=category_hints,
            experiment_id=experiment_id
        )
        
        # Log to experiment tracking if experiment_id provided
        if experiment_id:
            try:
                self.experiment_service.log_interaction(
                    experiment_id=experiment_id,
                    query=question,
                    response=result.get("answer", ""),
                    retrieved_docs=result.get("sources", [])
                )
            except Exception as e:
                # Log error but don't fail the request
                if "errors" not in result:
                    result["errors"] = []
                result["errors"].append(f"Experiment logging error: {str(e)}")
        
        return result
    
    def add_document(
        self,
        content: str,
        category: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> str:
        """
        Add a document to the appropriate category collection
        
        Args:
            content: Document content
            category: Document category
            metadata: Optional document metadata
            
        Returns:
            Document ID
        """
        if metadata is None:
            metadata = {}
        
        # Add category to metadata
        metadata["category"] = category
        
        # Add document to vector store
        doc_ids = self.vector_store_service.add_documents(
            texts=[content],
            category=category,
            metadatas=[metadata]
        )
        
        return doc_ids[0] if doc_ids else None
    
    def get_routing_agent(self) -> RoutingAgent:
        """Get the routing agent instance"""
        return self.routing_agent
    
    def get_fact_checking_agent(self) -> FactCheckingAgent:
        """Get the fact-checking agent instance"""
        return self.fact_checking_agent
    
    def get_synthesis_agent(self) -> SynthesisAgent:
        """Get the synthesis agent instance"""
        return self.synthesis_agent

