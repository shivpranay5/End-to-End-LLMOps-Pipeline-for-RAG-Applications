from fastapi import APIRouter, Depends, HTTPException
from typing import List, Dict, Any

from app.models.rag import (
    RAGQuery, RAGResponse, 
    MultiAgentRAGQuery, MultiAgentRAGResponse,
    RoutingInfo, FactCheckResult, SynthesisMetadata
)
from app.services.rag_service import RAGService
from app.services.multi_agent_rag_service import MultiAgentRAGService
from app.services.experiment_service import ExperimentService

router = APIRouter()
rag_service = RAGService()
multi_agent_rag_service = MultiAgentRAGService()
experiment_service = ExperimentService()

@router.post("/query", response_model=RAGResponse)
async def query_rag(query: RAGQuery):
    """
    Query the RAG system with a user question
    """
    try:
        result = await rag_service.process_query(
            query.question,
            experiment_id=query.experiment_id
        )
        
        # Log the query and response for experiment tracking
        if query.experiment_id:
            experiment_service.log_interaction(
                experiment_id=query.experiment_id,
                query=query.question,
                response=result["answer"],
                retrieved_docs=result["sources"]
            )
            
        return RAGResponse(
            answer=result["answer"],
            sources=result["sources"],
            metadata=result["metadata"]
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/index-document")
async def index_document(document: Dict[str, Any]):
    """
    Index a new document in the RAG system
    """
    try:
        doc_id = await rag_service.add_document(
            content=document["content"],
            metadata=document.get("metadata", {})
        )
        return {"status": "success", "document_id": doc_id}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/experiments/{experiment_id}/ab-test")
async def create_ab_test(experiment_id: str, test_config: Dict[str, Any]):
    """
    Create an A/B test for prompt variants
    """
    try:
        test_id = experiment_service.create_ab_test(
            experiment_id=experiment_id,
            variant_a=test_config["variant_a"],
            variant_b=test_config["variant_b"],
            evaluation_metric=test_config["evaluation_metric"]
        )
        return {"status": "success", "test_id": test_id}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/multi-agent/query", response_model=MultiAgentRAGResponse)
async def query_multi_agent_rag(query: MultiAgentRAGQuery):
    """
    Query the multi-agent RAG system with intelligent routing, fact-checking, and synthesis.
    
    This endpoint uses multiple specialized agents:
    - Routing Agent: Classifies and routes queries to appropriate document categories
    - Specialized RAG Pipelines: Generate answers from category-specific document collections
    - Fact-Checking Agent: Validates responses against retrieved documents
    - Synthesis Agent: Combines multiple responses when needed
    """
    try:
        result = await multi_agent_rag_service.process_query(
            question=query.question,
            category_hints=query.category_hints,
            experiment_id=query.experiment_id
        )
        
        # Format routing info
        routing_info = None
        if result.get("routing"):
            routing_data = result["routing"]
            routing_info = RoutingInfo(
                categories=routing_data.get("categories", []),
                confidence=routing_data.get("confidence", {}),
                reasoning=routing_data.get("reasoning", ""),
                is_multi_category=routing_data.get("is_multi_category", False)
            )
        
        # Format fact-check results
        fact_check_dict = None
        if result.get("fact_check"):
            fact_check_dict = {}
            for category, fact_check_data in result["fact_check"].items():
                fact_check_dict[category] = FactCheckResult(
                    is_validated=fact_check_data.get("is_validated", False),
                    confidence=fact_check_data.get("confidence", 0.0),
                    flagged_sentences=fact_check_data.get("flagged_sentences", []),
                    supported_sentences=fact_check_data.get("supported_sentences", []),
                    hallucination_flags=fact_check_data.get("hallucination_flags", []),
                    warnings=fact_check_data.get("warnings", [])
                )
        
        # Format synthesis metadata
        synthesis_metadata = None
        if result.get("synthesis"):
            synth_data = result["synthesis"].get("metadata", {})
            synthesis_metadata = SynthesisMetadata(
                synthesis_method=synth_data.get("synthesis_method", "unknown"),
                categories_merged=synth_data.get("categories_merged", []),
                conflicts_resolved=synth_data.get("conflicts_resolved", [])
            )
        
        return MultiAgentRAGResponse(
            answer=result.get("answer", ""),
            sources=result.get("sources", []),
            routing=routing_info,
            fact_check=fact_check_dict,
            synthesis=synthesis_metadata,
            metadata=result.get("metadata", {}),
            errors=result.get("errors", [])
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/multi-agent/index-document")
async def index_document_multi_agent(document: Dict[str, Any]):
    """
    Index a new document in the multi-agent RAG system with category specification.
    
    Requires:
    - content: Document content
    - category: Document category (technical_docs, financial_data, general_knowledge)
    - metadata: Optional document metadata
    """
    try:
        content = document.get("content")
        category = document.get("category", "general_knowledge")
        metadata = document.get("metadata", {})
        
        if not content:
            raise HTTPException(status_code=400, detail="Document content is required")
        
        doc_id = multi_agent_rag_service.add_document(
            content=content,
            category=category,
            metadata=metadata
        )
        
        return {"status": "success", "document_id": doc_id, "category": category}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
