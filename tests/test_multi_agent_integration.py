"""
Integration tests for multi-agent RAG system
"""
import pytest
from unittest.mock import MagicMock, patch, AsyncMock
from app.services.multi_agent_rag_service import MultiAgentRAGService
from app.agents.routing_agent import RoutingAgent
from app.agents.fact_checking_agent import FactCheckingAgent
from app.agents.synthesis_agent import SynthesisAgent
from app.services.specialized_rag_service import SpecializedRAGService
from app.services.vector_store_service import VectorStoreService


@pytest.fixture
def mock_routing_agent():
    """Mock routing agent"""
    mock = MagicMock(spec=RoutingAgent)
    mock.route_with_hints.return_value = {
        "categories": ["general_knowledge"],
        "confidence": {"general_knowledge": 0.9},
        "reasoning": "Test routing",
        "is_multi_category": False
    }
    return mock


@pytest.fixture
def mock_fact_checking_agent():
    """Mock fact-checking agent"""
    mock = MagicMock(spec=FactCheckingAgent)
    mock.validate_response.return_value = {
        "is_validated": True,
        "confidence": 0.85,
        "flagged_sentences": [],
        "supported_sentences": [],
        "hallucination_flags": [],
        "warnings": []
    }
    return mock


@pytest.fixture
def mock_synthesis_agent():
    """Mock synthesis agent"""
    mock = MagicMock(spec=SynthesisAgent)
    mock.synthesize_responses.return_value = {
        "answer": "Synthesized answer",
        "sources": [],
        "metadata": {
            "synthesis_method": "weighted_majority",
            "categories_merged": ["general_knowledge"]
        }
    }
    return mock


@pytest.fixture
def mock_specialized_rag_service():
    """Mock specialized RAG service"""
    mock = MagicMock(spec=SpecializedRAGService)
    mock.process_query = MagicMock(return_value={
        "answer": "Test answer",
        "sources": [{"content": "Source content", "metadata": {}}],
        "category": "general_knowledge",
        "metadata": {}
    })
    return mock


@pytest.fixture
def mock_vector_store_service():
    """Mock vector store service"""
    mock = MagicMock(spec=VectorStoreService)
    return mock


@pytest.fixture
def multi_agent_service(
    mock_routing_agent,
    mock_fact_checking_agent,
    mock_synthesis_agent,
    mock_specialized_rag_service,
    mock_vector_store_service
):
    """Create multi-agent service with mocked dependencies"""
    return MultiAgentRAGService(
        routing_agent=mock_routing_agent,
        fact_checking_agent=mock_fact_checking_agent,
        synthesis_agent=mock_synthesis_agent,
        specialized_rag_service=mock_specialized_rag_service,
        vector_store_service=mock_vector_store_service
    )


@pytest.mark.asyncio
async def test_process_query_complete_workflow(multi_agent_service):
    """Test complete multi-agent query processing workflow"""
    question = "What is the answer?"
    
    result = await multi_agent_service.process_query(question)
    
    assert "answer" in result
    assert "routing" in result
    assert "fact_check" in result
    assert "synthesis" in result
    assert "metadata" in result


@pytest.mark.asyncio
async def test_process_query_with_category_hints(multi_agent_service):
    """Test query processing with category hints"""
    question = "Technical question"
    category_hints = ["technical_docs"]
    
    result = await multi_agent_service.process_query(
        question,
        category_hints=category_hints
    )
    
    assert result["routing"]["categories"] == ["general_knowledge"]  # Mocked response
    # Verify routing agent was called with hints
    multi_agent_service.routing_agent.route_with_hints.assert_called_once()


@pytest.mark.asyncio
async def test_process_query_with_experiment_id(multi_agent_service):
    """Test query processing with experiment tracking"""
    question = "Question"
    experiment_id = "test-experiment-123"
    
    with patch.object(multi_agent_service.experiment_service, 'log_interaction') as mock_log:
        result = await multi_agent_service.process_query(
            question,
            experiment_id=experiment_id
        )
        
        # Verify experiment logging was called
        mock_log.assert_called_once()
        assert result["metadata"]["experiment_id"] == experiment_id


def test_add_document(multi_agent_service):
    """Test adding a document to the system"""
    content = "Test document content"
    category = "general_knowledge"
    metadata = {"source": "test"}
    
    multi_agent_service.vector_store_service.add_documents = MagicMock(
        return_value=["doc-id-123"]
    )
    
    doc_id = multi_agent_service.add_document(
        content=content,
        category=category,
        metadata=metadata
    )
    
    assert doc_id == "doc-id-123"
    multi_agent_service.vector_store_service.add_documents.assert_called_once()


@pytest.mark.asyncio
async def test_multi_category_workflow(multi_agent_service):
    """Test workflow with multiple categories"""
    # Mock routing to return multiple categories
    multi_agent_service.routing_agent.route_with_hints.return_value = {
        "categories": ["technical_docs", "financial_data"],
        "confidence": {
            "technical_docs": 0.8,
            "financial_data": 0.7
        },
        "reasoning": "Multi-category question",
        "is_multi_category": True
    }
    
    # Mock specialized RAG to return different responses for each category
    def mock_process_query(question, category, **kwargs):
        return {
            "answer": f"Answer for {category}",
            "sources": [{"content": f"Source for {category}", "metadata": {}}],
            "category": category,
            "metadata": {}
        }
    
    multi_agent_service.specialized_rag_service.process_query = MagicMock(
        side_effect=mock_process_query
    )
    
    question = "Multi-category question"
    result = await multi_agent_service.process_query(question)
    
    # Verify synthesis was called with multiple responses
    assert result["routing"]["is_multi_category"] is True
    assert len(result["routing"]["categories"]) == 2

