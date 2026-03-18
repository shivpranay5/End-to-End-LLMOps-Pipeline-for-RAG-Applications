"""
Tests for Synthesis Agent
"""
import pytest
from unittest.mock import MagicMock, patch
from app.agents.synthesis_agent import SynthesisAgent


@pytest.fixture
def mock_llm():
    """Mock LLM for synthesis agent"""
    mock = MagicMock()
    mock.return_value = "This is a synthesized response combining multiple sources."
    return mock


@pytest.fixture
def synthesis_agent(mock_llm):
    """Create synthesis agent with mocked LLM"""
    with patch('app.agents.synthesis_agent.SynthesisAgent._init_llm', return_value=mock_llm):
        agent = SynthesisAgent(llm=mock_llm)
        return agent


def test_synthesize_responses_single(synthesis_agent):
    """Test synthesis with a single response"""
    responses = {
        "technical_docs": {
            "answer": "The API works like this.",
            "sources": [{"content": "API documentation", "metadata": {}}]
        }
    }
    query = "How does the API work?"
    
    result = synthesis_agent.synthesize_responses(responses, query)
    
    assert "answer" in result
    assert "sources" in result
    assert "metadata" in result


def test_synthesize_responses_multiple(synthesis_agent):
    """Test synthesis with multiple responses"""
    responses = {
        "technical_docs": {
            "answer": "Technical answer.",
            "sources": [{"content": "Tech doc", "metadata": {}}]
        },
        "financial_data": {
            "answer": "Financial answer.",
            "sources": [{"content": "Financial doc", "metadata": {}}]
        }
    }
    query = "Multi-category question"
    
    result = synthesis_agent.synthesize_responses(responses, query)
    
    assert "answer" in result
    assert len(result.get("sources", [])) > 0
    assert "metadata" in result
    assert "synthesis_method" in result["metadata"]


def test_synthesize_responses_with_fact_check(synthesis_agent):
    """Test synthesis with fact-check results"""
    responses = {
        "technical_docs": {
            "answer": "Technical answer.",
            "sources": []
        }
    }
    fact_check_results = {
        "technical_docs": {
            "is_validated": True,
            "confidence": 0.9
        }
    }
    query = "Question"
    
    result = synthesis_agent.synthesize_responses(
        responses, query, fact_check_results=fact_check_results
    )
    
    assert "answer" in result


def test_deduplicate_sources(synthesis_agent):
    """Test source deduplication"""
    sources = [
        {"content": "Same content", "metadata": {}},
        {"content": "Same content", "metadata": {}},
        {"content": "Different content", "metadata": {}}
    ]
    
    unique = synthesis_agent._deduplicate_sources(sources)
    
    assert len(unique) < len(sources)
    assert len(unique) == 2  # Two unique sources


def test_detect_conflicts(synthesis_agent):
    """Test conflict detection between responses"""
    responses = {
        "category1": {"answer": "Yes, this is true."},
        "category2": {"answer": "No, this is not true."}
    }
    
    conflicts = synthesis_agent._detect_conflicts(responses)
    
    # Should detect potential conflicts
    assert isinstance(conflicts, list)


def test_synthesize_responses_empty(synthesis_agent):
    """Test synthesis with empty responses"""
    responses = {}
    query = "Question"
    
    result = synthesis_agent.synthesize_responses(responses, query)
    
    assert "answer" in result
    assert len(result.get("sources", [])) == 0

