"""
Tests for Routing Agent
"""
import pytest
from unittest.mock import MagicMock, patch
from app.agents.routing_agent import RoutingAgent
from app.core.config import settings


@pytest.fixture
def mock_llm():
    """Mock LLM for routing agent"""
    mock = MagicMock()
    mock.return_value = '{"categories": ["technical_docs"], "confidence": {"technical_docs": 0.9}, "reasoning": "Technical question"}'
    return mock


@pytest.fixture
def routing_agent(mock_llm):
    """Create routing agent with mocked LLM"""
    with patch('app.agents.routing_agent.RoutingAgent._init_llm', return_value=mock_llm):
        agent = RoutingAgent(llm=mock_llm)
        return agent


def test_route_query_single_category(routing_agent):
    """Test routing to a single category"""
    question = "How do I use the API?"
    
    result = routing_agent.route_query(question)
    
    assert "categories" in result
    assert isinstance(result["categories"], list)
    assert len(result["categories"]) > 0
    assert "confidence" in result
    assert "reasoning" in result
    assert "is_multi_category" in result


def test_route_query_multi_category(routing_agent):
    """Test routing to multiple categories"""
    question = "What is the financial impact of this technical change?"
    
    # Mock response with multiple categories
    routing_agent.llm.return_value = '{"categories": ["technical_docs", "financial_data"], "confidence": {"technical_docs": 0.7, "financial_data": 0.8}, "reasoning": "Multi-category question"}'
    
    result = routing_agent.route_query(question)
    
    assert result["is_multi_category"] or len(result["categories"]) > 1


def test_route_with_hints(routing_agent):
    """Test routing with category hints"""
    question = "Some question"
    hints = ["technical_docs"]
    
    result = routing_agent.route_with_hints(question, category_hints=hints)
    
    assert "technical_docs" in result["categories"]
    assert result["confidence"].get("technical_docs", 0) >= 0.9


def test_route_with_invalid_hints(routing_agent):
    """Test routing with invalid hints falls back to normal routing"""
    question = "Some question"
    hints = ["invalid_category"]
    
    result = routing_agent.route_with_hints(question, category_hints=hints)
    
    # Should fall back to normal routing
    assert len(result["categories"]) > 0


def test_parse_routing_response_json(routing_agent):
    """Test parsing JSON routing response"""
    response_text = '{"categories": ["technical_docs"], "confidence": {"technical_docs": 0.9}, "reasoning": "Test"}'
    
    result = routing_agent._parse_routing_response(response_text)
    
    assert "categories" in result
    assert "technical_docs" in result["categories"]


def test_parse_routing_response_fallback(routing_agent):
    """Test fallback parsing when JSON is invalid"""
    response_text = "This is not JSON but mentions technical docs"
    
    result = routing_agent._parse_routing_response(response_text)
    
    # Should still extract some information
    assert "categories" in result
    assert isinstance(result["categories"], list)

