"""
Tests for Fact-Checking Agent
"""
import pytest
from unittest.mock import MagicMock, patch
from app.agents.fact_checking_agent import FactCheckingAgent


@pytest.fixture
def mock_embedding_model():
    """Mock embedding model"""
    mock = MagicMock()
    mock.encode.return_value = [[0.1, 0.2, 0.3]] * 10  # Mock embedding vector
    return mock


@pytest.fixture
def fact_checking_agent(mock_embedding_model):
    """Create fact-checking agent with mocked embedding model"""
    with patch('app.agents.fact_checking_agent.SentenceTransformer', return_value=mock_embedding_model):
        agent = FactCheckingAgent(embedding_model=mock_embedding_model)
        # Mock cosine similarity to return high similarity
        agent._cosine_similarity = lambda x, y: 0.85
        return agent


def test_validate_response_high_similarity(fact_checking_agent):
    """Test validation with high similarity to sources"""
    response = "This is a valid response based on the documents."
    documents = [
        {"content": "This is a valid response based on the documents.", "metadata": {}}
    ]
    
    result = fact_checking_agent.validate_response(response, documents)
    
    assert "is_validated" in result
    assert "confidence" in result
    assert "flagged_sentences" in result
    assert "supported_sentences" in result


def test_validate_response_low_similarity(fact_checking_agent):
    """Test validation with low similarity (potential hallucination)"""
    # Mock low similarity
    fact_checking_agent._cosine_similarity = lambda x, y: 0.3
    
    response = "This is completely unrelated information."
    documents = [
        {"content": "Some unrelated document content.", "metadata": {}}
    ]
    
    result = fact_checking_agent.validate_response(response, documents)
    
    assert len(result.get("hallucination_flags", [])) > 0 or result.get("confidence", 1.0) < 0.5


def test_validate_response_no_documents(fact_checking_agent):
    """Test validation when no documents are provided"""
    response = "Some response"
    documents = []
    
    result = fact_checking_agent.validate_response(response, documents)
    
    assert result["is_validated"] is False
    assert result["confidence"] == 0.0
    assert len(result["hallucination_flags"]) > 0


def test_validate_sentence(fact_checking_agent):
    """Test validation of a single sentence"""
    sentence = "This is a test sentence."
    context = "This is a test sentence in the context."
    doc_texts = [context]
    
    result = fact_checking_agent._validate_sentence(sentence, context, doc_texts)
    
    assert "is_supported" in result
    assert "similarity" in result
    assert isinstance(result["similarity"], (int, float))


def test_check_factual_claims(fact_checking_agent):
    """Test checking individual factual claims"""
    response = "The price is $100. The date is 2024-01-01."
    documents = [
        {"content": "The price is $100.", "metadata": {}},
        {"content": "The date is 2024-01-01.", "metadata": {}}
    ]
    
    result = fact_checking_agent.check_factual_claims(response, documents)
    
    assert "claim_validations" in result or "is_validated" in result

