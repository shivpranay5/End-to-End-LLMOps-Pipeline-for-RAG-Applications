from pydantic import BaseModel
from typing import List, Dict, Any, Optional

class RAGQuery(BaseModel):
    question: str
    experiment_id: Optional[str] = None

class RAGResponse(BaseModel):
    answer: str
    sources: List[Dict[str, Any]]
    metadata: Dict[str, Any]

class MultiAgentRAGQuery(BaseModel):
    question: str
    category_hints: Optional[List[str]] = None
    experiment_id: Optional[str] = None

class RoutingInfo(BaseModel):
    categories: List[str]
    confidence: Dict[str, float]
    reasoning: str
    is_multi_category: bool

class FactCheckResult(BaseModel):
    is_validated: bool
    confidence: float
    flagged_sentences: List[Dict[str, Any]]
    supported_sentences: List[Dict[str, Any]]
    hallucination_flags: List[Dict[str, Any]]
    warnings: List[str]

class SynthesisMetadata(BaseModel):
    synthesis_method: str
    categories_merged: List[str]
    conflicts_resolved: List[Dict[str, Any]]

class MultiAgentRAGResponse(BaseModel):
    answer: str
    sources: List[Dict[str, Any]]
    routing: Optional[RoutingInfo] = None
    fact_check: Optional[Dict[str, FactCheckResult]] = None
    synthesis: Optional[SynthesisMetadata] = None
    metadata: Dict[str, Any]
    errors: List[str] = []
