"""
LangGraph orchestration workflow for multi-agent RAG system

Workflow: Route → Retrieve → Generate → Fact-Check → Synthesize
"""
from typing import Dict, List, Any, TypedDict, Optional
from langgraph.graph import StateGraph, END

from app.agents.routing_agent import RoutingAgent
from app.agents.fact_checking_agent import FactCheckingAgent
from app.agents.synthesis_agent import SynthesisAgent
from app.services.specialized_rag_service import SpecializedRAGService
from app.core.config import settings


class AgentState(TypedDict):
    """State object passed between agents in the orchestration graph"""
    query: str
    categories: List[str]
    is_multi_category: bool
    routing_result: Optional[Dict[str, Any]]
    rag_responses: Optional[Dict[str, Dict[str, Any]]]
    fact_check_results: Optional[Dict[str, Dict[str, Any]]]
    synthesized_response: Optional[Dict[str, Any]]
    final_answer: Optional[str]
    experiment_id: Optional[str]
    category_hints: Optional[List[str]]
    errors: List[str]


class MultiAgentOrchestrationGraph:
    """
    LangGraph orchestration for multi-agent RAG workflow
    """
    
    def __init__(
        self,
        routing_agent: Optional[RoutingAgent] = None,
        fact_checking_agent: Optional[FactCheckingAgent] = None,
        synthesis_agent: Optional[SynthesisAgent] = None,
        specialized_rag_service: Optional[SpecializedRAGService] = None
    ):
        self.routing_agent = routing_agent or RoutingAgent()
        self.fact_checking_agent = fact_checking_agent or FactCheckingAgent()
        self.synthesis_agent = synthesis_agent or SynthesisAgent()
        self.specialized_rag_service = specialized_rag_service or SpecializedRAGService()
        
        # Build the graph
        self.graph = self._build_graph()
    
    def _build_graph(self) -> StateGraph:
        """Build the LangGraph state machine"""
        workflow = StateGraph(AgentState)
        
        # Add nodes
        workflow.add_node("route", self._route_query)
        workflow.add_node("retrieve_and_generate", self._retrieve_and_generate)
        workflow.add_node("fact_check", self._fact_check)
        workflow.add_node("synthesize", self._synthesize)
        workflow.add_node("format_response", self._format_response)
        
        # Define edges
        workflow.set_entry_point("route")
        workflow.add_edge("route", "retrieve_and_generate")
        workflow.add_edge("retrieve_and_generate", "fact_check")
        workflow.add_edge("fact_check", "synthesize")
        workflow.add_edge("synthesize", "format_response")
        workflow.add_edge("format_response", END)
        
        return workflow.compile()
    
    def _route_query(self, state: AgentState) -> AgentState:
        """Route query to appropriate categories"""
        try:
            routing_result = self.routing_agent.route_with_hints(
                question=state["query"],
                category_hints=state.get("category_hints")
            )
            
            state["routing_result"] = routing_result
            state["categories"] = routing_result["categories"]
            state["is_multi_category"] = routing_result["is_multi_category"]
        except Exception as e:
            state["errors"].append(f"Routing error: {str(e)}")
            # Default to general_knowledge on error
            state["categories"] = ["general_knowledge"]
            state["is_multi_category"] = False
        
        return state
    
    def _retrieve_and_generate(self, state: AgentState) -> AgentState:
        """Retrieve documents and generate responses for each category"""
        categories = state.get("categories", [])
        query = state["query"]
        experiment_id = state.get("experiment_id")
        
        rag_responses = {}
        
        for category in categories:
            try:
                response = self.specialized_rag_service.process_query(
                    question=query,
                    category=category,
                    experiment_id=experiment_id
                )
                rag_responses[category] = response
            except Exception as e:
                rag_responses[category] = {
                    "error": str(e),
                    "category": category
                }
                state["errors"].append(f"RAG error for {category}: {str(e)}")
        
        state["rag_responses"] = rag_responses
        return state
    
    def _fact_check(self, state: AgentState) -> AgentState:
        """Fact-check all generated responses"""
        rag_responses = state.get("rag_responses", {})
        fact_check_results = {}
        
        for category, response in rag_responses.items():
            if "error" in response:
                continue
            
            try:
                sources = response.get("sources", [])
                answer = response.get("answer", "")
                
                fact_check_result = self.fact_checking_agent.validate_response(
                    response=answer,
                    retrieved_documents=sources
                )
                
                fact_check_results[category] = fact_check_result
            except Exception as e:
                fact_check_results[category] = {
                    "error": str(e),
                    "is_validated": False,
                    "confidence": 0.0
                }
                state["errors"].append(f"Fact-check error for {category}: {str(e)}")
        
        state["fact_check_results"] = fact_check_results
        return state
    
    def _synthesize(self, state: AgentState) -> AgentState:
        """Synthesize responses from multiple categories"""
        rag_responses = state.get("rag_responses", {})
        fact_check_results = state.get("fact_check_results", {})
        query = state["query"]
        
        try:
            synthesized = self.synthesis_agent.synthesize_responses(
                responses=rag_responses,
                query=query,
                fact_check_results=fact_check_results
            )
            
            state["synthesized_response"] = synthesized
        except Exception as e:
            state["errors"].append(f"Synthesis error: {str(e)}")
            # Fallback to first response if synthesis fails
            if rag_responses:
                first_category, first_response = next(iter(rag_responses.items()))
                state["synthesized_response"] = {
                    "answer": first_response.get("answer", ""),
                    "sources": first_response.get("sources", []),
                    "metadata": {
                        "synthesis_method": "fallback",
                        "error": str(e)
                    }
                }
        
        return state
    
    def _format_response(self, state: AgentState) -> AgentState:
        """Format final response"""
        synthesized = state.get("synthesized_response", {})
        
        if synthesized:
            state["final_answer"] = synthesized.get("answer", "")
        else:
            state["final_answer"] = "I couldn't generate a response to your question."
        
        return state
    
    async def process(
        self,
        query: str,
        category_hints: Optional[List[str]] = None,
        experiment_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Process a query through the complete multi-agent workflow
        
        Args:
            query: User question
            category_hints: Optional category hints for routing
            experiment_id: Optional experiment ID for tracking
            
        Returns:
            Complete response with all agent outputs
        """
        # Initialize state
        initial_state: AgentState = {
            "query": query,
            "categories": [],
            "is_multi_category": False,
            "routing_result": None,
            "rag_responses": None,
            "fact_check_results": None,
            "synthesized_response": None,
            "final_answer": None,
            "experiment_id": experiment_id,
            "category_hints": category_hints,
            "errors": []
        }
        
        # Run the graph (invoke is synchronous but we're in async context)
        # Run in executor to avoid blocking
        import asyncio
        loop = asyncio.get_event_loop()
        final_state = await loop.run_in_executor(None, self.graph.invoke, initial_state)
        
        # Format response
        return {
            "answer": final_state.get("final_answer", ""),
            "routing": final_state.get("routing_result", {}),
            "rag_responses": final_state.get("rag_responses", {}),
            "fact_check": final_state.get("fact_check_results", {}),
            "synthesis": final_state.get("synthesized_response", {}),
            "sources": final_state.get("synthesized_response", {}).get("sources", []),
            "errors": final_state.get("errors", []),
            "metadata": {
                "categories_used": final_state.get("categories", []),
                "is_multi_category": final_state.get("is_multi_category", False),
                "experiment_id": experiment_id
            }
        }

