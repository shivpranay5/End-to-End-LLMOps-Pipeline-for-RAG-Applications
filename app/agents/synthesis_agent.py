from typing import Dict, List, Any, Optional
from langchain.llms import HuggingFacePipeline
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from langchain.prompts import PromptTemplate
from collections import Counter
import re

from app.core.config import settings


class SynthesisAgent:
    """
    Response synthesis agent that combines outputs from multiple retrievers/models
    and resolves conflicts between different RAG pipeline responses.
    """
    
    def __init__(self, llm=None):
        self.llm = llm or self._init_llm()
        self.max_sources = settings.SYNTHESIS_MAX_SOURCES
        self.conflict_resolution = settings.SYNTHESIS_CONFLICT_RESOLUTION
    
    def _init_llm(self):
        from app.utils.llm_factory import LLMFactory
        return LLMFactory.create_llm()
    
    def synthesize_responses(
        self,
        responses: Dict[str, Dict[str, Any]],
        query: str,
        fact_check_results: Optional[Dict[str, Dict[str, Any]]] = None
    ) -> Dict[str, Any]:
        """
        Synthesize multiple RAG responses into a single coherent response
        
        Args:
            responses: Dictionary mapping category to response dict with 'answer' and 'sources'
            query: Original query
            fact_check_results: Optional fact-check results per category
            
        Returns:
            Dictionary with synthesized response and metadata
        """
        if not responses:
            return {
                "answer": "I couldn't find any relevant information to answer your question.",
                "sources": [],
                "metadata": {
                    "synthesis_method": self.conflict_resolution,
                    "categories_merged": [],
                    "conflicts_resolved": []
                }
            }
        
        # Filter out error responses
        valid_responses = {
            cat: resp for cat, resp in responses.items()
            if "error" not in resp and "answer" in resp
        }
        
        if not valid_responses:
            return {
                "answer": "I encountered errors while processing your question.",
                "sources": [],
                "metadata": {
                    "synthesis_method": "error",
                    "categories_merged": list(responses.keys()),
                    "errors": [resp.get("error") for resp in responses.values() if "error" in resp]
                }
            }
        
        # If only one response, return it (with synthesis metadata)
        if len(valid_responses) == 1:
            category, response = next(iter(valid_responses.items()))
            return {
                "answer": response["answer"],
                "sources": response.get("sources", []),
                "metadata": {
                    "synthesis_method": "single_source",
                    "categories_merged": [category],
                    "conflicts_resolved": []
                }
            }
        
        # Collect all sources (create copies to avoid mutating input)
        all_sources = []
        for cat, resp in valid_responses.items():
            sources = resp.get("sources", [])
            # Create copies with category added to metadata
            for source in sources:
                source_copy = {
                    **source,
                    "category": cat,
                    "original_category": cat
                }
                all_sources.append(source_copy)
        
        # Remove duplicate sources (by content)
        unique_sources = self._deduplicate_sources(all_sources)
        
        # Limit sources
        unique_sources = unique_sources[:self.max_sources]
        
        # Synthesize based on conflict resolution method
        if self.conflict_resolution == "weighted_majority":
            synthesized = self._weighted_majority_synthesis(
                valid_responses, query, unique_sources, fact_check_results
            )
        elif self.conflict_resolution == "merge":
            synthesized = self._merge_synthesis(
                valid_responses, query, unique_sources, fact_check_results
            )
        else:  # first_source
            synthesized = self._first_source_synthesis(
                valid_responses, query, unique_sources, fact_check_results
            )
        
        # Detect and resolve conflicts
        conflicts = self._detect_conflicts(valid_responses)
        resolved_conflicts = self._resolve_conflicts(conflicts, unique_sources)
        
        synthesized["metadata"]["conflicts_resolved"] = resolved_conflicts
        synthesized["metadata"]["categories_merged"] = list(valid_responses.keys())
        synthesized["sources"] = unique_sources
        
        return synthesized
    
    def _weighted_majority_synthesis(
        self,
        responses: Dict[str, Dict[str, Any]],
        query: str,
        sources: List[Dict[str, Any]],
        fact_check_results: Optional[Dict[str, Dict[str, Any]]] = None
    ) -> Dict[str, Any]:
        """Synthesize using weighted majority based on fact-check confidence"""
        # Build context from sources
        context_parts = []
        for source in sources:
            context_parts.append(
                f"[{source.get('category', 'unknown')}] {source.get('content', '')}"
            )
        context = "\n\n".join(context_parts)
        
        # Build synthesis prompt
        answer_parts = []
        for cat, resp in responses.items():
            answer = resp.get("answer", "")
            # Get fact-check confidence if available
            confidence = 1.0
            if fact_check_results and cat in fact_check_results:
                confidence = fact_check_results[cat].get("confidence", 1.0)
            
            answer_parts.append(f"[{cat} - confidence: {confidence:.2f}] {answer}")
        
        answers_text = "\n\n".join(answer_parts)
        
        prompt_template = PromptTemplate(
            template="""
            Combine the following answers from different sources into a single, coherent, and accurate response.
            Weight the information based on the confidence scores.
            If there are conflicts, prioritize information from sources with higher confidence.
            
            Query: {query}
            
            Context from documents:
            {context}
            
            Answers from different categories:
            {answers}
            
            Provide a single, comprehensive answer that synthesizes the information above:
            """,
            input_variables=["query", "context", "answers"]
        )
        
        prompt = prompt_template.format(
            query=query,
            context=context,
            answers=answers_text
        )
        
        synthesized_answer = self.llm(prompt)
        
        return {
            "answer": synthesized_answer.strip(),
            "metadata": {
                "synthesis_method": "weighted_majority"
            }
        }
    
    def _merge_synthesis(
        self,
        responses: Dict[str, Dict[str, Any]],
        query: str,
        sources: List[Dict[str, Any]],
        fact_check_results: Optional[Dict[str, Dict[str, Any]]] = None
    ) -> Dict[str, Any]:
        """Synthesize by merging all responses"""
        # Build context from sources
        context_parts = []
        for source in sources:
            context_parts.append(
                f"[{source.get('category', 'unknown')}] {source.get('content', '')}"
            )
        context = "\n\n".join(context_parts)
        
        # Build merged answers
        answer_parts = []
        for cat, resp in responses.items():
            answer = resp.get("answer", "")
            answer_parts.append(f"[{cat}] {answer}")
        
        answers_text = "\n\n".join(answer_parts)
        
        prompt_template = PromptTemplate(
            template="""
            Merge the following answers from different sources into a single, coherent response.
            Combine complementary information and avoid redundancy.
            
            Query: {query}
            
            Context from documents:
            {context}
            
            Answers to merge:
            {answers}
            
            Provide a merged, comprehensive answer:
            """,
            input_variables=["query", "context", "answers"]
        )
        
        prompt = prompt_template.format(
            query=query,
            context=context,
            answers=answers_text
        )
        
        synthesized_answer = self.llm(prompt)
        
        return {
            "answer": synthesized_answer.strip(),
            "metadata": {
                "synthesis_method": "merge"
            }
        }
    
    def _first_source_synthesis(
        self,
        responses: Dict[str, Dict[str, Any]],
        query: str,
        sources: List[Dict[str, Any]],
        fact_check_results: Optional[Dict[str, Dict[str, Any]]] = None
    ) -> Dict[str, Any]:
        """Use first response as-is"""
        first_category, first_response = next(iter(responses.items()))
        
        return {
            "answer": first_response.get("answer", ""),
            "metadata": {
                "synthesis_method": "first_source",
                "primary_category": first_category
            }
        }
    
    def _deduplicate_sources(self, sources: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Remove duplicate sources based on content similarity"""
        seen_contents = set()
        unique_sources = []
        
        for source in sources:
            content = source.get("content", "").strip()
            # Create a hash-like key from content (first 200 chars)
            content_key = content[:200].lower().strip()
            
            if content_key not in seen_contents:
                seen_contents.add(content_key)
                unique_sources.append(source)
        
        return unique_sources
    
    def _detect_conflicts(
        self,
        responses: Dict[str, Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Detect conflicts between different responses"""
        conflicts = []
        answers = [resp.get("answer", "") for resp in responses.values()]
        
        # Simple conflict detection based on contradictory statements
        # This is a simplified version - can be enhanced with semantic similarity
        
        for i, answer1 in enumerate(answers):
            for j, answer2 in enumerate(answers[i+1:], start=i+1):
                # Check for contradiction keywords
                if self._has_contradiction(answer1, answer2):
                    conflicts.append({
                        "category_1": list(responses.keys())[i],
                        "answer_1": answer1[:200],
                        "category_2": list(responses.keys())[j],
                        "answer_2": answer2[:200],
                        "type": "potential_contradiction"
                    })
        
        return conflicts
    
    def _has_contradiction(self, text1: str, text2: str) -> bool:
        """Simple heuristic to detect contradictions"""
        negation_words = ["not", "no", "never", "none", "cannot", "won't", "doesn't"]
        affirmation_words = ["yes", "is", "are", "can", "will", "does"]
        
        text1_lower = text1.lower()
        text2_lower = text2.lower()
        
        # Check if one has negation and other doesn't for similar topics
        has_negation_1 = any(word in text1_lower for word in negation_words)
        has_negation_2 = any(word in text2_lower for word in negation_words)
        
        # Simple contradiction detection
        if has_negation_1 != has_negation_2:
            # Check if they're talking about similar things (very simple check)
            common_words = set(text1_lower.split()) & set(text2_lower.split())
            if len(common_words) > 3:  # At least 3 common words
                return True
        
        return False
    
    def _resolve_conflicts(
        self,
        conflicts: List[Dict[str, Any]],
        sources: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Resolve conflicts using source information"""
        resolved = []
        
        for conflict in conflicts:
            # Try to resolve by checking sources
            resolved_conflict = {
                **conflict,
                "resolution": "flagged_for_review",
                "resolved": False
            }
            
            # If sources are available, prefer the one with more supporting documents
            cat1_sources = [s for s in sources if s.get("category") == conflict["category_1"]]
            cat2_sources = [s for s in sources if s.get("category") == conflict["category_2"]]
            
            if len(cat1_sources) > len(cat2_sources):
                resolved_conflict["resolution"] = f"Preferred {conflict['category_1']} (more sources)"
            elif len(cat2_sources) > len(cat1_sources):
                resolved_conflict["resolution"] = f"Preferred {conflict['category_2']} (more sources)"
            
            resolved.append(resolved_conflict)
        
        return resolved

