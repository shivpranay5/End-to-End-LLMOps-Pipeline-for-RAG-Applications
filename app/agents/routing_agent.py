from typing import Dict, List, Any, Tuple, Optional
from langchain.llms import HuggingFacePipeline
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import json
import re

from app.core.config import settings


class RoutingAgent:
    """
    Query routing agent that classifies incoming questions and routes them
    to appropriate specialized RAG pipelines.
    """
    
    def __init__(self, llm=None):
        self.llm = llm or self._init_llm()
        self.categories = settings.DOCUMENT_CATEGORIES + ["multi_category"]
        self.confidence_threshold = settings.ROUTING_CONFIDENCE_THRESHOLD
        self.multi_category_threshold = settings.ROUTING_MULTI_CATEGORY_THRESHOLD
    
    def _init_llm(self):
        from app.utils.llm_factory import LLMFactory
        return LLMFactory.create_llm()
    
    def _create_routing_prompt(self, question: str) -> str:
        """Create prompt for query classification"""
        categories_list = ", ".join(settings.DOCUMENT_CATEGORIES)
        
        prompt = f"""You are a query routing agent. Classify the following question into one or more categories.

Available categories:
1. technical_docs - Questions about technical documentation, APIs, code, software architecture
2. financial_data - Questions about financial data, stocks, markets, economics, company finances
3. general_knowledge - General questions, facts, or information that don't fit technical or financial categories

Question: {question}

Respond in JSON format with:
- "categories": list of relevant categories (can be one or more)
- "confidence": confidence score for each category (0.0 to 1.0)
- "reasoning": brief explanation of the classification

Example response:
{{"categories": ["technical_docs"], "confidence": {{"technical_docs": 0.9}}, "reasoning": "Question is about API documentation"}}

Response:"""
        
        return prompt
    
    def route_query(self, question: str) -> Dict[str, Any]:
        """
        Route a query to appropriate category/categories
        
        Args:
            question: User question
            
        Returns:
            Dictionary with:
            - categories: List of categories to search
            - confidence: Confidence scores per category
            - reasoning: Explanation of routing decision
            - is_multi_category: Boolean indicating if multiple categories needed
        """
        prompt = self._create_routing_prompt(question)
        
        # Get LLM response
        response_text = self.llm(prompt)
        
        # Parse response (handle different response formats)
        routing_result = self._parse_routing_response(response_text)
        
        # Determine if multi-category is needed
        categories = routing_result.get("categories", [])
        confidences = routing_result.get("confidence", {})
        
        # Filter categories by confidence threshold
        filtered_categories = [
            cat for cat in categories
            if cat in settings.DOCUMENT_CATEGORIES
            and confidences.get(cat, 0.0) >= self.confidence_threshold
        ]
        
        # If multiple categories meet threshold or one category has low confidence, use multi-category
        is_multi_category = (
            len(filtered_categories) > 1
            or (len(filtered_categories) == 1 
                and confidences.get(filtered_categories[0], 0.0) < 0.85)
            or any(
                confidences.get(cat, 0.0) >= self.multi_category_threshold
                for cat in settings.DOCUMENT_CATEGORIES
                if cat not in filtered_categories
            )
        )
        
        # If multi-category, include all categories above threshold
        if is_multi_category:
            multi_categories = [
                cat for cat in settings.DOCUMENT_CATEGORIES
                if confidences.get(cat, 0.0) >= self.multi_category_threshold
            ]
            if not multi_categories:
                # Fallback to all categories if none meet threshold
                multi_categories = settings.DOCUMENT_CATEGORIES
            filtered_categories = list(set(multi_categories))
        
        # Default to general_knowledge if no categories match
        if not filtered_categories:
            filtered_categories = ["general_knowledge"]
            confidences["general_knowledge"] = 0.5
            routing_result["reasoning"] = "Defaulted to general_knowledge due to low confidence"
        
        return {
            "categories": filtered_categories,
            "confidence": confidences,
            "reasoning": routing_result.get("reasoning", "Classification completed"),
            "is_multi_category": is_multi_category or len(filtered_categories) > 1,
            "original_response": response_text
        }
    
    def _parse_routing_response(self, response_text: str) -> Dict[str, Any]:
        """Parse LLM response into structured format"""
        # Try to extract JSON from response
        json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
        
        if json_match:
            try:
                parsed = json.loads(json_match.group(0))
                # Ensure proper format
                if "categories" not in parsed:
                    parsed["categories"] = []
                if "confidence" not in parsed:
                    parsed["confidence"] = {}
                if isinstance(parsed.get("confidence"), list):
                    # Convert list to dict if needed
                    conf_dict = {}
                    for i, cat in enumerate(parsed.get("categories", [])):
                        if i < len(parsed["confidence"]):
                            conf_dict[cat] = parsed["confidence"][i]
                    parsed["confidence"] = conf_dict
                return parsed
            except json.JSONDecodeError:
                pass
        
        # Fallback parsing if JSON extraction fails
        categories = []
        confidence = {}
        
        # Try to find category mentions in text
        response_lower = response_text.lower()
        for cat in settings.DOCUMENT_CATEGORIES:
            if cat.replace("_", " ") in response_lower or cat in response_lower:
                categories.append(cat)
                confidence[cat] = 0.7  # Default confidence
        
        if not categories:
            categories = ["general_knowledge"]
            confidence["general_knowledge"] = 0.5
        
        return {
            "categories": categories,
            "confidence": confidence,
            "reasoning": "Parsed from text response"
        }
    
    def route_with_hints(
        self,
        question: str,
        category_hints: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """
        Route query with optional category hints
        
        Args:
            question: User question
            category_hints: Optional list of suggested categories
            
        Returns:
            Routing result (same format as route_query)
        """
        if category_hints:
            # Validate hints
            valid_hints = [
                hint for hint in category_hints
                if hint in settings.DOCUMENT_CATEGORIES
            ]
            
            if valid_hints:
                # Use hints directly with high confidence
                return {
                    "categories": valid_hints,
                    "confidence": {hint: 0.9 for hint in valid_hints},
                    "reasoning": f"Used provided category hints: {valid_hints}",
                    "is_multi_category": len(valid_hints) > 1,
                    "original_response": "Category hints provided"
                }
        
        # Fall back to normal routing
        return self.route_query(question)

