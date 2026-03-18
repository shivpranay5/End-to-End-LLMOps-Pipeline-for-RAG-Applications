from typing import Dict, List, Any, Optional
from sentence_transformers import SentenceTransformer
import numpy as np
from langchain.schema import Document

from app.core.config import settings


class FactCheckingAgent:
    """
    Fact-checking agent that validates LLM responses against retrieved documents
    and flags potential hallucinations.
    """
    
    def __init__(self, embedding_model=None):
        self.embedding_model = embedding_model or SentenceTransformer(settings.EMBEDDING_MODEL)
        self.similarity_threshold = settings.FACT_CHECK_SIMILARITY_THRESHOLD
        self.confidence_threshold = settings.FACT_CHECK_CONFIDENCE_THRESHOLD
    
    def validate_response(
        self,
        response: str,
        retrieved_documents: List[Dict[str, Any]],
        response_sources: Optional[List[Document]] = None
    ) -> Dict[str, Any]:
        """
        Validate a response against retrieved documents
        
        Args:
            response: LLM-generated response to validate
            retrieved_documents: List of retrieved document dictionaries with 'content' and 'metadata'
            response_sources: Optional list of LangChain Document objects from source_documents
            
        Returns:
            Dictionary with validation results including:
            - is_validated: Boolean indicating if response is validated
            - confidence: Confidence score (0.0 to 1.0)
            - flagged_sentences: List of sentences that lack support
            - supported_sentences: List of sentences with good support
            - hallucination_flags: List of potential hallucination flags
        """
        if not retrieved_documents and not response_sources:
            return {
                "is_validated": False,
                "confidence": 0.0,
                "flagged_sentences": [],
                "supported_sentences": [],
                "hallucination_flags": ["No source documents available for validation"],
                "warnings": []
            }
        
        # Extract document texts
        doc_texts = []
        if retrieved_documents:
            doc_texts.extend([doc.get("content", "") for doc in retrieved_documents])
        if response_sources:
            doc_texts.extend([doc.page_content for doc in response_sources])
        
        # Combine all documents into context
        context = " ".join(doc_texts)
        
        # Split response into sentences
        sentences = self._split_into_sentences(response)
        
        # Validate each sentence
        validated_sentences = []
        flagged_sentences = []
        hallucination_flags = []
        warnings = []
        
        for sentence in sentences:
            if not sentence.strip() or len(sentence.strip()) < 10:
                continue  # Skip very short sentences
            
            validation_result = self._validate_sentence(sentence, context, doc_texts)
            
            if validation_result["is_supported"]:
                validated_sentences.append({
                    "sentence": sentence,
                    "similarity": validation_result["similarity"],
                    "supporting_docs": validation_result.get("supporting_docs", [])
                })
            else:
                flagged_sentences.append({
                    "sentence": sentence,
                    "similarity": validation_result["similarity"],
                    "reason": validation_result.get("reason", "Low similarity to source documents")
                })
                
                if validation_result["similarity"] < 0.5:
                    hallucination_flags.append({
                        "sentence": sentence,
                        "confidence": 1.0 - validation_result["similarity"],
                        "reason": "Very low similarity to source documents"
                    })
        
        # Calculate overall confidence
        if len(sentences) == 0:
            confidence = 0.0
        else:
            validation_ratio = len(validated_sentences) / len(sentences)
            avg_similarity = np.mean([
                s["similarity"] for s in validated_sentences
            ]) if validated_sentences else 0.0
            confidence = (validation_ratio + avg_similarity) / 2.0
        
        # Determine if response is validated
        is_validated = (
            confidence >= self.confidence_threshold
            and len(hallucination_flags) == 0
        )
        
        # Add warnings for low confidence
        if not is_validated:
            if len(hallucination_flags) > 0:
                warnings.append(f"Found {len(hallucination_flags)} potential hallucinations")
            if confidence < self.confidence_threshold:
                warnings.append(f"Low confidence score: {confidence:.2f} (threshold: {self.confidence_threshold})")
        
        return {
            "is_validated": is_validated,
            "confidence": float(confidence),
            "flagged_sentences": flagged_sentences,
            "supported_sentences": validated_sentences,
            "hallucination_flags": hallucination_flags,
            "warnings": warnings,
            "validation_ratio": len(validated_sentences) / len(sentences) if sentences else 0.0,
            "total_sentences": len(sentences)
        }
    
    def _validate_sentence(
        self,
        sentence: str,
        context: str,
        doc_texts: List[str]
    ) -> Dict[str, Any]:
        """Validate a single sentence against context"""
        # Compute embeddings
        sentence_embedding = self.embedding_model.encode(sentence, convert_to_numpy=True)
        
        # Compute similarity to each document
        similarities = []
        for doc_text in doc_texts:
            if not doc_text.strip():
                continue
            
            # Split document into chunks for better matching
            doc_chunks = self._split_into_chunks(doc_text, chunk_size=200)
            
            for chunk in doc_chunks:
                chunk_embedding = self.embedding_model.encode(chunk, convert_to_numpy=True)
                similarity = self._cosine_similarity(sentence_embedding, chunk_embedding)
                similarities.append(similarity)
        
        if not similarities:
            return {
                "is_supported": False,
                "similarity": 0.0,
                "reason": "No document chunks available"
            }
        
        max_similarity = max(similarities)
        avg_similarity = np.mean(similarities)
        
        # Sentence is supported if max similarity meets threshold
        is_supported = max_similarity >= self.similarity_threshold
        
        return {
            "is_supported": is_supported,
            "similarity": float(max_similarity),
            "avg_similarity": float(avg_similarity),
            "supporting_docs": [
                i for i, sim in enumerate(similarities) if sim >= self.similarity_threshold
            ]
        }
    
    def _split_into_sentences(self, text: str) -> List[str]:
        """Split text into sentences"""
        import re
        # Simple sentence splitting (can be improved with nltk)
        sentences = re.split(r'[.!?]+', text)
        return [s.strip() for s in sentences if s.strip()]
    
    def _split_into_chunks(self, text: str, chunk_size: int = 200) -> List[str]:
        """Split text into chunks"""
        words = text.split()
        chunks = []
        current_chunk = []
        current_length = 0
        
        for word in words:
            word_length = len(word) + 1  # +1 for space
            if current_length + word_length > chunk_size and current_chunk:
                chunks.append(" ".join(current_chunk))
                current_chunk = [word]
                current_length = word_length
            else:
                current_chunk.append(word)
                current_length += word_length
        
        if current_chunk:
            chunks.append(" ".join(current_chunk))
        
        return chunks
    
    def _cosine_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """Compute cosine similarity between two vectors"""
        dot_product = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        return float(dot_product / (norm1 * norm2))
    
    def check_factual_claims(
        self,
        response: str,
        retrieved_documents: List[Dict[str, Any]],
        extract_claims: bool = True
    ) -> Dict[str, Any]:
        """
        Extract and check individual factual claims in the response
        
        Args:
            response: LLM-generated response
            retrieved_documents: List of retrieved documents
            extract_claims: Whether to extract individual claims
            
        Returns:
            Dictionary with claim-level validation results
        """
        validation_result = self.validate_response(response, retrieved_documents)
        
        if not extract_claims:
            return validation_result
        
        # Extract specific factual claims (simplified - can be enhanced with LLM)
        claims = self._extract_claims(response)
        
        claim_validations = []
        doc_texts = [doc.get("content", "") for doc in retrieved_documents]
        context = " ".join(doc_texts)
        
        for claim in claims:
            claim_result = self._validate_sentence(claim, context, doc_texts)
            claim_validations.append({
                "claim": claim,
                "is_supported": claim_result["is_supported"],
                "similarity": claim_result["similarity"]
            })
        
        validation_result["claim_validations"] = claim_validations
        
        return validation_result
    
    def _extract_claims(self, text: str) -> List[str]:
        """Extract factual claims from text (simplified extraction)"""
        sentences = self._split_into_sentences(text)
        
        # Filter for sentences that look like factual claims
        # (contain numbers, dates, or specific facts)
        claims = []
        for sentence in sentences:
            # Simple heuristics for factual claims
            if any(char.isdigit() for char in sentence):
                claims.append(sentence)
            elif any(word in sentence.lower() for word in ["is", "are", "was", "were", "has", "have"]):
                claims.append(sentence)
        
        return claims[:10]  # Limit to 10 claims

