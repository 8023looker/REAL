"""
Root Entity Anchor
"""

import json
from typing import Dict, List, Tuple, Optional, Set
from dataclasses import dataclass, field
from enum import Enum
import numpy as np
from memory_construction import (
    MemoryGraph, ExplorationIntent, MemoryEdge, TemporalInterval
)
from api_tools import *
from semantic_evaluator import *


_ROOT_ENTITY_EXTRACTION="""
You are a root entity anchoring and intent decoupling module for memory retrieval.

Given a user query, identify only the core entities that should serve as starting points for memory graph traversal.
For each selected entity, assign exactly one exploration intent.

Allowed intent labels:
FACT, CAUSAL, TEMPORAL, CONTRAST, EVOLUTION

Intent definitions:
FACT: The query asks for a factual attribute, identity, location, preference, ownership, or direct relation.
CAUSAL: The query asks for a reason, cause, motivation, consequence, or explanation.
TEMPORAL: The query involves time, ordering, before/after relations, duration, or historical state.
CONTRAST: The query compares entities, asks for differences, conflicts, alternatives, or A-vs-B relations.
EVOLUTION: The query asks about change, transition, replacement, update, progression, or state evolution over time.

Selection rules:
1. Extract only entities useful as graph retrieval anchors.
2. Prefer specific named entities, objects, events, locations, or concepts over generic words.
3. Do not extract relation words, question words, or abstract intent words as entities.
4. If one entity has multiple possible intents, choose the most query-relevant intent.
5. If the query contains no useful root entity, return [].

Input query:
{query}

### Return Format:
```json
[
{{"entity": "<root_entity>", "intent": "<FACT|CAUSAL|TEMPORAL|CONTRAST|EVOLUTION>"}}
]
```
"""


class RootEntityAnchor:
    """Root entity with its exploration intent"""
    
    def __init__(self, entity: str, intent: ExplorationIntent):
        self.entity = entity
        self.intent = intent


class RootEntityAnchorExtractor:
    """Extracts root entities and their intents from queries"""
    
    def __init__(self, llm_client='deepseek-v3'):
        self.llm_client = llm_client
    
    def extract_anchors(self, query: str) -> List[RootEntityAnchor]:
        """
        Extract root entities and their intents from query.
        
        Args:
            query: User query
            
        Returns:
            List of RootEntityAnchor objects
        """
        if self.llm_client: # DeepSeek-V3
            return self._extract_with_llm(query)
        else:
            return self._extract_with_heuristics(query)
    
    def _extract_with_heuristics(self, query: str) -> List[RootEntityAnchor]:
        """Simple heuristic-based extraction"""
        anchors = []
        
        # Try to infer intent from query keywords
        intent = self._infer_intent_from_query(query)
        
        # Extract simple nouns as entities (simplified)
        words = query.lower().split()
        for word in words:
            if len(word) > 2 and word not in ["the", "and", "or", "is", "was", "why", "what", "how", "when", "where"]:
                anchors.append(RootEntityAnchor(word, intent))
        
        return anchors[:3]  # Limit to top 3
    
    def _extract_with_llm(self, query: str) -> List[RootEntityAnchor]:
        """Extract using LLM"""
        if not self.llm_client:
            return []
        
#         prompt = f"""Extract root entities and their exploration intents from this query.
# Return JSON with list of objects containing 'entity' and 'intent' fields.
# Intent can be: FACT, CAUSAL, TEMPORAL, CONTRAST, EVOLUTION

# Query: {query}

# Return only valid JSON array."""
        prompt = _ROOT_ENTITY_EXTRACTION.format(
            query=query
        )
        
        try:
            response = chat_completions_with_backoff(prompt)
            anchors_data = response['resp_str']
            
            anchors = []
            for item in anchors_data:
                intent_str = item.get("intent", "FACT")
                try:
                    intent = ExplorationIntent[intent_str]
                except:
                    intent = ExplorationIntent.FACT
                
                anchors.append(RootEntityAnchor(item.get("entity", ""), intent))
            
            return anchors
        except Exception as e:
            print(f"Error in LLM-based extraction: {e}")
            return []
    
    def _infer_intent_from_query(self, query: str) -> ExplorationIntent:
        """Infer intent from query text"""
        query_lower = query.lower()
        
        if any(word in query_lower for word in ["why", "because", "cause", "reason"]):
            return ExplorationIntent.CAUSAL
        elif any(word in query_lower for word in ["when", "before", "after", "temporal", "sequence"]):
            return ExplorationIntent.TEMPORAL
        elif any(word in query_lower for word in ["but", "instead", "different", "contrast"]):
            return ExplorationIntent.CONTRAST
        elif any(word in query_lower for word in ["changed", "evolved", "became", "different now"]):
            return ExplorationIntent.EVOLUTION
        else:
            return ExplorationIntent.FACT