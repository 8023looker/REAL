from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import List, Optional

try:
    from .memory_construction import ExplorationIntent, MemoryGraph, canonical_entity, coerce_intent, infer_intent
except ImportError:
    from memory_construction import ExplorationIntent, MemoryGraph, canonical_entity, coerce_intent, infer_intent


ROOT_ENTITY_PROMPT = """
You are a root entity anchoring and intent decoupling module for memory retrieval.

Given a user query, identify only the core entities that should serve as graph
traversal roots. For each root, assign one exploration intent.

Allowed intents: FACT, CAUSAL, TEMPORAL, CONTRAST, EVOLUTION.

Query: {query}
Known entities: {entities}

Return strict JSON only:
{{
  "anchors": [
    {{"entity": "user", "intent": "FACT", "confidence": 0.9}}
  ]
}}
"""


@dataclass
class RootEntityAnchor:
    entity: str
    intent: ExplorationIntent
    confidence: float = 1.0


class RootEntityAnchorExtractor:
    def __init__(self, llm_client: str = "deepseek-v3", graph: Optional[MemoryGraph] = None, strict: bool = False) -> None:
        self.llm_client = llm_client
        self.graph = graph
        self.strict = strict

    def extract_anchors(self, query: str, graph: Optional[MemoryGraph] = None) -> List[RootEntityAnchor]:
        graph = graph or self.graph
        if self.llm_client:
            try:
                anchors = self._extract_with_llm(query, graph)
                if anchors:
                    return anchors
            except Exception as exc:
                if self.strict:
                    raise RuntimeError(f"DeepSeek anchor extraction failed: {exc}") from exc
        return self._extract_with_heuristics(query, graph)

    def _extract_with_llm(self, query: str, graph: Optional[MemoryGraph]) -> List[RootEntityAnchor]:
        entities = sorted(graph.entities) if graph else []
        prompt = ROOT_ENTITY_PROMPT.format(query=query, entities=entities[:200])
        response = call_deepseek(prompt)
        payload = response.get("resp_str", response)
        if isinstance(payload, str):
            payload = json.loads(payload.strip().removeprefix("```json").removesuffix("```"))
        raw_anchors = payload if isinstance(payload, list) else payload.get("anchors", [])
        anchors = []
        for item in raw_anchors:
            entity = canonical_entity(item.get("entity", ""))
            if not entity:
                continue
            anchors.append(RootEntityAnchor(entity, coerce_intent(item.get("intent", "FACT")), float(item.get("confidence", 0.8))))
        return anchors

    def _extract_with_heuristics(self, query: str, graph: Optional[MemoryGraph]) -> List[RootEntityAnchor]:
        intent = infer_intent(query)
        if not graph:
            return [RootEntityAnchor("user", intent, 0.6)]
        query_tokens = tokenize(query)
        anchors = []
        for entity in sorted(graph.entities, key=len, reverse=True):
            entity_tokens = set(entity.replace("_", " ").split())
            if entity_tokens and entity_tokens & query_tokens:
                anchors.append(RootEntityAnchor(entity, intent, 0.9))
        if "user" in graph.entities and any(word in query.lower() for word in ("user", "i", "me", "my")):
            anchors.insert(0, RootEntityAnchor("user", intent, 1.0))
        if not anchors and "user" in graph.entities:
            anchors.append(RootEntityAnchor("user", intent, 0.6))
        return dedupe_anchors(anchors)[:5]


def tokenize(text: str) -> set[str]:
    return {canonical_entity(token) for token in re.findall(r"[A-Za-z0-9]+", text.lower()) if len(token) > 1}


def dedupe_anchors(anchors: List[RootEntityAnchor]) -> List[RootEntityAnchor]:
    seen = set()
    result = []
    for anchor in anchors:
        if anchor.entity not in seen:
            result.append(anchor)
            seen.add(anchor.entity)
    return result


def call_deepseek(prompt: str) -> dict:
    try:
        from .api_tools import chat_completions_with_backoff
    except ImportError:
        from api_tools import chat_completions_with_backoff
    return chat_completions_with_backoff(prompt)
