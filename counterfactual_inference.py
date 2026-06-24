from __future__ import annotations

import math
from typing import List

try:
    from .memory_construction import ExplorationIntent, MemoryEdge, MemoryGraph, TemporalInterval
    from .semantic_evaluator import TraversalPath
except ImportError:
    from memory_construction import ExplorationIntent, MemoryEdge, MemoryGraph, TemporalInterval
    from semantic_evaluator import TraversalPath


class CounterfactualInference:
    
    def __init__(self, memory_graph: MemoryGraph, rule_confidence: float = 0.75) -> None:
        self.graph = memory_graph
        self.rule_confidence = rule_confidence

    def infer_alternative_edges(
        self,
        current_path: TraversalPath,
        query: str,
        intent: ExplorationIntent,
        query_time: float | None = None,
        max_inferences: int = 5,
    ) -> List[MemoryEdge]:
        entity = current_path.terminal
        if not entity:
            return []
        candidates: List[MemoryEdge] = []
        for relation, target, conf, edge in self.graph.get_neighbors(entity, query_time, stable_threshold=0.0, include_uncertain=True):
            lowered = relation.lower()
            confidence = conf * self.rule_confidence
            if "like" in lowered:
                candidates.append(virtual_edge(entity, "inferred_interested_in", target, confidence, edge))
            if "subclass" in lowered or "type" in lowered:
                candidates.append(virtual_edge(entity, "inferred_hypernym", target, confidence * 0.7, edge))
            if "after" in lowered or "before" in lowered:
                candidates.append(virtual_edge(entity, "inferred_temporal_neighbor", target, confidence * 0.9, edge))
            if "cause" in lowered or "lead" in lowered:
                candidates.append(virtual_edge(entity, "inferred_consequence", target, confidence * 0.85, edge))
            if "occur" in lowered or "mention" in lowered:
                candidates.append(virtual_edge(entity, "inferred_may_mention", target, confidence * 0.75, edge))
        return candidates[:max_inferences]

    def infer_alternative_paths(
        self,
        current_path: TraversalPath,
        query: str,
        intent: ExplorationIntent,
        max_inferences: int = 5,
    ) -> List[TraversalPath]:
        paths = []
        for edge in self.infer_alternative_edges(current_path, query, intent, max_inferences=max_inferences):
            paths.append(current_path.extend(edge, intent))
        return paths


def virtual_edge(source: str, relation: str, target: str, confidence: float, base: MemoryEdge) -> MemoryEdge:
    return MemoryEdge(
        source=source,
        relation=relation,
        target=target,
        temporal_intervals=[base.temporal_intervals[-1] if base.temporal_intervals else TemporalInterval(0.0, math.inf)],
        confidence_scores=[confidence],
        intents=[base.current_intent()],
        evidences=[f"virtual edge inferred from {base.source}-{base.relation}-{base.target}"],
        inferred=True,
    )
