from __future__ import annotations

import time
from typing import Dict, List, Optional

try:
    from .counterfactual_inference import CounterfactualInference
    from .memory_construction import ExplorationIntent, MemoryEdge, MemoryGraph
    from .root_entity_anchor import RootEntityAnchorExtractor
    from .semantic_evaluator import SemanticEvaluator, TraversalPath
except ImportError:
    from counterfactual_inference import CounterfactualInference
    from memory_construction import ExplorationIntent, MemoryEdge, MemoryGraph
    from root_entity_anchor import RootEntityAnchorExtractor
    from semantic_evaluator import SemanticEvaluator, TraversalPath


class IntentCompatibility:
    COMPATIBLE = {
        ExplorationIntent.FACT: (),
        ExplorationIntent.CAUSAL: ("cause", "reason", "because", "lead", "consequence", "experienced_event"),
        ExplorationIntent.TEMPORAL: ("before", "after", "when", "visited", "purchased", "changed"),
        ExplorationIntent.CONTRAST: ("contrast", "different", "changed", "from", "to"),
        ExplorationIntent.EVOLUTION: ("changed", "current", "moved", "became", "from", "to"),
    }

    @classmethod
    def is_compatible(cls, relation: str, intent: ExplorationIntent, edge: Optional[MemoryEdge] = None) -> bool:
        if intent == ExplorationIntent.FACT:
            return True
        if edge and edge.current_intent() == intent:
            return True
        return any(marker in relation.lower() for marker in cls.COMPATIBLE[intent])


class MemoryRetriever:
    """Semantic evaluator-guided hybrid beam search"""

    def __init__(
        self,
        memory_graph: MemoryGraph,
        embedding_model=None,
        llm_client: str = "deepseek-v3",
        bge_model_path: str = "REAL/model/bge_m3",
        strict_bge: bool = False,
        strict_deepseek: bool = False,
        use_llm_scoring: bool = True,
        strict_llm_scoring: bool = False,
    ) -> None:
        self.graph = memory_graph
        self.semantic_evaluator = SemanticEvaluator(
            memory_graph,
            embedding_model,
            bge_model_path=bge_model_path,
            strict_bge=strict_bge,
            use_llm_scoring=use_llm_scoring,
            strict_llm_scoring=strict_llm_scoring,
        )
        self.anchor_extractor = RootEntityAnchorExtractor(llm_client, graph=memory_graph, strict=strict_deepseek)
        self.counterfactual = CounterfactualInference(memory_graph)

    def retrieve(
        self,
        query: str,
        beam_width: int = 3,
        max_depth: int = 3,
        top_m: int = 5,
        stable_threshold: float = 0.8,
        relevance_threshold: float = 0.08,
        coherence_threshold: float = 0.5,
        query_time: Optional[float] = None,
    ) -> Dict:
        query_time = time.time() if query_time is None else query_time
        include_uncertain = contains_uncertainty_request(query)
        anchors = self.anchor_extractor.extract_anchors(query, self.graph)
        final_paths: List[TraversalPath] = []

        for anchor in anchors:
            initial = TraversalPath()
            initial.append(anchor.entity, anchor.intent)
            beam = [initial]
            for _depth in range(max_depth):
                candidate_pool: List[TraversalPath] = []
                stopped_count = 0
                for path in beam:
                    current_scores = self.semantic_evaluator.score_path(path, query, anchor.entity)
                    neighbors = self._candidate_neighbors(path, query, query_time, stable_threshold, include_uncertain, top_m)
                    expanded = [path.extend(edge, path.intents[-1]) for edge in neighbors]
                    for candidate in expanded:
                        self.semantic_evaluator.score_path(candidate, query, anchor.entity)

                    if self._needs_counterfactual(expanded, relevance_threshold, coherence_threshold):
                        for edge in self.counterfactual.infer_alternative_edges(path, query, path.intents[-1], query_time=query_time, max_inferences=top_m):
                            candidate = path.extend(edge, path.intents[-1])
                            self.semantic_evaluator.score_path(candidate, query, anchor.entity)
                            expanded.append(candidate)

                    best_expanded_as = max((item.scores.get("S_AS", 0.0) for item in expanded), default=-1.0)
                    if current_scores["S_AS"] >= best_expanded_as:
                        final_paths.append(path)
                        stopped_count += 1
                    else:
                        candidate_pool.extend(item for item in expanded if item.scores.get("S_AS", 0.0) > current_scores["S_AS"])

                if stopped_count == len(beam) or not candidate_pool:
                    break
                candidate_pool.sort(key=lambda item: item.scores.get("S", 0.0), reverse=True)
                beam = candidate_pool[:beam_width]
            final_paths.extend(beam)

        return aggregate_evidence(query, final_paths)

    def _candidate_neighbors(
        self,
        path: TraversalPath,
        query: str,
        query_time: float,
        stable_threshold: float,
        include_uncertain: bool,
        top_m: int,
    ) -> List[MemoryEdge]:
        neighbors = self.graph.get_neighbors(path.terminal, query_time, stable_threshold, include_uncertain=include_uncertain)
        filtered = [
            edge
            for relation, _target, _conf, edge in neighbors
            if edge.target not in path.entities and IntentCompatibility.is_compatible(relation, path.intents[-1], edge)
        ]
        texts = [edge_candidate_text(edge) for edge in filtered]
        scores = self.semantic_evaluator.query_relevance_many(query, texts)
        return [edge for _score, edge in sorted(zip(scores, filtered), key=lambda item: item[0], reverse=True)][:top_m]

    def _needs_counterfactual(self, expanded: List[TraversalPath], relevance_threshold: float, coherence_threshold: float) -> bool:
        if not expanded:
            return True
        return (
            max(path.scores.get("S_QR", 0.0) for path in expanded) < relevance_threshold
            or max(path.scores.get("S_LC", 0.0) for path in expanded) < coherence_threshold
        )


def aggregate_evidence(query: str, paths: List[TraversalPath]) -> Dict:
    unique_paths = []
    seen_paths = set()
    for path in paths:
        signature = tuple((edge.source, edge.relation, edge.target, edge.inferred) for edge in path.edge_trace)
        if signature and signature in seen_paths:
            continue
        seen_paths.add(signature)
        unique_paths.append(path)

    edges = {}
    entities = set()
    for path in unique_paths:
        entities.update(path.entities)
        for edge in path.edge_trace:
            key = (edge.source, edge.relation, edge.target, edge.inferred)
            edges[key] = {
                "source": edge.source,
                "relation": edge.relation,
                "target": edge.target,
                "confidence": edge.confidence_scores[-1] if edge.confidence_scores else 0.0,
                "intent": edge.current_intent().value,
                "inferred": edge.inferred,
                "evidence": edge.evidences[-1] if edge.evidences else "",
            }

    sorted_paths = sorted(unique_paths, key=lambda path: path.scores.get("S", 0.0), reverse=True)
    return {
        "query": query,
        "paths": [path.to_dict() for path in sorted_paths],
        "edges": list(edges.values()),
        "entities": sorted(entities),
        "num_paths": len(sorted_paths),
        "num_edges": len(edges),
        "compact_subgraph": "\n".join(path.to_text() for path in sorted_paths if path.relations),
    }


def contains_uncertainty_request(query: str) -> bool:
    return any(marker in query.lower() for marker in ("maybe", "guess", "speculate", "uncertain", "might"))


def edge_candidate_text(edge: MemoryEdge) -> str:
    return f"{edge.relation} {edge.target} {edge.evidences[-1] if edge.evidences else ''}"
