"""
Memory Retrieval Module
Implements semantic evaluator-guided hybrid beam search.
"""

import json
from typing import Dict, List, Tuple, Optional, Set
from dataclasses import dataclass, field
from enum import Enum
import numpy as np
from FlagEmbedding import BGEM3FlagModel

from memory_construction import (
    MemoryGraph, ExplorationIntent, MemoryEdge, TemporalInterval
)
from api_tools import *
from semantic_evaluator import *
from root_entity_anchor import *
from counterfactual_inference import *


def compute_similarity_bge_m3(model: BGEM3FlagModel, sentences_1: List[str], sentences_2: List[str],
                             batch_size: int = 12, max_length: int = 8192) -> np.ndarray:
    """Compute similarity matrix using BGEM3FlagModel following example usage.

    Returns a numpy array of shape (len(sentences_1), len(sentences_2)).
    """
    enc1 = model.encode(sentences_1, batch_size=batch_size, max_length=max_length)
    enc2 = model.encode(sentences_2, batch_size=batch_size, max_length=max_length)

    vecs1 = enc1.get('dense_vecs') if isinstance(enc1, dict) else enc1
    vecs2 = enc2.get('dense_vecs') if isinstance(enc2, dict) else enc2

    a1 = np.array(vecs1, dtype=np.float32)
    a2 = np.array(vecs2, dtype=np.float32)

    try:
        sim = a1 @ a2.T
    except Exception:
        sim = np.zeros((a1.shape[0], a2.shape[0]), dtype=np.float32)
        for i in range(a1.shape[0]):
            for j in range(a2.shape[0]):
                sim[i, j] = float(np.dot(a1[i], a2[j]))
    return sim


class IntentCompatibility:
    """Helper class to determine intent compatibility"""
    
    COMPATIBLE_RELATIONS = {
        ExplorationIntent.CAUSAL: ["causes", "leads_to", "because", "reason"],
        ExplorationIntent.TEMPORAL: ["precedes", "follows", "before", "after"],
        ExplorationIntent.CONTRAST: ["contrasts_with", "differs_from", "opposite_of"],
        ExplorationIntent.EVOLUTION: ["evolved_to", "changed_to", "became", "transformed"],
        ExplorationIntent.FACT: None,  # All relations compatible
    }
    
    @classmethod
    def is_compatible(cls, relation: str, intent: ExplorationIntent) -> bool:
        """Check if a relation is compatible with an intent"""
        if intent == ExplorationIntent.FACT:
            return True
        
        compatible_rels = cls.COMPATIBLE_RELATIONS.get(intent, [])
        if compatible_rels is None:
            return True
        
        return any(rel.lower() in relation.lower() for rel in compatible_rels)


class MemoryRetriever:
    """
    Main memory retrieval module using semantic evaluator-guided hybrid beam search.
    """
    
    def __init__(self, memory_graph: MemoryGraph, embedding_model=None, llm_client='deepseek-v3'):
        """
        Initialize retriever
        
        Args:
            memory_graph: The memory graph to search
            embedding_model: Embedding function for semantic scoring
            llm_client: LLM client for entity extraction
        """
        self.graph = memory_graph
        self.semantic_evaluator = SemanticEvaluator(embedding_model)
        self.anchor_extractor = RootEntityAnchorExtractor(llm_client)
        self.counterfactual = CounterfactualInference(memory_graph)
    
    def retrieve(self, query: str, beam_width: int = 3, max_depth: int = 5,
                stable_threshold: float = 0.8,
                relevance_threshold: float = 0.3,
                coherence_threshold: float = 0.5,
                query_time: Optional[float] = None) -> Dict:
        """
        Retrieve memory subset relevant to query using beam search.
        
        Args:
            query: User query
            beam_width: Beam width for search
            max_depth: Maximum search depth
            stable_threshold: Confidence threshold for stable facts
            relevance_threshold: Minimum query relevance score
            coherence_threshold: Minimum logical coherence score
            query_time: Reference time for temporal filtering
            
        Returns:
            Retrieved memory subset and paths
        """
        # Extract root entity anchors
        anchors = self.anchor_extractor.extract_anchors(query)
        
        if not anchors:
            # Fallback: return empty result
            return {
                "paths": [],
                "edges": [],
                "query": query,
                "entities": []
            }
        
        all_final_paths = []
        
        # Beam search from each root entity
        for anchor in anchors:
            final_paths = self._beam_search_from_root(
                anchor.entity, anchor.intent, query,
                beam_width, max_depth, stable_threshold,
                relevance_threshold, coherence_threshold,
                query_time
            )
            all_final_paths.extend(final_paths)
        
        # Aggregate evidence
        result = self._aggregate_evidence(all_final_paths, query)
        result_str = self._aggregate_subgraph(all_final_paths, query)
        
        return result_str
    
    def _beam_search_from_root(self, root_entity: str, intent: ExplorationIntent,
                            query: str, beam_width: int, max_depth: int,
                            stable_threshold: float,
                            relevance_threshold: float,
                            coherence_threshold: float,
                            query_time: Optional[float]) -> List[TraversalPath]:
        """
        Perform beam search from a single root entity.
        Implements Algorithm 1 from method.tex
        """
        final_paths = []
        
        # Initialize beam
        initial_path = TraversalPath()
        initial_path.append(root_entity, intent)
        current_beam = [initial_path]
        
        for depth in range(max_depth):
            if not current_beam:
                break
            
            candidate_paths = []
            
            for path in current_beam:
                current_entity = path.entities[-1]
                current_intent = path.intents[-1]
                
                # Get candidate neighbors
                neighbors = self.graph.get_neighbors(
                    current_entity, query_time, stable_threshold
                )
                
                # Filter by intent compatibility
                valid_neighbors = [
                    (rel, target, conf, edge) for rel, target, conf, edge in neighbors
                    if IntentCompatibility.is_compatible(rel, current_intent)
                ]
                
                if not valid_neighbors:
                    # Try counterfactual inference
                    if relevance_threshold == 0 and coherence_threshold == 0:
                        inferred_paths = self.counterfactual.infer_alternative_paths(
                            path, query, current_intent
                        )
                        candidate_paths.extend(inferred_paths)
                    else:
                        final_paths.append(path)
                    continue
                
                # Score candidates
                for rel, target, conf, edge in valid_neighbors[:5]:  # Top-5 candidates
                    new_path = path.copy()
                    new_path.append(target, current_intent, rel)
                    
                    # Score path
                    self.semantic_evaluator.score_path(new_path, query, root_entity)
                    
                    candidate_paths.append(new_path)

                # Decision: stop or expand
                if valid_neighbors:
                    best_expanded = max(
                        [p for p in candidate_paths if p.entities[-1] != current_entity],
                        key=lambda p: p.scores.get("S_AS", 0),
                        default=None
                    )
                    
                    path_score = path.scores.get("S_AS", 0)
                    if not best_expanded or best_expanded.scores.get("S_AS", 0) <= path_score:
                        final_paths.append(path)
                    elif best_expanded.scores.get("S_QR", 0) >= relevance_threshold:
                        candidate_paths.append(best_expanded)
            
            # Global beam pruning
            candidate_paths.sort(
                key=lambda p: p.scores.get("S_AS", 0),
                reverse=True
            )
            current_beam = candidate_paths[:beam_width]
        
        # Add remaining beams to final
        final_paths.extend(current_beam)
        
        return final_paths
    
    def _aggregate_evidence(self, paths: List[TraversalPath], query: str) -> Dict:
        """
        Aggregate evidence from all final paths.
        Constructs the retrieved memory subset.
        """
        edges = []
        entities = set()
        
        for path in paths:
            # Add entities
            for entity in path.entities:
                entities.add(entity)
            
            # Add edges along path
            for i in range(len(path.entities) - 1):
                source = path.entities[i]
                target = path.entities[i + 1]
                relation = path.relations[i] if i < len(path.relations) else "related"
                
                edge_key = (source, relation, target)
                if edge_key in self.graph.edges:
                    edge = self.graph.edges[edge_key]
                    edges.append({
                        "source": source,
                        "relation": relation,
                        "target": target,
                        "confidence": edge.confidence_scores[-1] if edge.confidence_scores else 0.5,
                        "intents": [i.value for i in edge.intents]
                    })
        
        return {
            "query": query,
            "paths": [p.to_dict() for p in paths],
            "edges": edges,
            "entities": list(entities),
            "num_paths": len(paths),
            "num_edges": len(edges)
        }

    def _aggregate_subgraph(self, paths: List[TraversalPath], query: str) -> str:
        global_subgraph_str = ''
        for idx, path in enumerate(paths):
            cur_subgraph_str = ''

            # Add edges along path
            for i in range(len(path.entities) - 1):
                source = path.entities[i]
                target = path.entities[i + 1]
                relation = path.relations[i] if i < len(path.relations) else "related"
                
                triple = (source, relation, target)
                triple_str = ' -> '.join(triple)

                cur_subgraph_str += triple_str + ", " if (i < len(path.entities) - 2) else triple_str

            global_subgraph_str += cur_subgraph_str + "\n" if (idx < len(paths) -1) else cur_subgraph_str
        
        return global_subgraph_str


def demo_memory_retrieval():
    """Demonstration of memory retrieval"""
    
    from memory_construction import MemoryConstructor, MemoryGraph
    
    # Create sample graph
    graph = MemoryGraph()
    
    # Create retriever
    retriever = MemoryRetriever(graph)
    
    # Sample queries
    queries = [
        "What does Alice like?",
        "Why did Bob change jobs?",
        "When did Alice move?",
    ]
    
    for query in queries:
        print(f"\nQuery: {query}")
        result_str = retriever.retrieve(query, beam_width=2, max_depth=3)
        print(result_str)
        # Example: compute embedding similarity between query and candidate path texts
        try:
            model = BGEM3FlagModel('BAAI/bge-m3', use_fp16=True)
            sentences_1 = [query]
            # build a few example path texts from retrieved result (simple join of entities)
            path_texts = []
            for p in result_str.split('\n')[:5]:
                if p.strip():
                    path_texts.append(p.strip())
            if path_texts:
                sim = compute_similarity_bge_m3(model, sentences_1, path_texts)
                print('\nSimilarity between query and top path texts:')
                print(sim)
        except Exception as e:
            # If FlagEmbedding not available or other error, skip example
            print('BGEM3 similarity example skipped:', str(e))
        # print(f"Retrieved {result['num_paths']} paths and {result['num_edges']} edges")


if __name__ == "__main__":
    demo_memory_retrieval()
