"""
Semantic Evaluator Module
Provides scoring functions for evaluating traversal paths in memory retrieval.
"""

from typing import Dict, Tuple, Optional, List
from dataclasses import dataclass, field
import os
import re
import importlib
import numpy as np
from memory_construction import MemoryGraph, ExplorationIntent
from FlagEmbedding import BGEM3FlagModel
from api_tools import *


_AS_SCORER="""
You are an entity-specific answer sufficiency evaluator for memory graph retrieval.

Given a user query, a root entity, and a traversal path from the memory graph, evaluate whether the path contains enough information to answer the sub-question about the root entity.

Do not judge whether the path answers the entire query if the query involves multiple entities or multiple hops.
Only judge whether the path sufficiently resolves the part of the query that directly concerns the given root entity.

Input:
Query: {query}
Root Entity: {root_entity}
Traversal Path: {path_text}

Return a sufficiency score in [0, 1]:

1.0 = fully sufficient evidence for the root entity.
0.8 = mostly sufficient, with only minor missing details.
0.5 = partially sufficient but not enough for a reliable answer.
0.2 = weak or indirect evidence.
0.0 = irrelevant or no useful evidence.

Output format:
A single decimal number only.

Do not output any explanation.
Do not output JSON.
Do not output text before or after the number.
"""

_LC_SCORER="""
You are a logical coherence evaluator for memory graph traversal paths.

Given a user query and a traversal path, evaluate only the logical coherence of the path as a reasoning chain for the query.

Do not evaluate whether the path fully answers the query.
Do not evaluate factual correctness unless it affects logical consistency.
Only judge whether the entities and relations in the path are connected in a plausible and consistent reasoning order.

Input:
Query: {query}
Traversal Path: {path_text}

Return a logical coherence score in [0, 1]:

1.0 = fully coherent reasoning chain.
0.8 = mostly coherent with minor gaps.
0.5 = partially coherent but loosely connected.
0.2 = weakly coherent with major jumps.
0.0 = incoherent, contradictory, or irrelevant.

Output format:
A single decimal number only.

Do not output any explanation.
Do not output JSON.
Do not output text before or after the number.
"""


@dataclass
class TraversalPath:
    """Represents a traversal path in the beam search"""
    entities: List[str] = field(default_factory=list)  # Sequence of entities visited
    intents: List[ExplorationIntent] = field(default_factory=list)  # Intent at each entity
    relations: List[str] = field(default_factory=list)  # Relations traversed
    scores: Dict[str, float] = field(default_factory=dict)  # S_QR, S_LC, S_AS scores
    
    def append(self, entity: str, intent: ExplorationIntent, relation: str = None):
        """Append entity to path"""
        self.entities.append(entity)
        self.intents.append(intent)
        if relation:
            self.relations.append(relation)
    
    def copy(self):
        """Create a deep copy of the path"""
        new_path = TraversalPath()
        new_path.entities = self.entities.copy()
        new_path.intents = self.intents.copy()
        new_path.relations = self.relations.copy()
        new_path.scores = self.scores.copy()
        return new_path
    
    def to_dict(self):
        return {
            "entities": self.entities,
            "intents": [i.value for i in self.intents],
            "relations": self.relations,
            "scores": self.scores
        }


class QueryRelevanceScorer:
    """Scores semantic correlation between paths and queries using bge-m3."""
    
    def __init__(self, embedding_fn=None, embedding_model_path: str = "bge-m3"):
        self.embedding_fn = embedding_fn
        if self.embedding_fn is not None:
            self.embedding_model = BGEM3FlagModel(embedding_model_path, use_fp16=True)
        else:
            self.embedding_model = None
    
    # def score(self, path_entities: List[str], path_relations: List[str], 
    #         query: str) -> float:
    def score(self, path: TraversalPath, query: str) -> float:
        """
        Compute query relevance score using cosine similarity in embedding space.
        """
        path_text = self._construct_path_text(path.entities, path.relations)
        if self.embedding_fn is not None:
            try:
                score = self.embedding_fn(query, path_text)
                return min(max(float(score), 0.0), 1.0)
            except Exception:
                pass

        try:
            return self._score_with_bge_m3(query, path_text)
        except Exception:
            return self._score_with_keywords(path.entities, path.relations, query)
    
    def _construct_path_text(self, entities: List[str], relations: List[str]) -> str:
        """Construct readable text from path"""
        if not entities:
            return ""
        result = []
        for i, entity in enumerate(entities):
            result.append(entity)
            if i < len(relations):
                result.append(relations[i])
        return " ".join(result)
    
    def _score_with_bge_m3(self, query: str, path_text: str) -> float:
        """Compute cosine similarity using bge-m3 embeddings."""
        if not self.embedding_fn:
            raise RuntimeError("Embedding_fn is required for bge-m3 embeddings.")

        query_embedding = self._embed_text(query)
        path_embedding = self._embed_text(path_text)
        score = self._cosine_similarity(query_embedding, path_embedding)
        return min(max(float(score), 0.0), 1.0)
    
    def _embed_text(self, text: str) -> List[float]:
        response = self.embedding_model.encode([text], 
                            batch_size=12, 
                            max_length=8192,
                            )['dense_vecs']
        return response
    
    def _cosine_similarity(self, vec1: List[float], vec2: List[float]) -> float:
        vec1 = np.array(vec1, dtype=np.float64)
        vec2 = np.array(vec2, dtype=np.float64)
        if np.linalg.norm(vec1) == 0 or np.linalg.norm(vec2) == 0:
            return 0.0
        return float(np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2)))
    
    def _score_with_keywords(self, path_entities: List[str], 
                            path_relations: List[str], query: str) -> float:
        """Simple keyword-based fallback scoring"""
        query_words = set(query.lower().split())
        path_words = set()
        for entity in path_entities:
            path_words.update(entity.lower().split())
        for relation in path_relations:
            path_words.update(relation.lower().split())
        intersection = len(query_words & path_words)
        union = len(query_words | path_words)
        return intersection / union if union > 0 else 0.0


class LogicalCoherenceScorer:
    """Scores logical consistency of reasoning chains using prompt LLM scoring."""
    
    def __init__(self, memory_graph: MemoryGraph, llm_model: str = "deepseek-v3"):
        self.graph = memory_graph
        self.llm_model = llm_model
    
    # def score(self, path_entities: List[str], path_relations: List[str], query: str) -> float:
    def score(self, path: TraversalPath, query: str) -> float:
        """
        Compute logical coherence score using a prompt-based LLM scorer.
        """
        if len(path.entities) <= 1:
            return 1.0
        prompt = self._build_prompt(path.entities, path.relations, query)
        return self._score_with_llm(prompt)
    
    def _build_prompt(self, entities: List[str], relations: List[str], query: str) -> str:
        path_text = self._construct_path_text(entities, relations)
        prompt = _LC_SCORER.format(
            query=query,
            path_text=path_text
        )
        return prompt
    
    def _construct_path_text(self, entities: List[str], relations: List[str]) -> str:
        result = []
        for i, entity in enumerate(entities):
            result.append(entity)
            if i < len(relations):
                result.append(relations[i])
        return " -> ".join(result)
    
    def _score_with_llm(self, prompt: str) -> float:
        try:
            response = chat_completions_with_backoff(prompt)
            text = response['resp_str']
            # match = re.search(r"0(?:\.\d+)?|1(?:\.0+)?", text)
            # if match:
            #     return float(match.group(0))
            score = float(text)
            return score
        except Exception:
            pass
        return 0.5
    
    def _score_edge_coherence(self, source: str, target: str, 
                            relation: Optional[str]) -> float:
        found_edges = [
            e for key, e in self.graph.edges.items()
            if key[0] == source and key[2] == target
        ]
        if found_edges:
            edge = found_edges[0]
            return edge.confidence_scores[-1] if edge.confidence_scores else 0.5
        return 0.3
    
    def _is_semantically_related(self, source: str, target: str) -> bool:
        source_words = set(source.lower().split())
        target_words = set(target.lower().split())
        return bool(source_words & target_words)


class AnswerSufficiencyScorer:
    """Scores whether path contains enough information to answer query using prompt LLM."""
    
    def __init__(self, embedding_fn=None, llm_model: str = "deepseek-v3"):
        self.embedding_fn = embedding_fn
        self.llm_model = llm_model
    
    # def score(self, path_entities: List[str], path_relations: List[str],
    #         query: str, root_entity: str) -> float:
    def score(self, path: TraversalPath,
            query: str, root_entity: str) -> float:
        prompt = self._build_prompt(path.entities, path.relations, query, root_entity)
        return self._score_with_llm(prompt)
    
    def _build_prompt(self, entities: List[str], relations: List[str], query: str, root_entity: str) -> str:
        path_text = self._construct_path_text(entities, relations)
        prompt = _AS_SCORER.format(
            root_entity=root_entity,
            query=query,
            path_text=path_text
        )
        return prompt
    
    def _construct_path_text(self, entities: List[str], relations: List[str]) -> str:
        result = []
        for i, entity in enumerate(entities):
            result.append(entity)
            if i < len(relations):
                result.append(relations[i])
        return " -> ".join(result)
    
    def _score_with_llm(self, prompt: str) -> float:
        try:
            response = chat_completions_with_backoff(prompt)
            text = response['resp_str']
            # match = re.search(r"0(?:\.\d+)?|1(?:\.0+)?", text)
            # if match:
            #     return float(match.group(0))
            score = float(text)
            return score
        except Exception:
            pass
        return 0.5
    
    def _compute_query_match(self, entities: List[str], relations: List[str],
                            query: str) -> float:
        query_words = set(query.lower().split())
        all_words = set()
        for entity in entities:
            all_words.update(entity.lower().split())
        for relation in relations:
            all_words.update(relation.lower().split())
        intersection = len(query_words & all_words)
        total_query_words = len(query_words)
        return intersection / total_query_words if total_query_words > 0 else 0.0


class SemanticEvaluator:
    """
    Complete semantic evaluator combining all scoring metrics.
    """
    
    def __init__(self, memory_graph: MemoryGraph, embedding_fn=None):
        """
        Initialize semantic evaluator
        
        Args:
            memory_graph: The memory graph for coherence checking
            embedding_fn: Optional embedding function for similarity
        """
        self.graph = memory_graph
        self.relevance_scorer = QueryRelevanceScorer(embedding_fn)
        self.coherence_scorer = LogicalCoherenceScorer(memory_graph)
        self.sufficiency_scorer = AnswerSufficiencyScorer(embedding_fn)
    
    # def score_path(self, path_entities: List[str], path_relations: List[str], query: str, root_entity: str):
    def score_path(self, path: TraversalPath, query: str, root_entity: str) -> Dict[str, float]:
        """
        Compute comprehensive scoring for a path.
        
        Returns:
            Dictionary with S_QR, S_LC, S_AS scores
        """
        # return ScoringMetrics(
        #     query_relevance=self.relevance_scorer.score(path_entities, path_relations, query),
        #     logical_coherence=self.coherence_scorer.score(path_entities, path_relations, query),
        #     answer_sufficiency=self.sufficiency_scorer.score(
        #         path_entities, path_relations, query, root_entity
        #     )
        # )
        scores = {
            "S_QR": self.relevance_scorer.score(path, query),
            "S_LC": self.coherence_scorer.score(path, query),
            "S_AS": self.sufficiency_scorer.score(
                path, query, root_entity
            )
        }
        path.scores = scores
        return scores
    
    def compare_paths(self, paths: List[Tuple[List[str], List[str]]],
                    query: str, root_entity: str) -> List:
        """
        Score multiple paths and return scores.
        
        Args:
            paths: List of (entities, relations) tuples
            query: User query
            root_entity: Original root entity
            
        Returns:
            List of ScoringMetrics for each path
        """
        return [
            self.score_path(path, query, root_entity)
            for path in paths
        ]
    
    def select_best_paths(self, paths: List[TraversalPath],
                        query: str, root_entity: str,
                        top_k: int = 3,
                        relevance_weight: float = 0.4,
                        coherence_weight: float = 0.3,
                        sufficiency_weight: float = 0.3) -> List[Tuple[List[str], List[str], float]]:
        """
        Select top-k best paths based on weighted scoring.
        
        Args:
            paths: List of candidate paths
            query: User query
            root_entity: Original root entity
            top_k: Number of paths to return
            relevance_weight: Weight for query relevance
            coherence_weight: Weight for logical coherence
            sufficiency_weight: Weight for answer sufficiency
            
        Returns:
            List of (entities, relations, combined_score) tuples
        """
        scored_paths = []
        
        for path in paths:
            metrics = self.score_path(path, query, root_entity)
            
            combined_score = (
                metrics["S_QR"] * relevance_weight +
                metrics["S_LC"] * coherence_weight +
                metrics["S_AS"] * sufficiency_weight
            )
            
            scored_paths.append((entities, relations, combined_score))
        
        # Sort by score and return top-k
        scored_paths.sort(key=lambda x: x[2], reverse=True)
        return scored_paths[:top_k]


# Example usage
def demo_semantic_evaluation():
    """Demonstration of semantic evaluation"""
    from memory_construction import MemoryGraph, MemoryEdge, TemporalInterval, ExplorationIntent
    
    # Create sample graph
    graph = MemoryGraph()
    
    # Create evaluator
    evaluator = SemanticEvaluator(graph)
    
    # Sample paths
    sample_paths_old = [
        (["Alice", "Google", "Engineer"], ["works_at", "job_title"]),
        (["Alice", "Python", "Likes"], ["knows", "likes"]),
        (["Alice", "USA", "Lives"], ["lives_in", "country"]),
    ]
    sample_paths = [
        ("works_at", "Google"), 
        ("job_title", "Engineer"),
        ("knows", "Python"),
        ("lives_in", "USA"),
    ]
    sample_paths_obj = TraversalPath()
    for sample_path in sample_paths:
        sample_paths_obj.append(entity=sample_path[-1], intent="FACT", relation=sample_path[0])
    
    # Query
    query = "What does Alice do for work?"
    # Score paths
    # best_paths = evaluator.select_best_paths(sample_paths, query, "Alice", top_k=2)
    
    print(f"Query: {query}")
    for i, path in enumerate(sample_paths):
        print(f"\nPath {i+1}: {' -> '.join(path[-1])}")
        
        # Get detailed metrics
        # path = TraversalPath()
        # for idx, entity in enumerate(entities):
        #     path.append(entity=entity, relation=relations[idx])
        path_obj = TraversalPath()
        path_obj.append(entity=path[-1], intent="FACT", relation=path[0])
        metrics = evaluator.score_path(path_obj, query, "Alice")
        print(f"  Query Relevance: {metrics['S_QR']:.3f}")
        print(f"  Logical Coherence: {metrics['S_LC']:.3f}")
        print(f"  Answer Sufficiency: {metrics['S_AS']:.3f}")


# if __name__ == "__main__":
#     demo_semantic_evaluation()
