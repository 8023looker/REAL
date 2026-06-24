from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set

try:
    from .memory_construction import ExplorationIntent, MemoryEdge, MemoryGraph
except ImportError:
    from memory_construction import ExplorationIntent, MemoryEdge, MemoryGraph


AS_SCORER_PROMPT = """
You are an entity-specific answer sufficiency evaluator for memory graph retrieval.

Given a user query, a root entity, and a traversal path from the memory graph,
evaluate whether the path contains enough information to answer the sub-question
about the root entity.

Do not judge whether the path answers the entire query if the query involves
multiple entities or multiple hops. Only judge whether the path sufficiently
resolves the part of the query that directly concerns the given root entity.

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


LC_SCORER_PROMPT = """
You are a logical coherence evaluator for memory graph traversal paths.

Given a user query and a traversal path, evaluate only the logical coherence of
the path as a reasoning chain for the query.

Do not evaluate whether the path fully answers the query.
Do not evaluate factual correctness unless it affects logical consistency.
Only judge whether the entities and relations in the path are connected in a
plausible and consistent reasoning order.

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
    entities: List[str] = field(default_factory=list)
    intents: List[ExplorationIntent] = field(default_factory=list)
    relations: List[str] = field(default_factory=list)
    edge_trace: List[MemoryEdge] = field(default_factory=list)
    scores: Dict[str, float] = field(default_factory=dict)

    def append(self, entity: str, intent: ExplorationIntent, relation: Optional[str] = None, edge: Optional[MemoryEdge] = None) -> None:
        self.entities.append(entity)
        self.intents.append(intent if isinstance(intent, ExplorationIntent) else ExplorationIntent.FACT)
        if relation:
            self.relations.append(relation)
        if edge:
            self.edge_trace.append(edge)

    def copy(self) -> "TraversalPath":
        return TraversalPath(
            entities=list(self.entities),
            intents=list(self.intents),
            relations=list(self.relations),
            edge_trace=list(self.edge_trace),
            scores=dict(self.scores),
        )

    @property
    def terminal(self) -> str:
        return self.entities[-1] if self.entities else ""

    def extend(self, edge: MemoryEdge, intent: ExplorationIntent) -> "TraversalPath":
        new_path = self.copy()
        new_path.append(edge.target, intent, edge.relation, edge=edge)
        return new_path

    def to_text(self) -> str:
        if not self.entities:
            return ""
        parts = [self.entities[0]]
        for idx, relation in enumerate(self.relations):
            target = self.entities[idx + 1] if idx + 1 < len(self.entities) else ""
            inferred = " inferred" if idx < len(self.edge_trace) and self.edge_trace[idx].inferred else ""
            parts.append(f"{relation}{inferred} -> {target}")
        return " | ".join(parts)

    def to_dict(self) -> Dict:
        return {
            "entities": self.entities,
            "intents": [intent.value for intent in self.intents],
            "relations": self.relations,
            "scores": self.scores,
            "text": self.to_text(),
        }


class BgeM3Similarity:
    """BGE-M3 dense similarity using local FlagEmbedding model files."""

    def __init__(
        self,
        model_path: str = "REAL/model/bge_m3",
        use_fp16: bool = True,
        batch_size: int = 12,
        max_length: int = 8192,
    ) -> None:
        self.model_path = model_path
        self.batch_size = batch_size
        self.max_length = max_length
        from FlagEmbedding import BGEM3FlagModel

        self.model = BGEM3FlagModel(model_path, use_fp16=use_fp16)

    def score(self, query: str, text: str) -> float:
        if not text:
            return 0.0
        return self.score_many(query, [text])[0]

    def score_many(self, query: str, texts: List[str]) -> List[float]:
        if not texts:
            return []
        query_vec = self._encode([query])[0]
        text_vecs = self._encode(texts)
        return [normalize_similarity(dot(query_vec, text_vec)) for text_vec in text_vecs]

    def _encode(self, texts: List[str]) -> List[List[float]]:
        output = self.model.encode(texts, batch_size=self.batch_size, max_length=self.max_length)
        dense_vecs = output.get("dense_vecs") if isinstance(output, dict) else output
        return dense_vecs.tolist() if hasattr(dense_vecs, "tolist") else dense_vecs


class SemanticEvaluator:
    """Computes S_QR, S_LC, and S_AS for beam search."""

    def __init__(
        self,
        memory_graph: MemoryGraph,
        embedding_fn=None,
        bge_model_path: str = "REAL/model/bge_m3",
        strict_bge: bool = False,
        use_llm_scoring: bool = True,
        strict_llm_scoring: bool = False,
    ) -> None:
        self.graph = memory_graph
        self.embedding_fn = embedding_fn
        self.strict_bge = strict_bge
        self.use_llm_scoring = use_llm_scoring
        self.strict_llm_scoring = strict_llm_scoring
        self.similarity = None
        if embedding_fn is None:
            try:
                self.similarity = BgeM3Similarity(model_path=bge_model_path)
            except Exception as exc:
                if strict_bge:
                    raise RuntimeError(f"Failed to load BGE-M3 from {bge_model_path}: {exc}") from exc

    def score_path(self, path: TraversalPath, query: str, root_entity: str) -> Dict[str, float]:
        qr = self.query_relevance(query, path.to_text())
        lc = self.logical_coherence(path, query)
        ans = self.answer_sufficiency(path, query, root_entity)
        path.scores = {"S_QR": qr, "S_LC": lc, "S_AS": ans, "S": 0.45 * qr + 0.2 * lc + 0.35 * ans}
        return path.scores

    def query_relevance(self, query: str, text: str) -> float:
        if self.embedding_fn is not None:
            return clamp(float(self.embedding_fn(query, text)))
        if self.similarity is not None:
            return self.similarity.score(query, text)
        return lexical_overlap(query, text)

    def query_relevance_many(self, query: str, texts: List[str]) -> List[float]:
        if self.similarity is not None:
            return self.similarity.score_many(query, texts)
        return [self.query_relevance(query, text) for text in texts]

    def logical_coherence(self, path: TraversalPath, query: str) -> float:
        if not self.use_llm_scoring:
            return heuristic_logical_coherence(path)
        prompt = LC_SCORER_PROMPT.format(query=query, path_text=path.to_text())
        return self._score_with_llm(prompt, fallback=lambda: heuristic_logical_coherence(path), score_name="logical coherence")

    def answer_sufficiency(self, path: TraversalPath, query: str, root_entity: str) -> float:
        if not self.use_llm_scoring:
            return heuristic_answer_sufficiency(path, query, root_entity)
        prompt = AS_SCORER_PROMPT.format(query=query, root_entity=root_entity, path_text=path.to_text())
        return self._score_with_llm(
            prompt,
            fallback=lambda: heuristic_answer_sufficiency(path, query, root_entity),
            score_name="answer sufficiency",
        )

    def _score_with_llm(self, prompt: str, fallback, score_name: str) -> float:
        try:
            response = call_deepseek(prompt)
            raw = response.get("resp_str", response)
            return parse_score(raw)
        except Exception as exc:
            if self.strict_llm_scoring:
                raise RuntimeError(f"DeepSeek {score_name} scoring failed: {exc}") from exc
            return fallback()


def heuristic_logical_coherence(path: TraversalPath) -> float:
    if len(path.entities) <= 2:
        return 1.0
    score = 1.0
    if len(set(path.relations)) == 1:
        score -= 0.05
    for previous, current in zip(path.edge_trace, path.edge_trace[1:]):
        if previous.target != current.source:
            score -= 0.25
    return clamp(score)


def heuristic_answer_sufficiency(path: TraversalPath, query: str, root_entity: str) -> float:
    if not path.relations:
        return 0.05
    query_lower = query.lower()
    relations = " ".join(path.relations)
    text = path.to_text().lower()
    if any(word in query_lower for word in ("why", "reason", "because")) and any(word in relations for word in ("cause", "reason", "caused_by")):
        return 0.95
    if any(word in query_lower for word in ("live", "living", "where")) and "living_city" in relations:
        return 0.95
    if any(word in query_lower for word in ("when", "before", "after")):
        return min(0.9, 0.45 + 0.15 * len(path.relations))
    if any(word in query_lower for word in ("changed", "switch", "move")) and any(word in relations for word in ("changed", "current_living_city")):
        return 0.9
    if meaningful_tokens(query) & meaningful_tokens(text):
        return min(0.85, 0.35 + 0.2 * len(path.relations))
    return 0.25


def parse_score(raw: object) -> float:
    if isinstance(raw, (int, float)):
        return clamp(float(raw))
    if isinstance(raw, dict):
        for key in ("score", "s_lc", "s_as", "S_LC", "S_AS", "value"):
            if key in raw:
                return parse_score(raw[key])
        raw = json_like_first_value(raw)
    text = str(raw).strip()
    match = re.search(r"(?<!\d)(?:0(?:\.\d+)?|1(?:\.0+)?)(?!\d)", text)
    if not match:
        raise ValueError(f"Could not parse score from LLM output: {text[:200]}")
    return clamp(float(match.group(0)))


def json_like_first_value(data: Dict) -> object:
    for value in data.values():
        return value
    raise ValueError("Empty LLM score payload")


def call_deepseek(prompt: str) -> Dict:
    try:
        from .api_tools import chat_completions_with_backoff
    except ImportError:
        from api_tools import chat_completions_with_backoff
    return chat_completions_with_backoff(prompt)


def lexical_overlap(left: str, right: str) -> float:
    left_tokens = meaningful_tokens(left)
    right_tokens = meaningful_tokens(right)
    if not left_tokens or not right_tokens:
        return 0.0
    return len(left_tokens & right_tokens) / len(left_tokens | right_tokens)


def meaningful_tokens(text: str) -> Set[str]:
    stop = {"the", "a", "an", "is", "was", "to", "from", "of", "in", "at", "and", "or", "did", "does", "what", "why", "when", "where", "how"}
    tokens = set()
    for token in re.findall(r"[a-z0-9]+", text.lower().replace("_", " ")):
        if token in stop or len(token) <= 1:
            continue
        if token in {"lives", "living"}:
            token = "live"
        if token in {"shoes"}:
            token = "shoe"
        tokens.add(token)
    return tokens


def dot(left: List[float], right: List[float]) -> float:
    return float(sum(a * b for a, b in zip(left, right)))


def normalize_similarity(score: float) -> float:
    if math.isnan(score):
        return 0.0
    if score < 0.0:
        return clamp((score + 1.0) / 2.0)
    return clamp(score)


def clamp(score: float) -> float:
    return max(0.0, min(1.0, score))
