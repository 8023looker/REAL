from __future__ import annotations

import json
import math
import re
import time
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Dict, Iterable, List, Optional, Tuple

class RelationCardinality(str, Enum):
    SINGLE_VALUED = "single_valued"
    MULTI_VALUED = "multi_valued"
    UNKNOWN = "unknown"


class ExplorationIntent(str, Enum):
    FACT = "FACT"
    CAUSAL = "CAUSAL"
    TEMPORAL = "TEMPORAL"
    CONTRAST = "CONTRAST"
    EVOLUTION = "EVOLUTION"


@dataclass
class TemporalInterval:
    start: float
    end: float = math.inf

    def contains(self, timestamp: float) -> bool:
        return self.start <= timestamp <= self.end

    def overlaps(self, other: "TemporalInterval") -> bool:
        return not (self.end < other.start or other.end < self.start)

    def merge_open(self, other: "TemporalInterval") -> "TemporalInterval":
        end = math.inf if math.isinf(self.end) or math.isinf(other.end) else max(self.end, other.end)
        return TemporalInterval(min(self.start, other.start), end)

    def to_dict(self) -> Dict[str, Optional[float]]:
        return {"tau_s": self.start, "tau_e": None if math.isinf(self.end) else self.end}

    @staticmethod
    def from_dict(data: Dict) -> "TemporalInterval":
        start = data.get("tau_s", data.get("start"))
        end = data.get("tau_e", data.get("end"))
        return TemporalInterval(float(start), math.inf if end is None else float(end))


@dataclass
class AtomicFact:
    head: str
    relation: str
    tail: str
    temporal_interval: TemporalInterval
    confidence: float
    intent: ExplorationIntent
    cardinality: RelationCardinality = RelationCardinality.UNKNOWN
    evidence: str = ""
    inferred: bool = False

    def key(self) -> Tuple[str, str, str]:
        return (self.head, self.relation, self.tail)

    def to_dict(self) -> Dict:
        return {
            "head": self.head,
            "relation": self.relation,
            "tail": self.tail,
            "temporal_interval": self.temporal_interval.to_dict(),
            "confidence": self.confidence,
            "intent": self.intent.value,
            "cardinality_type": self.cardinality.value,
            "evidence": self.evidence,
            "inferred": self.inferred,
        }

    @staticmethod
    def from_dict(data: Dict) -> "AtomicFact":
        relation = normalize_relation(data["relation"])
        return AtomicFact(
            head=canonical_entity(data["head"]),
            relation=relation,
            tail=canonical_entity(data["tail"]),
            temporal_interval=TemporalInterval.from_dict(data["temporal_interval"]),
            confidence=float(data.get("confidence", 0.8)),
            intent=coerce_intent(data.get("intent", "FACT")),
            cardinality=RelationCardinality(data.get("cardinality_type", infer_cardinality(relation).value)),
            evidence=data.get("evidence", data.get("evidence_span", "")),
            inferred=bool(data.get("inferred", False)),
        )


@dataclass
class MemoryEdge:
    source: str
    relation: str
    target: str
    temporal_intervals: List[TemporalInterval] = field(default_factory=list)
    confidence_scores: List[float] = field(default_factory=list)
    intents: List[ExplorationIntent] = field(default_factory=list)
    evidences: List[str] = field(default_factory=list)
    inferred: bool = False

    def get_confidence_at_time(self, timestamp: float) -> float:
        valid = [score for interval, score in zip(self.temporal_intervals, self.confidence_scores) if interval.contains(timestamp)]
        return max(valid) if valid else 0.0

    def is_valid_at_time(self, timestamp: float, stable_threshold: float = 0.8) -> bool:
        return self.get_confidence_at_time(timestamp) >= stable_threshold

    def current_intent(self) -> ExplorationIntent:
        return self.intents[-1] if self.intents else ExplorationIntent.FACT

    def to_dict(self) -> Dict:
        return {
            "source": self.source,
            "relation": self.relation,
            "target": self.target,
            "temporal_intervals": [interval.to_dict() for interval in self.temporal_intervals],
            "confidence_scores": self.confidence_scores,
            "intents": [intent.value for intent in self.intents],
            "evidences": self.evidences,
            "inferred": self.inferred,
        }

    @staticmethod
    def from_dict(data: Dict) -> "MemoryEdge":
        return MemoryEdge(
            source=canonical_entity(data["source"]),
            relation=normalize_relation(data["relation"]),
            target=canonical_entity(data["target"]),
            temporal_intervals=[TemporalInterval.from_dict(item) for item in data.get("temporal_intervals", [])],
            confidence_scores=[float(item) for item in data.get("confidence_scores", [])],
            intents=[coerce_intent(item) for item in data.get("intents", [])],
            evidences=data.get("evidences", []),
            inferred=bool(data.get("inferred", False)),
        )


class MemoryGraph:
    """Temporal, confidence-aware directed property graph."""

    def __init__(self) -> None:
        self.edges: Dict[Tuple[str, str, str], MemoryEdge] = {}
        self.entities: set[str] = set()
        self.relation_cardinality: Dict[str, RelationCardinality] = {}

    def set_relation_cardinality(self, relation: str, cardinality: RelationCardinality | str) -> None:
        self.relation_cardinality[normalize_relation(relation)] = RelationCardinality(cardinality)

    def add_atomic_fact(self, fact: AtomicFact) -> None:
        fact.head = canonical_entity(fact.head)
        fact.tail = canonical_entity(fact.tail)
        fact.relation = normalize_relation(fact.relation)
        fact.confidence = min(max(float(fact.confidence), 0.01), 1.0)
        self.entities.update([fact.head, fact.tail])

        if fact.cardinality == RelationCardinality.UNKNOWN:
            fact.cardinality = self.relation_cardinality.get(fact.relation, infer_cardinality(fact.relation))
        self.relation_cardinality.setdefault(fact.relation, fact.cardinality)

        same_head_relation = [edge for key, edge in self.edges.items() if key[0] == fact.head and key[1] == fact.relation]
        if fact.cardinality == RelationCardinality.SINGLE_VALUED:
            self._add_single_valued(fact, same_head_relation)
        else:
            self._add_multi_valued(fact)

    def add_fact(self, fact: AtomicFact) -> None:
        self.add_atomic_fact(fact)

    def _add_single_valued(self, fact: AtomicFact, old_edges: Iterable[MemoryEdge]) -> None:
        for edge in old_edges:
            if edge.target == fact.tail:
                self._merge_or_append(edge, fact)
                return
            for interval in edge.temporal_intervals:
                if interval.overlaps(fact.temporal_interval) and interval.end > fact.temporal_interval.start:
                    interval.end = fact.temporal_interval.start
        self._insert_new_edge(fact)

    def _add_multi_valued(self, fact: AtomicFact) -> None:
        edge = self.edges.get(fact.key())
        if edge is None:
            self._insert_new_edge(fact)
            return
        self._merge_or_append(edge, fact)

    def _merge_or_append(self, edge: MemoryEdge, fact: AtomicFact) -> None:
        for idx, interval in enumerate(edge.temporal_intervals):
            if interval.overlaps(fact.temporal_interval):
                edge.temporal_intervals[idx] = interval.merge_open(fact.temporal_interval)
                edge.confidence_scores[idx] = max(edge.confidence_scores[idx], fact.confidence)
                edge.intents[idx] = fact.intent
                if fact.evidence:
                    edge.evidences[idx] = fact.evidence
                return
        edge.temporal_intervals.append(fact.temporal_interval)
        edge.confidence_scores.append(fact.confidence)
        edge.intents.append(fact.intent)
        edge.evidences.append(fact.evidence)

    def _insert_new_edge(self, fact: AtomicFact) -> None:
        self.edges[fact.key()] = MemoryEdge(
            source=fact.head,
            relation=fact.relation,
            target=fact.tail,
            temporal_intervals=[fact.temporal_interval],
            confidence_scores=[fact.confidence],
            intents=[fact.intent],
            evidences=[fact.evidence],
            inferred=fact.inferred,
        )

    def get_neighbors(
        self,
        entity: str,
        timestamp: Optional[float] = None,
        stable_threshold: float = 0.8,
        intent_filter: Optional[ExplorationIntent] = None,
        include_uncertain: bool = False,
    ) -> List[Tuple[str, str, float, MemoryEdge]]:
        timestamp = time.time() if timestamp is None else timestamp
        threshold = 0.0 if include_uncertain else stable_threshold
        neighbors = []
        for edge in self.edges.values():
            if edge.source != canonical_entity(entity):
                continue
            if edge.get_confidence_at_time(timestamp) < threshold:
                continue
            if intent_filter and intent_filter not in edge.intents:
                continue
            neighbors.append((edge.relation, edge.target, edge.get_confidence_at_time(timestamp), edge))
        return neighbors

    def to_dict(self) -> Dict:
        return {
            "entities": sorted(self.entities),
            "relation_cardinality": {key: value.value for key, value in self.relation_cardinality.items()},
            "edges": [edge.to_dict() for edge in self.edges.values()],
        }

    @staticmethod
    def from_dict(data: Dict) -> "MemoryGraph":
        graph = MemoryGraph()
        graph.entities = set(data.get("entities", []))
        graph.relation_cardinality = {
            normalize_relation(key): RelationCardinality(value) for key, value in data.get("relation_cardinality", {}).items()
        }
        for item in data.get("edges", []):
            edge = MemoryEdge.from_dict(item)
            graph.edges[(edge.source, edge.relation, edge.target)] = edge
            graph.entities.update([edge.source, edge.target])
        return graph

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(self.to_dict(), handle, ensure_ascii=False, indent=2)

    @staticmethod
    def load(path: str) -> "MemoryGraph":
        with open(path, "r", encoding="utf-8") as handle:
            return MemoryGraph.from_dict(json.load(handle))


KG_CONSTRUCTION_PROMPT = """
You are a memory construction module for a long-term dialogue memory system.

Extract atomic memory facts from one conversation turn. Each fact must be a
directed property-graph sextuple:

    (h, r, t, [tau_s, tau_e], c, iota)

Allowed exploration intents: FACT, CAUSAL, TEMPORAL, CONTRAST, EVOLUTION.
Allowed cardinality types: single_valued, multi_valued, unknown.

Speaker: {speaker}
Turn timestamp unix seconds: {timestamp}
Text: {text}

Rules:
1. Extract only useful, independently verifiable facts.
2. Normalize pronouns such as I/me/my to the speaker entity.
3. Normalize relations to concise snake_case predicates.
4. Use tau_e=null for still-valid facts.
5. Assign confidence in (0,1] using linguistic certainty.
6. Do not overwrite old facts; output the new fact only.
7. Return strict JSON only, no markdown or explanations.

Return format:
{{
  "facts": [
    {{
      "head": "user",
      "relation": "current_living_city",
      "tail": "beijing",
      "temporal_interval": {{"tau_s": 0.0, "tau_e": null}},
      "confidence": 0.9,
      "intent": "FACT",
      "cardinality_type": "single_valued",
      "evidence": "source span"
    }}
  ]
}}
"""


class PatternAtomicFactExtractor:
    """Rule-based fallback used when the DeepSeek API is unavailable."""

    def extract_facts_from_turn(
        self,
        speaker: str,
        text: str,
        session_timestamp: Optional[float],
        turn_index: int = 0,
        use_llm: bool = False,
    ) -> List[AtomicFact]:
        timestamp = time.time() if session_timestamp is None else session_timestamp
        speaker = canonical_entity(speaker)
        confidence = estimate_confidence(text)
        intent = infer_intent(text)
        facts: List[AtomicFact] = []

        for regex, relation, tail_group, forced_intent in PATTERNS:
            for match in re.finditer(regex, text, flags=re.IGNORECASE):
                tail = clean_tail(match.group(tail_group))
                if not tail:
                    continue
                relation_name = relation(match) if callable(relation) else relation
                tau_s = extract_time(text, timestamp)
                facts.append(
                    AtomicFact(
                        head=speaker,
                        relation=relation_name,
                        tail=tail,
                        temporal_interval=TemporalInterval(tau_s, math.inf),
                        confidence=confidence,
                        intent=forced_intent or intent,
                        cardinality=infer_cardinality(relation_name),
                        evidence=text,
                    )
                )

        facts.extend(extract_switch_facts(speaker, text, timestamp, confidence))
        facts.extend(extract_causal_facts(speaker, text, timestamp, confidence))
        return deduplicate_facts(facts)


class AtomicFactExtractor:

    def __init__(self, llm_client: str = "deepseek-v3", strict: bool = False) -> None:
        self.llm_client = llm_client
        self.strict = strict
        self.fallback = PatternAtomicFactExtractor()

    def extract_facts_from_turn(
        self,
        speaker: str,
        text: str,
        session_timestamp: Optional[float],
        turn_index: int = 0,
        use_llm: bool = True,
    ) -> List[AtomicFact]:
        timestamp = time.time() if session_timestamp is None else session_timestamp
        if not use_llm:
            return self.fallback.extract_facts_from_turn(speaker, text, timestamp, turn_index, use_llm=False)

        prompt = KG_CONSTRUCTION_PROMPT.format(speaker=canonical_entity(speaker), timestamp=timestamp, text=text)
        try:
            response = call_deepseek(prompt)
            facts = atomic_facts_from_llm_payload(response.get("resp_str", response), timestamp, text)
            if facts:
                return facts
            return self._fallback_or_raise(speaker, text, timestamp, turn_index, "DeepSeek returned no facts")
        except Exception as exc:
            return self._fallback_or_raise(speaker, text, timestamp, turn_index, f"DeepSeek extraction failed: {exc}")

    def _fallback_or_raise(self, speaker: str, text: str, timestamp: float, turn_index: int, reason: str) -> List[AtomicFact]:
        if self.strict:
            raise RuntimeError(reason)
        return self.fallback.extract_facts_from_turn(speaker, text, timestamp, turn_index, use_llm=False)


class MemoryConstructor:
    """Builds the memory graph from session/turn conversation JSON."""

    def __init__(self, llm_client: str = "deepseek-v3", strict_deepseek: bool = False) -> None:
        self.graph = MemoryGraph()
        self.fact_extractor = AtomicFactExtractor(llm_client=llm_client, strict=strict_deepseek)

    def process_conversation(self, conversation_data: Dict | List[Dict], use_llm: bool = True) -> MemoryGraph:
        for turn_index, turn in enumerate(iter_turns(conversation_data)):
            facts = self.fact_extractor.extract_facts_from_turn(
                speaker=turn.get("speaker", "user"),
                text=turn.get("text", ""),
                session_timestamp=parse_timestamp(turn.get("timestamp")),
                turn_index=turn_index,
                use_llm=use_llm,
            )
            for fact in facts:
                self.graph.add_atomic_fact(fact)
        return self.graph


def atomic_facts_from_llm_payload(payload: object, default_timestamp: float, source_text: str) -> List[AtomicFact]:
    if isinstance(payload, list):
        raw_facts = payload
    elif isinstance(payload, dict):
        raw_facts = payload.get("facts", payload.get("atomic_facts", []))
    elif isinstance(payload, str):
        parsed = json.loads(payload.strip().removeprefix("```json").removesuffix("```"))
        raw_facts = parsed if isinstance(parsed, list) else parsed.get("facts", parsed.get("atomic_facts", []))
    else:
        raw_facts = []

    facts = []
    for item in raw_facts:
        try:
            interval_data = item.get("temporal_interval", {})
            tau_s = parse_timestamp(interval_data.get("tau_s")) or default_timestamp
            raw_tau_e = interval_data.get("tau_e")
            tau_e = math.inf if raw_tau_e in (None, "null", "infinity", "inf", "") else (parse_timestamp(raw_tau_e) or float(raw_tau_e))
            relation = normalize_relation(item["relation"])
            facts.append(
                AtomicFact(
                    head=canonical_entity(item["head"]),
                    relation=relation,
                    tail=canonical_entity(item["tail"]),
                    temporal_interval=TemporalInterval(tau_s, tau_e),
                    confidence=float(item.get("confidence", 0.8)),
                    intent=coerce_intent(item.get("intent", "FACT")),
                    cardinality=RelationCardinality(item.get("cardinality_type", infer_cardinality(relation).value)),
                    evidence=item.get("evidence", item.get("evidence_span", source_text)),
                )
            )
        except Exception:
            continue
    return deduplicate_facts(facts)


def call_deepseek(prompt: str) -> Dict:
    try:
        from .api_tools import chat_completions_with_backoff
    except ImportError:
        from api_tools import chat_completions_with_backoff
    return chat_completions_with_backoff(prompt)


def iter_turns(conversation: Dict | List[Dict]) -> Iterable[Dict]:
    if isinstance(conversation, list):
        yield from conversation
        return
    for session in conversation.get("sessions", []):
        session_time = session.get("timestamp")
        for turn in session.get("turns", []):
            merged = dict(turn)
            merged.setdefault("timestamp", session_time)
            yield merged


def parse_timestamp(value: object) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(str(value), fmt).timestamp()
        except ValueError:
            pass
    try:
        return float(value)
    except Exception:
        return None


def extract_time(text: str, default: float) -> float:
    match = re.search(r"\b(20\d{2}[-/]\d{1,2}[-/]\d{1,2})\b", text)
    if match:
        parsed = parse_timestamp(match.group(1))
        if parsed is not None:
            return parsed
    return default


def canonical_entity(value: str) -> str:
    cleaned = " ".join(str(value).strip().replace("_", " ").split())
    if cleaned.lower() in {"i", "me", "my", "mine"}:
        return "user"
    return cleaned.lower().replace(" ", "_")


def normalize_relation(value: str) -> str:
    return "_".join(str(value).strip().lower().replace("-", "_").split())


def infer_cardinality(relation: str) -> RelationCardinality:
    relation = normalize_relation(relation)
    single_markers = ("current_", "living_city", "lives_in", "works_at", "job_title", "located_in")
    multi_markers = ("likes", "friend", "purchased", "owns", "visited", "mentions", "interested")
    if relation.startswith(single_markers) or any(marker in relation for marker in single_markers):
        return RelationCardinality.SINGLE_VALUED
    if any(marker in relation for marker in multi_markers):
        return RelationCardinality.MULTI_VALUED
    return RelationCardinality.UNKNOWN


def coerce_intent(value: object) -> ExplorationIntent:
    try:
        return ExplorationIntent(str(value))
    except Exception:
        try:
            return ExplorationIntent[str(value)]
        except Exception:
            return ExplorationIntent.FACT


def estimate_confidence(text: str) -> float:
    lowered = text.lower()
    if any(marker in lowered for marker in ("maybe", "might", "perhaps", "probably", "i think", "not sure")):
        return 0.55
    if any(marker in lowered for marker in ("always", "definitely", "certainly")):
        return 0.98
    return 0.9


def infer_intent(text: str) -> ExplorationIntent:
    lowered = text.lower()
    if any(word in lowered for word in ("because", "reason", "caused", "so that")):
        return ExplorationIntent.CAUSAL
    if any(word in lowered for word in ("before", "after", "when", "yesterday", "last", "next")):
        return ExplorationIntent.TEMPORAL
    if any(word in lowered for word in ("but", "instead", "different", "versus", "than")):
        return ExplorationIntent.CONTRAST
    if any(word in lowered for word in ("changed", "switched", "moved", "became", "now")):
        return ExplorationIntent.EVOLUTION
    return ExplorationIntent.FACT


def infer_like_relation(match: re.Match) -> str:
    tail = match.group(1).lower()
    food_words = {"pizza", "sushi", "noodles", "coffee", "tea", "pasta", "ramen", "salad"}
    return "likes_food" if any(word in tail for word in food_words) else "likes_topic"


PATTERNS = [
    (r"\bI\s+(?:live|am living)\s+in\s+([A-Za-z][A-Za-z\s\-]+?)(?:[.,;]|$)", "current_living_city", 1, ExplorationIntent.FACT),
    (r"\bI\s+moved\s+to\s+([A-Za-z][A-Za-z\s\-]+?)(?:[.,;]|$)", "current_living_city", 1, ExplorationIntent.EVOLUTION),
    (r"\bI\s+(?:work|am working)\s+at\s+([A-Za-z][A-Za-z0-9\s\-]+?)(?:[.,;]|$)", "works_at", 1, ExplorationIntent.FACT),
    (r"\bI\s+(?:like|love|prefer)\s+([A-Za-z][A-Za-z0-9\s\-]+?)(?:[.,;]|$)", infer_like_relation, 1, ExplorationIntent.FACT),
    (r"\bI\s+(?:bought|purchased|ordered)\s+([A-Za-z][A-Za-z0-9\s\-]+?)(?:[.,;]|$)", "purchased_item", 1, ExplorationIntent.FACT),
    (r"\bI\s+(?:visited|went to)\s+([A-Za-z][A-Za-z0-9\s\-]+?)(?:[.,;]|$)", "visited_place", 1, ExplorationIntent.TEMPORAL),
]


def extract_switch_facts(speaker: str, text: str, timestamp: float, confidence: float) -> List[AtomicFact]:
    pattern = r"(?:switched|changed)\s+from\s+([A-Za-z0-9\s\-]+?)\s+to\s+([A-Za-z0-9\s\-]+?)(?:\s+because|\s+after|[.,;]|$)"
    facts = []
    for match in re.finditer(pattern, text, flags=re.IGNORECASE):
        old_tail = clean_tail(match.group(1))
        new_tail = clean_tail(match.group(2))
        tau_s = extract_time(text, timestamp)
        facts.append(AtomicFact(speaker, "changed_from", old_tail, TemporalInterval(tau_s, tau_s), confidence, ExplorationIntent.EVOLUTION, RelationCardinality.MULTI_VALUED, text))
        facts.append(AtomicFact(speaker, "changed_to", new_tail, TemporalInterval(tau_s, math.inf), confidence, ExplorationIntent.EVOLUTION, RelationCardinality.MULTI_VALUED, text))
    return facts


def extract_causal_facts(speaker: str, text: str, timestamp: float, confidence: float) -> List[AtomicFact]:
    if "because" not in text.lower():
        return []
    before, after = re.split(r"\bbecause\b", text, maxsplit=1, flags=re.IGNORECASE)
    event = clean_tail(before)
    reason = clean_tail(after)
    if not event or not reason:
        return []
    tau_s = extract_time(text, timestamp)
    return [
        AtomicFact(speaker, "experienced_event", event, TemporalInterval(tau_s, math.inf), confidence, ExplorationIntent.CAUSAL, RelationCardinality.MULTI_VALUED, text),
        AtomicFact(event, "caused_by", reason, TemporalInterval(tau_s, math.inf), confidence, ExplorationIntent.CAUSAL, RelationCardinality.MULTI_VALUED, text),
    ]


def clean_tail(value: str) -> str:
    value = re.sub(r"\b(in|at|on|the|a|an|my|our)\b", " ", value, flags=re.IGNORECASE)
    return canonical_entity(value.strip(" .,:;!?\"'"))


def deduplicate_facts(facts: List[AtomicFact]) -> List[AtomicFact]:
    seen = set()
    result = []
    for fact in facts:
        signature = (fact.head, fact.relation, fact.tail, fact.temporal_interval.start)
        if signature not in seen:
            result.append(fact)
            seen.add(signature)
    return result
