"""
Memory Construction Module
Constructs a temporal, confidence-aware property graph from conversational data.
"""

import json
import time
from typing import Dict, List, Tuple, Optional, Set
from dataclasses import dataclass, field
from enum import Enum
from datetime import datetime
import re
from dateutil import parser
from api_tools import *


_KG_CONSTRUCTION="""
You are a memory construction module for a long-term dialogue memory system.

Your task is to read a conversation turn and extract atomic memory facts that can be stored in a directed property graph.

Each extracted fact must be represented as a sextuple:

    (h, r, t, [tau_s, tau_e], c, iota)

where:
- h: head entity
- r: relation
- t: tail entity
- [tau_s, tau_e]: valid temporal interval of the fact
- c: confidence score in (0, 1]
- iota: exploration intent label

The memory graph stores facts as directed property edges. Each fact should be concise, atomic, and independently verifiable.

Available exploration intent labels:
- FACT: factual attribute or general preference
- CAUSAL: causal relation, reason, motivation, consequence
- TEMPORAL: temporal order, before/after relation, time-dependent event
- CONTRAST: comparison, contrast, opposition, preference difference
- EVOLUTION: change over time, state transition, updated attribute

Input:
Speaker: {speaker}
Text: {text}

Instructions:

1. Atomic fact extraction
Extract only facts that are useful for future retrieval, reasoning, personalization, or answering user queries.
Each fact should contain one head entity, one relation, and one tail entity.
Do not combine multiple facts into one edge.

2. Entity normalization
Normalize entity mentions into canonical names.
For pronouns such as "I", "me", "my", "he", "she", "it", infer the correct entity from context if possible.
If the referent is unclear, mark the fact as low confidence.

3. Relation normalization
Normalize relation names into short snake_case predicates.
Examples:
- "lives in" -> current_living_city
- "likes" -> likes_food / likes_activity / likes_topic
- "works at" -> works_at
- "because of" -> caused_by
- "before" -> before
- "changed from X to Y" -> changed_from / changed_to

Prefer relations from the provided relation schema. If no suitable relation exists, create a clear and minimal new relation name.

4. Temporal interval assignment
Assign a temporal interval [tau_s, tau_e] to each fact.
- If the fact is stated as currently valid, use [CURRENT_TIME, infinity].
- If the utterance explicitly mentions a time, use that time as tau_s.
- If the fact describes a past bounded event, use the mentioned event time as both start and end if appropriate.
- If the fact updates a single-valued attribute, mark the new fact as starting at the update time. Do not overwrite previous facts.
- If no explicit time is available, use CURRENT_TIME as tau_s and infinity as tau_e.

5. Confidence scoring
Assign confidence c in (0, 1] based on linguistic certainty:
- 0.90-1.00: explicit, definitive statements, e.g., "I am", "I live", "I bought", "I always"
- 0.70-0.89: likely true but less direct, e.g., inferred from context or mildly uncertain
- 0.40-0.69: uncertain statements, e.g., "maybe", "probably", "I think", "might"
- 0.10-0.39: weak, speculative, ambiguous, or unclear reference

Do not inflate confidence for inferred facts.

6. Exploration intent labeling
Assign one intent label iota:
- FACT: stable factual information, attributes, preferences, ownership, occupation
- CAUSAL: reason, cause, effect, motivation, explanation
- TEMPORAL: sequence, order, schedule, before/after, time-specific event
- CONTRAST: comparison, difference, alternative choices, preference contrast
- EVOLUTION: state change, updated preference, changed location, changed job, transition over time

7. Cardinality-aware update suggestion
For each fact, infer whether its relation is:
- single_valued: only one tail entity can be valid at a time, e.g., current_living_city, current_job_title
- multi_valued: multiple tail entities can coexist, e.g., likes_food, friend_of, purchased_item
- unknown: unclear cardinality

If the new fact conflicts with an existing single-valued fact, do not overwrite it. Instead, suggest closing the old fact's tau_e at the new fact's tau_s and inserting the new fact.

8. Exclusion rules
Do not store:
- trivial conversational filler
- temporary instructions that are not useful later
- pure greetings
- facts about third parties unless they are important to the user's future context
- sensitive personal attributes unless the user explicitly asks to remember/store them
- unsupported assumptions

9. Output format
Return valid JSON array only.
Do not include explanations outside the JSON.

### Return Format:
```json
[
    {{
    "head": "...",
    "relation": "...",
    "tail": "...",
    "temporal_interval": {{
        "tau_s": "...",
        "tau_e": "..."
    }},
    "confidence": 0.0,
    "intent": "FACT | CAUSAL | TEMPORAL | CONTRAST | EVOLUTION",
    "cardinality_type": "single_valued | multi_valued | unknown",
    "evidence_span": "...",
    "storage_action": "insert | merge_interval | close_old_and_insert | skip",
    "update_rationale": "brief reason for the storage action"
    }}
]
```
"""


class RelationCardinality(Enum):
    """Cardinality types for relations in the memory graph"""
    SINGLE_VALUED = "single_valued"  # At most one value at any time (e.g., current_living_city)
    MULTI_VALUED = "multi_valued"    # Multiple values can coexist (e.g., likes_food)
    UNKNOWN = "unknown"              # Unknown cardinality, default to multi-valued


class ExplorationIntent(Enum):
    """Intent labels for guiding memory exploration"""
    FACT = "FACT"                    # Factual information
    CAUSAL = "CAUSAL"                # Causal relationships
    TEMPORAL = "TEMPORAL"            # Temporal relationships
    CONTRAST = "CONTRAST"            # Contrasting information
    EVOLUTION = "EVOLUTION"          # Evolution/change of attributes


@dataclass
class TemporalInterval:
    """Represents a temporal interval [start, end]"""
    start: float  # Timestamp (unix time or relative)
    end: float = float('inf')  # End time, infinity means "still valid"
    
    def contains(self, timestamp: float) -> bool:
        """Check if timestamp is within this interval"""
        return self.start <= timestamp <= self.end
    
    def overlaps(self, other: 'TemporalInterval') -> bool:
        """Check if this interval overlaps with another"""
        return not (self.end < other.start or other.end < self.start)
    
    def to_dict(self) -> Dict:
        return {"start": self.start, "end": self.end}
    
    @staticmethod
    def from_dict(d: Dict) -> 'TemporalInterval':
        return TemporalInterval(d["start"], d.get("end", float('inf')))


@dataclass
class AtomicFact:
    """
    Atomic fact representing a single triple in the memory graph.
    Sextuple: (head, relation, tail, temporal_interval, confidence, intent)
    """
    head: str  # Head entity
    relation: str  # Relation type
    tail: str  # Tail entity
    temporal_interval: TemporalInterval  # Valid time interval
    confidence: float  # Confidence score in (0, 1]
    intent: ExplorationIntent  # Exploration intent
    
    def to_dict(self) -> Dict:
        return {
            "head": self.head,
            "relation": self.relation,
            "tail": self.tail,
            "temporal_interval": self.temporal_interval.to_dict(),
            "confidence": self.confidence,
            "intent": self.intent.value
        }
    
    @staticmethod
    def from_dict(d: Dict) -> 'AtomicFact':
        return AtomicFact(
            head=d["head"],
            relation=d["relation"],
            tail=d["tail"],
            temporal_interval=TemporalInterval.from_dict(d["temporal_interval"]),
            confidence=d["confidence"],
            intent=ExplorationIntent[d["intent"]]
        )


@dataclass
class MemoryEdge:
    """Represents an edge in the memory graph with all metadata"""
    source: str
    relation: str
    target: str
    temporal_intervals: List[TemporalInterval] = field(default_factory=list)
    confidence_scores: List[float] = field(default_factory=list)
    intents: List[ExplorationIntent] = field(default_factory=list)
    
    def get_confidence_at_time(self, timestamp: float) -> float:
        """Get confidence score at a specific time"""
        max_conf = 0.0
        for interval, confidence in zip(self.temporal_intervals, self.confidence_scores):
            if interval.contains(timestamp):
                max_conf = max(max_conf, confidence)
        return max_conf
    
    def is_valid_at_time(self, timestamp: float, stable_threshold: float = 0.8) -> bool:
        """Check if edge is valid at a specific time"""
        conf = self.get_confidence_at_time(timestamp)
        return conf >= stable_threshold


class MemoryGraph:
    """
    Temporal, confidence-aware property graph for storing conversational memory.
    """
    
    def __init__(self):
        """Initialize the memory graph"""
        self.edges: Dict[Tuple[str, str, str], MemoryEdge] = {}  # (source, relation, target) -> MemoryEdge
        self.entities: Set[str] = set()
        self.relation_cardinality: Dict[str, RelationCardinality] = {}
        
    def add_atomic_fact(self, fact: AtomicFact):
        """
        Add an atomic fact to the graph with non-destructive temporal evolution.
        Implements cardinality-aware update strategy.
        """
        key = (fact.head, fact.relation, fact.tail)
        
        # Update entity set
        self.entities.add(fact.head)
        self.entities.add(fact.tail)
        
        # Determine relation cardinality if unknown
        if fact.relation not in self.relation_cardinality:
            self.relation_cardinality[fact.relation] = RelationCardinality.UNKNOWN
        
        cardinality = self.relation_cardinality[fact.relation]
        
        # Handle existing facts with same head and relation but possibly different tail
        same_head_rel_edges = [
            (k, e) for k, e in self.edges.items() 
            if k[0] == fact.head and k[1] == fact.relation
        ]
        
        if cardinality == RelationCardinality.SINGLE_VALUED:
            self._handle_single_valued_update(fact, same_head_rel_edges)
        else:
            # Default to multi-valued for unknown
            self._handle_multi_valued_update(fact, key)
    
    def _handle_single_valued_update(self, fact: AtomicFact, same_head_rel_edges: List):
        """Handle update for single-valued relations"""
        key = (fact.head, fact.relation, fact.tail)
        
        for (h, r, t), edge in same_head_rel_edges:
            if t == fact.tail:
                # Same triple, merge intervals
                if key in self.edges:
                    self._merge_intervals(self.edges[key], fact)
                else:
                    self.edges[key] = MemoryEdge(
                        source=fact.head,
                        relation=fact.relation,
                        target=fact.tail,
                        temporal_intervals=[fact.temporal_interval],
                        confidence_scores=[fact.confidence],
                        intents=[fact.intent],
                    )
            else:
                # Different tail, check for conflict
                old_edge_key = (h, r, t)
                if fact.temporal_interval.overlaps(edge.temporal_intervals[-1] if edge.temporal_intervals else TemporalInterval(0)):
                    # Conflicting fact - close old interval
                    if edge.temporal_intervals:
                        old_interval = edge.temporal_intervals[-1]
                        if old_interval.end == float('inf'):
                            old_interval.end = fact.temporal_interval.start
                    # Add new fact
                    if key not in self.edges:
                        self.edges[key] = MemoryEdge(
                            source=fact.head,
                            relation=fact.relation,
                            target=fact.tail,
                            temporal_intervals=[fact.temporal_interval],
                            confidence_scores=[fact.confidence],
                            intents=[fact.intent]
                        )
    
    def _handle_multi_valued_update(self, fact: AtomicFact, key: Tuple):
        """Handle update for multi-valued relations"""
        if key in self.edges:
            edge = self.edges[key]
            # Check if exact triple already exists with overlapping interval
            has_overlap = False
            for interval in edge.temporal_intervals:
                if interval.overlaps(fact.temporal_interval):
                    has_overlap = True
                    # Merge the intervals
                    self._merge_intervals(edge, fact)
                    break
            
            if not has_overlap:
                # Add as parallel edge
                edge.temporal_intervals.append(fact.temporal_interval)
                edge.confidence_scores.append(fact.confidence)
                edge.intents.append(fact.intent)
        else:
            # Create new edge
            self.edges[key] = MemoryEdge(
                source=fact.head,
                relation=fact.relation,
                target=fact.tail,
                temporal_intervals=[fact.temporal_interval],
                confidence_scores=[fact.confidence],
                intents=[fact.intent]
            )
    
    def _merge_intervals(self, edge: MemoryEdge, new_fact: AtomicFact):
        """Merge temporal intervals for the same triple"""
        if edge.temporal_intervals:
            old_interval = edge.temporal_intervals[-1]
            new_start = min(old_interval.start, new_fact.temporal_interval.start)
            edge.temporal_intervals[-1] = TemporalInterval(new_start, float('inf'))
            # Update confidence to max
            edge.confidence_scores[-1] = max(edge.confidence_scores[-1], new_fact.confidence)
        else:
            edge.temporal_intervals.append(new_fact.temporal_interval)
            edge.confidence_scores.append(new_fact.confidence)
            edge.intents.append(new_fact.intent)
    
    def get_neighbors(self, entity: str, timestamp: Optional[float] = None,
                    stable_threshold: float = 0.8,
                    intent_filter: Optional[ExplorationIntent] = None) -> List[Tuple[str, str, str, MemoryEdge]]:
        """
        Get valid neighbors of an entity at a specific time.
        
        Args:
            entity: The source entity
            timestamp: Query time (None for current time)
            stable_threshold: Minimum confidence for "stable" facts
            intent_filter: Filter by exploration intent
            
        Returns:
            List of (relation, target_entity, confidence, edge) tuples
        """
        if timestamp is None:
            timestamp = time.time()
        
        neighbors = []
        for (source, relation, target), edge in self.edges.items():
            if source == entity:
                # Check temporal validity
                if not edge.is_valid_at_time(timestamp, stable_threshold):
                    continue
                
                # Check intent compatibility if filter provided
                if intent_filter and intent_filter not in edge.intents:
                    continue
                
                # Get current confidence
                conf = edge.get_confidence_at_time(timestamp)
                neighbors.append((relation, target, conf, edge))
        
        return neighbors
    
    def to_dict(self) -> Dict:
        """Serialize graph to dictionary"""
        edges_list = []
        for (source, relation, target), edge in self.edges.items():
            edge_dict = {
                "source": source,
                "relation": relation,
                "target": target,
                "temporal_intervals": [iv.to_dict() for iv in edge.temporal_intervals],
                "confidence_scores": edge.confidence_scores,
                "intents": [i.value for i in edge.intents]
            }
            edges_list.append(edge_dict)
        
        return {
            "edges": edges_list,
            "entities": list(self.entities),
            "relation_cardinality": {k: v.value for k, v in self.relation_cardinality.items()}
        }
    
    @staticmethod
    def from_dict(d: Dict) -> 'MemoryGraph':
        """Deserialize graph from dictionary"""
        graph = MemoryGraph()
        
        for edge_dict in d.get("edges", []):
            edge = MemoryEdge(
                source=edge_dict["source"],
                relation=edge_dict["relation"],
                target=edge_dict["target"],
                temporal_intervals=[TemporalInterval.from_dict(iv) for iv in edge_dict["temporal_intervals"]],
                confidence_scores=edge_dict["confidence_scores"],
                intents=[ExplorationIntent[i] for i in edge_dict["intents"]]
            )
            key = (edge.source, edge.relation, edge.target)
            graph.edges[key] = edge
            graph.entities.add(edge.source)
            graph.entities.add(edge.target)
        
        for rel, card in d.get("relation_cardinality", {}).items():
            graph.relation_cardinality[rel] = RelationCardinality(card)
        
        return graph


class AtomicFactExtractor:
    """
    Extracts atomic facts from conversational turns.
    Can be integrated with LLM for fact extraction.
    """
    
    def __init__(self, llm_client='deepseek-v3'):
        """
        Initialize fact extractor
        """
        self.llm_client = llm_client
    
    def extract_facts_from_turn(self, 
                            speaker: str,
                            text: str,
                            session_timestamp: float,
                            turn_index: int,
                            use_llm: bool = True) -> List[AtomicFact]:
        """
        Extract atomic facts from a conversational turn.
        
        Args:
            speaker: Name of the speaker
            text: The conversational text
            session_timestamp: Session timestamp
            turn_index: Turn index within session
            use_llm: Whether to use LLM for extraction
            
        Returns:
            List of extracted atomic facts
        """
        # if use_llm and self.llm_client: # DeepSeek-V3
        if use_llm: # DeepSeek-V3
            print("Use LLM for fact extraction!")
            return self._extract_with_llm(speaker, text, session_timestamp, turn_index)
        else:
            return self._extract_with_patterns(speaker, text, session_timestamp, turn_index)
    
    def _extract_with_patterns(self, speaker: str, text: str, 
                              session_timestamp: float, turn_index: int) -> List[AtomicFact]:
        """Simple pattern-based fact extraction"""
        facts = []
        
        # Example patterns - in practice, would use more sophisticated NLP
        patterns = [
            (r"I (?:am|\'m) (\w+)", "is_state", lambda m: m.group(1)),
            (r"I like (\w+)", "likes", lambda m: m.group(1)),
            (r"I work at (?:the )?(\w+)", "works_at", lambda m: m.group(1)),
            (r"I live in (\w+)", "lives_in", lambda m: m.group(1)),
        ]
        
        # Determine confidence based on linguistic cues
        confidence = self._estimate_confidence(text)
        intent = self._infer_intent(text)
        
        for pattern, relation, extractor in patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                try:
                    tail = extractor(match)
                    fact = AtomicFact(
                        head=speaker,
                        relation=relation,
                        tail=tail,
                        temporal_interval=TemporalInterval(session_timestamp, float('inf')),
                        confidence=confidence,
                        intent=intent
                    )
                    facts.append(fact)
                except:
                    pass
        
        return facts
    
    def _extract_with_llm(self, speaker: str, text: str,
                         session_timestamp: float, turn_index: int) -> List[AtomicFact]:
        """Extract facts using LLM"""
        
#         prompt = f"""Extract atomic facts from the following conversational turn.
# Return as JSON list with each fact having: head, relation, tail, confidence (0-1), intent.

# Speaker: {speaker}
# Text: {text}

# Guidelines:
# - Head entity is the speaker or mentioned entity
# - Relation is the predicate/relation type
# - Tail entity is the object
# - Confidence: 1.0 for definitive statements, lower (0.5-0.8) for uncertain statements with modal verbs like "might", "perhaps"
# - Intent: FACT (factual), CAUSAL (causal relationships), TEMPORAL (temporal relationships), CONTRAST (contrasting), EVOLUTION (change)

# Return only valid JSON array."""
        
        # prompt = _KG_CONSTRUCTION.format(
        #     DIALOGUE_HISTORY="",  # Could include previous turns for context
        #     CURRENT_TURN=f"{speaker} said: \"{text}\"",
        #     CURRENT_TIME=session_timestamp,
        #     ENTITY_SCHEMA="",  # Could include known entities
        #     RELATION_SCHEMA="",  # Could include known relations
        #     EXISTING_MEMORY=""  # Could include relevant existing facts
        # )
        prompt = _KG_CONSTRUCTION.format(
            speaker=speaker,
            text=text
        )

        try:
            response = chat_completions_with_backoff(prompt)
            # facts_data = json.loads(response['resp_str'].strip("```json")) # optional
            facts_data = response['resp_str']
            
            facts = []
            for fact_data in facts_data: # ["atomic_facts"]:
                fact = AtomicFact(
                    head=fact_data.get("head", speaker),
                    relation=fact_data.get("relation", "mentioned"),
                    tail=fact_data.get("tail", ""),
                    temporal_interval=TemporalInterval(session_timestamp, float('inf')),
                    confidence=fact_data.get("confidence", 0.8),
                    intent=ExplorationIntent[fact_data.get("intent", "FACT")]
                )
                facts.append(fact)
            
            return facts
        except Exception as e:
            print(f"Error in LLM-based extraction: {e}")
            return []
    
    def _estimate_confidence(self, text: str) -> float:
        """Estimate confidence based on linguistic cues"""
        low_confidence_markers = ["might", "perhaps", "maybe", "could", "possibly", "probably"]
        high_confidence_markers = ["definitely", "certainly", "always", "never", "is"]
        
        text_lower = text.lower()
        
        # Count markers
        low_count = sum(1 for marker in low_confidence_markers if marker in text_lower)
        high_count = sum(1 for marker in high_confidence_markers if marker in text_lower)
        
        if low_count > 0:
            return 0.6
        elif high_count > 0:
            return 0.95
        else:
            return 0.8
    
    def _infer_intent(self, text: str) -> ExplorationIntent:
        """Infer exploration intent from text"""
        text_lower = text.lower()
        
        if any(word in text_lower for word in ["because", "cause", "reason", "due to"]):
            return ExplorationIntent.CAUSAL
        elif any(word in text_lower for word in ["before", "after", "then", "previously", "next"]):
            return ExplorationIntent.TEMPORAL
        elif any(word in text_lower for word in ["but", "however", "instead", "contrary", "opposite"]):
            return ExplorationIntent.CONTRAST
        elif any(word in text_lower for word in ["changed", "evolved", "different", "became", "switched"]):
            return ExplorationIntent.EVOLUTION
        else:
            return ExplorationIntent.FACT


class MemoryConstructor:
    """
    Main class for constructing the memory graph from conversational data.
    """
    
    def __init__(self, llm_client=None):
        """
        Initialize the memory constructor
        
        Args:
            llm_client: Optional LLM client for fact extraction
        """
        self.graph = MemoryGraph()
        self.fact_extractor = AtomicFactExtractor(llm_client)
        self.conversation_history = []
    
    def process_conversation(self, conversation_data: Dict, use_llm: bool = True) -> MemoryGraph:
        """
        Process a complete conversation and build memory graph
        
        Args:
            conversation_data: Conversation data from LoCoMo format
            use_llm: Whether to use LLM for fact extraction
            
        Returns:
            The constructed MemoryGraph
        """
        self.graph = MemoryGraph()
        
        # Extract sessions
        session_num = 1 # 0
        while f"session_{session_num}" in conversation_data.get("conversation", {}):
            session_key = f"session_{session_num}"
            session_data = conversation_data["conversation"][session_key]
            
            # Get session timestamp
            timestamp_key = f"session_{session_num}_date_time"
            session_timestamp = self._parse_timestamp(
                conversation_data.get("conversation", {}).get(timestamp_key, time.time())
            )
            
            # Process turns
            turn_index = 0
            for turn in session_data:
                speaker = turn.get("speaker", "Unknown")
                text = turn.get("text", "")
                
                # Extract facts
                facts = self.fact_extractor.extract_facts_from_turn(
                    speaker, text, session_timestamp, turn_index,
                    use_llm=use_llm
                )
                
                # Add facts to graph
                for fact in facts:
                    self.graph.add_atomic_fact(fact)
                    self.conversation_history.append({
                        "session": session_num,
                        "turn": turn_index,
                        "speaker": speaker,
                        "fact": fact.to_dict()
                    })
                
                turn_index += 1
            
            session_num += 1
        
        return self.graph
    
    def _parse_timestamp(self, timestamp_str) -> float:
        """Parse timestamp string to unix time"""
        if isinstance(timestamp_str, (int, float)):
            return float(timestamp_str)
        
        try:
            # Try common date formats
            for fmt in ["%Y-%m-%d %H:%M:%S", "%Y-%m-%d", "%d/%m/%Y", "%m/%d/%Y"]:
                try:
                    dt = datetime.strptime(timestamp_str, fmt)
                    return dt.timestamp()
                except:
                    pass

            try:
                dt_object = parser.parse(timestamp_str)
                # return dt_object.strftime("%Y-%m-%d %H:%M:%S")
                return dt_object.timestamp()
            except:
                pass
        
        except:
            pass
        
        # Default to current time
        return time.time()
    
    def export_graph(self, filepath: str):
        """Export graph to JSON file"""
        with open(filepath, 'w') as f:
            json.dump(self.graph.to_dict(), f, indent=2)
    
    def import_graph(self, filepath: str):
        """Import graph from JSON file"""
        with open(filepath, 'r') as f:
            data = json.load(f)
            self.graph = MemoryGraph.from_dict(data)


def demo_memory_construction(sample_data, idx):
    """Demonstration of memory construction"""
    
    # Create constructor
    constructor = MemoryConstructor()
    
    # Sample conversation data (LoCoMo format)
    # sample_data = {
    #     "sample_id": "demo_001",
    #     "conversation": {
    #         "speaker_a": "Alice",
    #         "speaker_b": "Bob",
    #         "session_0": [
    #             {
    #                 "speaker": "Alice",
    #                 "dia_id": "0_0",
    #                 "text": "Hi Bob! I'm a software engineer at Google."
    #             },
    #             {
    #                 "speaker": "Bob",
    #                 "dia_id": "0_1",
    #                 "text": "Nice! I like working with Python and AI technologies."
    #             }
    #         ],
    #         "session_0_date_time": "1:56 pm on 8 May, 2023"
    #     }
    # }
    
    # Process conversation
    graph = constructor.process_conversation(sample_data, use_llm=True)
    
    # Print graph statistics
    print(f"Entities: {len(graph.entities)}")
    print(f"Relations: {len(graph.edges)}")
    
    # Print extracted facts
    for (source, relation, target), edge in graph.edges.items():
        print(f"{source} --[{relation}]--> {target}")
        print(f"  Confidence: {edge.confidence_scores}")
        print(f"  Intent: {edge.intents}")
    
    # Export
    constructor.export_graph(f"./tmp/demo_graph_{str(idx)}.json")
    print(f"\nGraph exported to ./tmp/demo_graph_{str(idx)}.json")


def process_data():
    file_path = "/etc/ssd1/keerlu/agent_memory/datasets/general/locomo_new/data/locomo10.json"
    samples = json.load(open(file_path))
    print(len(samples))
    for idx, in_data in enumerate(samples):
        # speakers_names = list(set([d['speaker'] for d in in_data['conversation']['session_1']]))
        print(in_data.keys())
        demo_memory_construction(in_data, idx)

if __name__ == "__main__":
    # demo_memory_construction()
    process_data()