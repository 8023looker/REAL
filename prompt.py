import json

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
Conversation context:
{DIALOGUE_HISTORY}

Current turn:
{CURRENT_TURN}

Current timestamp:
{CURRENT_TIME}

Known entity schema:
{ENTITY_SCHEMA}

Known relation schema:
{RELATION_SCHEMA}

Existing memory facts involving related entities:
{EXISTING_MEMORY}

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
Return valid JSON only.
Do not include explanations outside the JSON.

JSON schema:

{
  "atomic_facts": [
    {
      "head": "...",
      "relation": "...",
      "tail": "...",
      "temporal_interval": {
        "tau_s": "...",
        "tau_e": "..."
      },
      "confidence": 0.0,
      "intent": "FACT | CAUSAL | TEMPORAL | CONTRAST | EVOLUTION",
      "cardinality_type": "single_valued | multi_valued | unknown",
      "evidence_span": "...",
      "storage_action": "insert | merge_interval | close_old_and_insert | skip",
      "update_rationale": "brief reason for the storage action"
    }
  ],
  "facts_to_skip": [
    {
      "text_span": "...",
      "reason": "trivial | ambiguous | sensitive | unsupported | not useful"
    }
  ]
}
"""