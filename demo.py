"""
End-to-end KG inference demo using REAL modules.
This demo builds a sample conversation and a memory graph, runs the retriever
to extract evidence, then produces a short answer using a simple rule-based
answerer (as a stand-in for a full LLM backend such as DeepSeek).

Run:
    python -m REAL.kg_inference.demo

The demo prints the retrieved evidence and the produced answer and writes
results to REAL/kg_inference/output.json
"""
from __future__ import annotations
import json
import time
from REAL.memory import MemoryGraph, make_fact
from REAL.memory_retrieval import BeamSearchRetriever


def build_memory(mem: MemoryGraph):
    mem.set_relation_cardinality('current_living_city', 'single')
    mem.set_relation_cardinality('likes_food', 'multi')
    mem.add_fact(make_fact('user', 'current_living_city', 'Beijing', tau_s='2020-01-01', tau_e=None, c=0.95, iota='FACT'))
    mem.add_fact(make_fact('user', 'likes_food', 'pizza', tau_s='2019-06-01', tau_e=None, c=0.9, iota='FACT'))
    mem.add_fact(make_fact('user', 'likes_food', 'sushi', tau_s='2021-03-01', tau_e=None, c=0.85, iota='FACT'))
    mem.add_fact(make_fact('user', 'current_living_city', 'Shanghai', tau_s='2015-01-01', tau_e='2019-12-31', c=0.9, iota='FACT'))
    mem.add_fact(make_fact('user', 'purchased_item', 'red_shoes', tau_s='2022-05-01', c=0.8, iota='FACT'))
    mem.add_fact(make_fact('user', 'purchased_item', 'blue_shoes', tau_s='2023-02-01', c=0.85, iota='FACT'))


def path_to_text(path):
    parts = []
    for node, attr in path:
        if attr is None:
            parts.append(node)
        else:
            r = attr.get('r', '')
            tau = attr.get('tau')
            c = attr.get('c')
            parts.append(f"{r} -> {node} [tau={tau}, c={c}]")
    return ' | '.join(parts)


def synthesize_context(paths):
    # Convert retrieved paths to a single context string
    if not paths:
        return 'No evidence found.'
    lines = [path_to_text(p) for p in paths]
    return '\n'.join(lines)


def simple_rule_answer(question: str, context: str) -> str:
    # Very small rule-based answerer for demo purposes
    q = question.lower()
    if 'switch' in q or 'why' in q:
        if 'red_shoes' in context and 'blue_shoes' in context:
            # extract dates if present in context
            if '2022' in context and '2023' in context:
                return 'User purchased blue_shoes after red_shoes.'
            return 'User bought blue_shoes after having red_shoes.'
        if 'red_shoes' in context:
            return 'User had red_shoes.'
    return 'No short answer available.'


def run_demo():
    # sample QA
    question = 'Why did the user switch from red shoes to blue shoes?'

    mem = MemoryGraph()
    build_memory(mem)

    retr = BeamSearchRetriever(mem, k=3, theta_stable=0.75, max_depth=3)
    paths = retr.retrieve(question)

    context = synthesize_context(paths)

    answer = simple_rule_answer(question, context)

    output = {
        'question': question,
        'retrieved_context': context,
        'answer': answer,
        'timestamp': time.time()
    }

    print('=== Retrieved Evidence ===')
    print(context)
    print('\n=== Answer ===')
    print(answer)

    with open('REAL/kg_inference/output.json', 'w') as f:
        json.dump(output, f, indent=2)


if __name__ == '__main__':
    run_demo()
