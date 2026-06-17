# REAL: A Reasoning-Enhanced Graph Framework for Long-Term Memory Management of LLMs

## Code Structure

- `memory_construction.py` — `MemoryGraph` and `Fact` types. Implements atomic fact insertion $(h, r, t, [\tau_s, \tau_e], c, \iota)$, temporal interval merging/closing, and relation-cardinality-aware updates (single/multi/unknown). 
- `root_entity_anchor.py` — root entity extraction and intent decoupling.
- `semantic_evaluator.py` — semantic scorer and path scoring functions producing $S_{QR}$, $S_{LC}$, and $S_{AS}$.
- `counterfactual_inference.py` — counterfactual inference helper used when normal expansion yields no good candidates.
- `memory_retrieval.py` — modular Beam Search retriever that composes the above components into a retrieval pipeline.
- `requirements.txt` — Python package requirements.

## Quick start

1. Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

2. Install dependencies:

```bash
pip install -r ./requirements.txt
```

3. Run the demo for end-to-end KG inference:

```bash
python demo.py
```

## Evaluation on Datasets

### LoCoMo

```bash
bash ./evaluation/locomo/scripts/evaluate_deepseek.sh # DeepSeek evaluation script
```
