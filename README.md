# REAL: A Reasoning-Enhanced Graph Framework for Long-Term Memory Management of LLMs

The graphic below provides an overview of the REAL pipeline.
![Illustration of REAL.](figures/Agent_Memory_pipeline.svg)

## 📦 Code Structure

- *Memory Construction*: implements atomic fact insertion $(h, r, t, [\tau_s, \tau_e], c, \iota)$ from conversation turns, performs temporal interval merging/closing, and relation-cardinality-aware updates (single/multi/unknown).
- *Memory Retrieval*: performs root entity anchoring, intent decoupling, temporal/confidence/intent filtering, as well as semantic evaluator-guided beam search based on $S_{QR}$, $S_{LC}$, and $S_{AS}$.
- *Counterfactual Repair*: generates query-local virtual inferred edges when normal expansion cannot find reliable candidates.
- *Evidence Aggregation*: outputs a compact memory subgraph and the full JSON result.

```text
REAL/
  ├── examples/                   # Example conversation input
  ├── outputs/                    # Default generated outputs
  ├── memory_construction.py      # AtomicFact, MemoryGraph, temporal updates
  ├── root_entity_anchor.py       # Root entity anchoring and intent decoupling
  ├── semantic_evaluator.py       # S_QR, S_LC, S_AS semantic evaluation
  ├── counterfactual_inference.py # Query-local virtual-edge inference repair
  ├── memory_retrieval.py         # Semantic evaluator-guided hybrid beam search
  ├── pipeline.py                 # End-to-End pipeline
  └── requirements.txt            # Python package requirements
```


## 📦 Environment

We use the following backends by default:

- DeepSeek-V3: iimplemented through `chat_completions_with_backoff` in `REAL/api_tools.py`.
- [BGE-M3](https://huggingface.co/BAAI/bge-m3): loads the local model from `REAL/model/bge_m3` and computes semantic similarity with `FlagEmbedding.BGEM3FlagModel(...).encode(... )['dense_vecs']`.

Install dependencies:

```bash
pip install -r REAL/requirements.txt
```

Configure `REAL/api_tools.py` with your llm-compatible `base_url` and `api_key`, and place BGE-M3 files under:

```text
REAL/model/bge_m3
```


## 🎯 Quick Start

Run the end-to-end demo:

```bash
python -m REAL.pipeline demo
```

By default, if llm backend is unavailable, the pipeline falls back to rule-based extraction and lexical similarity. To force the llm backends:

```bash
python -m REAL.pipeline demo --strict-deepseek --strict-bge --strict-llm-scoring
```

The output is written to:

```text
REAL/outputs/demo_result.json
```


## 🎯 Step-by-Step Usage

1. Build a memory graph from a conversation:

```bash
python -m REAL.pipeline build \
  --input REAL/examples/sample_conversation.json \
  --graph REAL/outputs/memory_graph.json
```

2. Retrieve an evidence memory subgraph from an existing graph:

```bash
python -m REAL.pipeline retrieve \
  --graph REAL/outputs/memory_graph.json \
  --query "Why did the user switch from red shoes to blue shoes?" \
  --output REAL/outputs/retrieval.json \
  --bge-model-path REAL/model/bge_m3
```

3. Build and retrieve in one command:

```bash
python -m REAL.pipeline run \
  --input REAL/examples/sample_conversation.json \
  --query "Where does the user live now?" \
  --graph REAL/outputs/memory_graph.json \
  --output REAL/outputs/result.json
```


## 🎯 Input Format

The input is session/turn JSON:

```json
{
  "sessions": [
    {
      "timestamp": "2023-02-01",
      "turns": [
        {"speaker": "user", "text": "I moved to Beijing."}
      ]
    }
  ]
}
```

A direct list of turns is also supported:

```json
[
  {"speaker": "user", "timestamp": "2023-02-01", "text": "I bought blue shoes."}
]
```


## 🎯 Key Parameters

- `--beam-width`: beam width per root entity. Default: `3`.
- `--max-depth`: maximum traversal depth. Default: `3`.
- `--top-m`: candidate-neighbor limit before expansion. Default: `5`.
- `--stable-threshold`: stable confidence threshold. Default: `0.8`.
- `--relevance-threshold` / `--coherence-threshold`: thresholds for counterfactual repair.
- `--bge-model-path`: local BGE-M3 path. Default: `REAL/model/bge_m3`. You can download the model from [HuggingFace](https://huggingface.co/BAAI/bge-m3) and place it in this directory.


## ⚡ Evaluation on Datasets

### LoCoMo

```bash
bash ./evaluation/locomo/scripts/evaluate_deepseek.sh # DeepSeek evaluation script
```