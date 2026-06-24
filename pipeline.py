from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict

from .memory_construction import MemoryConstructor, MemoryGraph
from .memory_retrieval import MemoryRetriever


class RealPipeline:
    def __init__(
        self,
        strict_deepseek: bool = False,
        bge_model_path: str = "REAL/model/bge_m3",
        strict_bge: bool = False,
        use_llm: bool = True,
        use_llm_scoring: bool = True,
        strict_llm_scoring: bool = False,
    ) -> None:
        self.constructor = MemoryConstructor(strict_deepseek=strict_deepseek)
        self.bge_model_path = bge_model_path
        self.strict_bge = strict_bge
        self.strict_deepseek = strict_deepseek
        self.use_llm = use_llm
        self.use_llm_scoring = use_llm_scoring
        self.strict_llm_scoring = strict_llm_scoring

    def build_memory(self, conversation: Dict | list) -> MemoryGraph:
        return self.constructor.process_conversation(conversation, use_llm=self.use_llm)

    def retrieve(self, graph: MemoryGraph, query: str, **kwargs) -> Dict:
        return MemoryRetriever(
            graph,
            bge_model_path=self.bge_model_path,
            strict_bge=self.strict_bge,
            strict_deepseek=self.strict_deepseek,
            use_llm_scoring=self.use_llm_scoring,
            strict_llm_scoring=self.strict_llm_scoring,
        ).retrieve(query, **kwargs)

    def run(self, conversation: Dict | list, query: str, **kwargs) -> Dict:
        graph = self.build_memory(conversation)
        result = self.retrieve(graph, query, **kwargs)
        result["memory_graph"] = graph.to_dict()
        return result


def main() -> None:
    parser = argparse.ArgumentParser(description="REAL memory construction and retrieval pipeline")
    sub = parser.add_subparsers(dest="command", required=True)

    demo = sub.add_parser("demo", help="Run the bundled end-to-end example")
    add_runtime_args(demo, include_query=True)

    build = sub.add_parser("build", help="Build a memory graph from conversation JSON")
    build.add_argument("--input", required=True)
    build.add_argument("--graph", default="REAL/outputs/memory_graph.json")
    add_runtime_args(build, retrieval_args=False)

    retrieve = sub.add_parser("retrieve", help="Retrieve a compact evidence subgraph from an existing graph")
    retrieve.add_argument("--graph", required=True)
    retrieve.add_argument("--query", required=True)
    retrieve.add_argument("--output", default="REAL/outputs/retrieval.json")
    add_runtime_args(retrieve)

    run = sub.add_parser("run", help="Build memory and retrieve evidence in one command")
    run.add_argument("--input", required=True)
    run.add_argument("--query", required=True)
    run.add_argument("--graph", default="REAL/outputs/memory_graph.json")
    run.add_argument("--output", default="REAL/outputs/result.json")
    add_runtime_args(run)

    args = parser.parse_args()
    pipeline = RealPipeline(
        strict_deepseek=getattr(args, "strict_deepseek", False),
        bge_model_path=getattr(args, "bge_model_path", "REAL/model/bge_m3"),
        strict_bge=getattr(args, "strict_bge", False),
        use_llm=not getattr(args, "no_llm", False),
        use_llm_scoring=not getattr(args, "no_llm_scoring", False),
        strict_llm_scoring=getattr(args, "strict_llm_scoring", False),
    )

    if args.command == "demo":
        conversation = read_json("REAL/examples/sample_conversation.json")
        query = args.query or "Why did the user switch from red shoes to blue shoes?"
        result = pipeline.run(conversation, query, **retrieval_kwargs(args))
        write_json("REAL/outputs/demo_result.json", result)
        print_result(result, "REAL/outputs/demo_result.json")
    elif args.command == "build":
        graph = pipeline.build_memory(read_json(args.input))
        graph.save(args.graph)
        print(f"Saved graph with {len(graph.entities)} entities and {len(graph.edges)} edges to {args.graph}")
    elif args.command == "retrieve":
        graph = MemoryGraph.load(args.graph)
        result = pipeline.retrieve(graph, args.query, **retrieval_kwargs(args))
        write_json(args.output, result)
        print_result(result, args.output)
    elif args.command == "run":
        graph = pipeline.build_memory(read_json(args.input))
        graph.save(args.graph)
        result = pipeline.retrieve(graph, args.query, **retrieval_kwargs(args))
        write_json(args.output, result)
        print_result(result, args.output)


def add_runtime_args(parser: argparse.ArgumentParser, include_query: bool = False, retrieval_args: bool = True) -> None:
    if include_query:
        parser.add_argument("--query", default=None)
    parser.add_argument("--strict-deepseek", action="store_true")
    parser.add_argument("--no-llm", action="store_true", help="Use the rule-based fact extractor instead of llm")
    if retrieval_args:
        parser.add_argument("--beam-width", type=int, default=3)
        parser.add_argument("--max-depth", type=int, default=3)
        parser.add_argument("--top-m", type=int, default=5)
        parser.add_argument("--stable-threshold", type=float, default=0.8)
        parser.add_argument("--relevance-threshold", type=float, default=0.08)
        parser.add_argument("--coherence-threshold", type=float, default=0.5)
        parser.add_argument("--bge-model-path", default="REAL/model/bge_m3")
        parser.add_argument("--strict-bge", action="store_true")
        parser.add_argument("--no-llm-scoring", action="store_true", help="Use heuristic S_LC/S_AS instead of llm scoring")
        parser.add_argument("--strict-llm-scoring", action="store_true", help="Raise if llm S_LC/S_AS scoring fails")


def retrieval_kwargs(args: argparse.Namespace) -> Dict:
    return {
        "beam_width": getattr(args, "beam_width", 3),
        "max_depth": getattr(args, "max_depth", 3),
        "top_m": getattr(args, "top_m", 5),
        "stable_threshold": getattr(args, "stable_threshold", 0.8),
        "relevance_threshold": getattr(args, "relevance_threshold", 0.08),
        "coherence_threshold": getattr(args, "coherence_threshold", 0.5),
    }


def read_json(path: str) -> Dict | list:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: str, data: Dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)


def print_result(result: Dict, output_path: str) -> None:
    print("=== Compact Evidence Subgraph ===")
    print(result.get("compact_subgraph") or "No evidence found.")
    print(f"\nSaved full JSON result to {output_path}")


if __name__ == "__main__":
    main()
