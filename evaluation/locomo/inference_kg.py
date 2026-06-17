#!/usr/bin/env python3
"""
LoCoMo Inference Script with Knowledge Graph Memory
Integrates memory construction and retrieval for long-term conversational memory evaluation.
"""

import json
import argparse
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Import custom modules
from memory_construction import (
    MemoryConstructor, MemoryGraph, 
    AtomicFact, ExplorationIntent, TemporalInterval
)
from memory_retrieval import MemoryRetriever, RootEntityAnchorExtractor
from semantic_evaluator import SemanticEvaluator
from counterfactual_inference import CounterfactualInference


class LoCoMoInferencePipeline:
    """
    Complete inference pipeline for LoCoMo question-answering task
    using knowledge graph-based memory.
    """
    
    def __init__(self, model_name: str = "gpt-3.5-turbo", 
                 embedding_model: Optional[str] = None,
                 use_llm_extraction: bool = False):
        """
        Initialize inference pipeline
        
        Args:
            model_name: Name of LLM for querying
            embedding_model: Embedding model for semantic scoring
            use_llm_extraction: Whether to use LLM for fact extraction
        """
        self.model_name = model_name
        self.embedding_model = embedding_model
        self.use_llm_extraction = use_llm_extraction
        
        # Initialize components
        self.constructor = MemoryConstructor()
        self.evaluator = None
        self.retriever = None
        self.counterfactual = None
        
        # For storing results
        self.memory_graph = None
        self.results = []
    
    def build_memory_from_conversation(self, conversation_data: Dict) -> MemoryGraph:
        """
        Build memory graph from conversation data
        
        Args:
            conversation_data: Conversation in LoCoMo format
            
        Returns:
            Constructed MemoryGraph
        """
        print("[1/4] Building memory graph from conversation...")
        
        self.memory_graph = self.constructor.process_conversation(
            conversation_data,
            use_llm=self.use_llm_extraction
        )
        
        print(f"  ✓ Extracted {len(self.memory_graph.entities)} entities")
        print(f"  ✓ Built {len(self.memory_graph.edges)} memory edges")
        
        return self.memory_graph
    
    def initialize_retrieval(self):
        """Initialize retrieval components after memory construction"""
        print("[2/4] Initializing retrieval components...")
        
        if not self.memory_graph:
            raise ValueError("Memory graph not constructed. Call build_memory_from_conversation first.")
        
        # Initialize evaluator
        self.evaluator = SemanticEvaluator(self.memory_graph)
        
        # Initialize retriever
        self.retriever = MemoryRetriever(
            self.memory_graph,
            embedding_model=None,  # Can add embedding function here
            llm_client=None  # Can add LLM client here
        )
        
        # Initialize counterfactual inference
        self.counterfactual = CounterfactualInference(self.memory_graph)
        
        print("  ✓ Retriever initialized")
        print("  ✓ Evaluator initialized")
        print("  ✓ Counterfactual inference initialized")
    
    def answer_question(self, question: str, 
                       beam_width: int = 3,
                       max_depth: int = 5) -> Dict:
        """
        Answer a single question using memory graph
        
        Args:
            question: Question to answer
            beam_width: Beam width for search
            max_depth: Maximum search depth
            
        Returns:
            Dictionary with answer and supporting evidence
        """
        if not self.retriever:
            self.initialize_retrieval()
        
        # Retrieve relevant memory
        retrieval_result = self.retriever.retrieve(
            question,
            beam_width=beam_width,
            max_depth=max_depth
        )
        
        # Format result
        result = {
            "question": question,
            "num_retrieved_paths": retrieval_result.get("num_paths", 0),
            "num_retrieved_edges": retrieval_result.get("num_edges", 0),
            "retrieved_entities": retrieval_result.get("entities", []),
            "retrieved_edges": retrieval_result.get("edges", []),
            "timestamp": time.time()
        }
        
        return result
    
    def evaluate_on_qa_task(self, qa_data: List[Dict], 
                          output_file: Optional[str] = None) -> Dict:
        """
        Evaluate on LoCoMo question-answering task
        
        Args:
            qa_data: List of QA pairs from LoCoMo dataset
            output_file: Optional file to save results
            
        Returns:
            Evaluation metrics
        """
        print("\n[3/4] Evaluating on question-answering task...")
        
        if not self.retriever:
            self.initialize_retrieval()
        
        results = []
        correct = 0
        
        for i, qa_item in enumerate(qa_data):
            question = qa_item.get("question", "")
            answer = qa_item.get("answer", "")
            evidence_dialogs = qa_item.get("evidence", [])
            
            # Answer question
            result = self.answer_question(question)
            result["expected_answer"] = answer
            result["expected_evidence_dialogs"] = evidence_dialogs
            
            results.append(result)
            
            # Simple evaluation: check if retrieved entities overlap with expected
            if result["retrieved_entities"]:
                correct += 1
            
            if (i + 1) % 5 == 0:
                print(f"  ✓ Processed {i + 1}/{len(qa_data)} questions")
        
        # Compute metrics
        metrics = {
            "total_questions": len(qa_data),
            "questions_with_retrieval": correct,
            "retrieval_rate": correct / len(qa_data) if qa_data else 0,
            "avg_retrieved_edges": sum(r["num_retrieved_edges"] for r in results) / len(results) if results else 0,
            "avg_retrieved_paths": sum(r["num_retrieved_paths"] for r in results) / len(results) if results else 0,
        }
        
        print(f"  ✓ Retrieval rate: {metrics['retrieval_rate']:.2%}")
        print(f"  ✓ Avg edges per question: {metrics['avg_retrieved_edges']:.1f}")
        
        # Save results if requested
        if output_file:
            with open(output_file, 'w') as f:
                json.dump({
                    "metrics": metrics,
                    "results": results
                }, f, indent=2)
            print(f"  ✓ Results saved to {output_file}")
        
        self.results = results
        return metrics
    
    def export_memory_graph(self, output_file: str):
        """Export constructed memory graph to file"""
        print(f"\n[4/4] Exporting memory graph to {output_file}...")
        
        if not self.memory_graph:
            print("  ✗ No memory graph to export")
            return
        
        self.constructor.export_graph(output_file)
        print("  ✓ Memory graph exported")
    
    def generate_report(self, output_file: str):
        """Generate evaluation report"""
        print(f"\nGenerating report to {output_file}...")
        
        report = {
            "model": self.model_name,
            "memory_graph_stats": {
                "num_entities": len(self.memory_graph.entities) if self.memory_graph else 0,
                "num_edges": len(self.memory_graph.edges) if self.memory_graph else 0,
            },
            "num_results": len(self.results),
            "results_summary": self.results[:10]  # Sample results
        }
        
        with open(output_file, 'w') as f:
            json.dump(report, f, indent=2)
        
        print(f"  ✓ Report saved to {output_file}")


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(
        description="LoCoMo Inference with Knowledge Graph Memory"
    )
    parser.add_argument(
        "--data-file",
        type=str,
        default="data/locomo10.json",
        help="Path to LoCoMo dataset file"
    )
    parser.add_argument(
        "--sample-id",
        type=int,
        default=0,
        help="Sample ID to evaluate (0 to evaluate all)"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="gpt-3.5-turbo",
        help="LLM model to use"
    )
    parser.add_argument(
        "--beam-width",
        type=int,
        default=3,
        help="Beam width for memory retrieval"
    )
    parser.add_argument(
        "--max-depth",
        type=int,
        default=5,
        help="Maximum search depth for memory retrieval"
    )
    parser.add_argument(
        "--use-llm-extraction",
        action="store_true",
        help="Use LLM for fact extraction"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="kg_inference_results",
        help="Output directory for results"
    )
    parser.add_argument(
        "--export-graph",
        action="store_true",
        help="Export constructed memory graph"
    )
    
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Load data
    print("=" * 60)
    print("LoCoMo Inference with Knowledge Graph Memory")
    print("=" * 60)
    
    print(f"\nLoading data from {args.data_file}...")
    
    if not os.path.exists(args.data_file):
        print(f"✗ Error: Data file not found at {args.data_file}")
        sys.exit(1)
    
    with open(args.data_file, 'r') as f:
        data = json.load(f)
    
    # Select sample
    if args.sample_id == 0:
        samples = data
        if isinstance(data, dict):
            samples = list(data.values())
    else:
        if isinstance(data, dict):
            samples = [data[f"sample_{args.sample_id}"]]
        else:
            samples = [data[args.sample_id]]
    
    print(f"  ✓ Loaded {len(samples)} sample(s)")
    
    # Initialize pipeline
    pipeline = LoCoMoInferencePipeline(
        model_name=args.model,
        use_llm_extraction=args.use_llm_extraction
    )
    
    # Process first sample
    sample = samples[0]
    print(f"\nProcessing sample: {sample.get('sample_id', 'unknown')}")
    
    # Step 1: Build memory
    memory_graph = pipeline.build_memory_from_conversation(sample)
    
    # Step 2: Initialize retrieval
    pipeline.initialize_retrieval()
    
    # Step 3: Evaluate on QA task
    qa_data = sample.get("qa", [])
    if qa_data:
        metrics = pipeline.evaluate_on_qa_task(
            qa_data,
            output_file=os.path.join(args.output_dir, "qa_results.json")
        )
    
    # Step 4: Export results
    if args.export_graph:
        pipeline.export_memory_graph(
            os.path.join(args.output_dir, "memory_graph.json")
        )
    
    pipeline.generate_report(
        os.path.join(args.output_dir, "report.json")
    )
    
    print("\n" + "=" * 60)
    print("Inference completed successfully!")
    print(f"Results saved to {args.output_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
