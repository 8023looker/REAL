"""
Counterfactual Inference
"""

import json
from typing import Dict, List, Tuple, Optional, Set
from dataclasses import dataclass, field
from enum import Enum
import numpy as np
from memory_construction import (
    MemoryGraph, ExplorationIntent, MemoryEdge, TemporalInterval
)
from semantic_evaluator import *
from api_tools import *


class CounterfactualInference:
    """Handles counterfactual inference for failed retrievals"""
    
    INFERENCE_RULES = {
        "symmetry": {"premise": "likes(A,B)", "conclusion": "interested_in(A,B)"},
        "hyponymy": {"premise": "subClassOf(A,B) ∧ likes(C,A)", "conclusion": "likes(C,B)"},
        "temporal_succession": {"premise": "after(A,B) ∧ happened(B)", "conclusion": "¬happened(A)"},
        "causality": {"premise": "causes(A,B) ∧ true(A)", "conclusion": "true(B)"},
        "co_occurrence": {"premise": "co_occurs(A,B) ∧ mentions(C,A)", "conclusion": "may_mention(C,B)"}
    }
    
    def __init__(self, memory_graph: MemoryGraph):
        self.graph = memory_graph
    
    def infer_alternative_paths(self, current_path: TraversalPath, 
                            query: str,
                            intent: ExplorationIntent,
                            max_inferences: int = 5) -> List[TraversalPath]:
        """
        Generate alternative traversal hypotheses through counterfactual inference.
        
        Args:
            current_path: Current failed path
            query: User query
            intent: Exploration intent
            max_inferences: Max number of inferred paths
            
        Returns:
            List of alternative paths
        """
        inferred_paths = []
        current_entity = current_path.entities[-1] if current_path.entities else None
        
        if not current_entity:
            return []
        
        # Apply each inference rule
        for rule_name, rule_def in self.INFERENCE_RULES.items():
            inferred_neighbors = self._apply_rule(current_entity, rule_name)
            
            for neighbor, confidence in inferred_neighbors:
                if len(inferred_paths) >= max_inferences:
                    break
                
                # Create new path
                new_path = current_path.copy()
                new_path.append(neighbor, intent, relation=f"inferred_{rule_name}")
                new_path.scores["confidence_reduction"] = confidence
                
                inferred_paths.append(new_path)
        
        return inferred_paths
    
    def _apply_rule(self, entity: str, rule_name: str) -> List[Tuple[str, float]]:
        """Apply a specific inference rule to find neighbors"""
        neighbors = []
        
        # Get direct neighbors
        direct_neighbors = self.graph.get_neighbors(entity)
        
        if rule_name == "symmetry":
            # If A likes B, then A is interested in B
            for relation, target, conf, edge in direct_neighbors:
                if "like" in relation.lower():
                    neighbors.append((target, conf * 0.8))  # Confidence reduction
        
        elif rule_name == "hyponymy":
            # If C likes A and A is subclass of B, then C might like B
            for relation, target, conf, edge in direct_neighbors:
                # Look for related concepts
                related = self.graph.get_neighbors(target)
                for rel2, target2, conf2, edge2 in related:
                    if "subclass" in rel2.lower() or "type" in rel2.lower():
                        neighbors.append((target2, conf * conf2 * 0.7))
        
        elif rule_name == "temporal_succession":
            # If B happened and A comes after B, then A is in future
            for relation, target, conf, edge in direct_neighbors:
                if any(word in relation.lower() for word in ["after", "follows"]):
                    neighbors.append((target, conf * 0.9))
        
        elif rule_name == "causality":
            # If A causes B and A is true, then B is likely true
            for relation, target, conf, edge in direct_neighbors:
                if "cause" in relation.lower() or "lead" in relation.lower():
                    neighbors.append((target, conf * 0.85))
        
        elif rule_name == "co_occurrence":
            # If A and B co-occur and we mention A, we might mention B
            for relation, target, conf, edge in direct_neighbors:
                if "occur" in relation.lower() or "co" in relation.lower():
                    neighbors.append((target, conf * 0.75))
        
        return neighbors