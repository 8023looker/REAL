#!/bin/bash
# Integration script for LoCoMo Knowledge Graph-based Inference

set -e

# Configuration
OUTPUT_DIR=${1:-"kg_inference_results"}
BEAM_WIDTH=${2:-3}
MAX_DEPTH=${3:-5}
DATA_FILE="data/locomo10.json"

echo "=========================================="
echo "LoCoMo Knowledge Graph Inference"
echo "=========================================="
echo ""
echo "Configuration:"
echo "  Output Directory: $OUTPUT_DIR"
echo "  Beam Width: $BEAM_WIDTH"
echo "  Max Depth: $MAX_DEPTH"
echo "  Data File: $DATA_FILE"
echo ""

# Create output directory
mkdir -p "$OUTPUT_DIR"

# Run inference
echo "Starting inference pipeline..."
echo ""

python3 inference_kg.py \
    --data-file "$DATA_FILE" \
    --output-dir "$OUTPUT_DIR" \
    --beam-width "$BEAM_WIDTH" \
    --max-depth "$MAX_DEPTH" \
    --export-graph

echo ""
echo "=========================================="
echo "Results saved to: $OUTPUT_DIR"
echo "=========================================="
