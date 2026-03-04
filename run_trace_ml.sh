#!/bin/bash
set -e

# Load the virtual environment we created
source /scratch/hx2493/project/llm_example_run/.venv_trace_ml/bin/activate

echo "====================================="
echo "1. Preprocessing Trace Data"
echo "====================================="
python trace_ml/preprocess_traces.py \
    --traces-dir traces \
    --output-dir trace_ml/data \
    --window-size 256 \
    --stride 128 \
    --min-timesteps 512 \
    --norm zscore

echo ""
echo "====================================="
echo "2. Training Classification Model"
echo "====================================="
# Use CUDA if available, otherwise CPU
python trace_ml/train_classifier.py \
    --dataset trace_ml/data/trace_dataset.npz \
    --metadata trace_ml/data/metadata.json \
    --output-dir trace_ml/ckpts \
    --epochs 40 \
    --batch-size 128 \
    --lr 0.001

echo ""
echo "====================================="
echo "3. Evaluating & Plotting"
echo "====================================="
# Predict on test split and draw confusion matrices & t-SNE/PCA
python trace_ml/evaluate_and_plot.py \
    --dataset trace_ml/data/trace_dataset.npz \
    --metadata trace_ml/data/metadata.json \
    --checkpoint trace_ml/ckpts/best.pt \
    --output-dir trace_ml/plots \
    --split test

echo ""
echo "Done! Check trace_ml/plots/ for visualization results."
