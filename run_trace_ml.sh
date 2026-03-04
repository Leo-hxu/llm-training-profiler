#!/bin/bash
set -e

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Load the repo-local virtual environment (not committed to git)
VENV_ACTIVATE="${REPO_ROOT}/.venv_trace_ml/bin/activate"
if [[ ! -f "${VENV_ACTIVATE}" ]]; then
    echo "[ERROR] Missing virtual environment: ${VENV_ACTIVATE}" 1>&2
    echo "Create it with:" 1>&2
    echo "  python3 -m venv .venv_trace_ml" 1>&2
    echo "  source .venv_trace_ml/bin/activate" 1>&2
    echo "  pip install -U pip" 1>&2
    echo "  pip install numpy torch matplotlib scikit-learn" 1>&2
    exit 1
fi

source "${VENV_ACTIVATE}"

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
