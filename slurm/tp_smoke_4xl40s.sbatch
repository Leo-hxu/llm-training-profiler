#!/bin/bash
#SBATCH -J tp_smoke_4xl40s
#SBATCH -p l40s_public
#SBATCH -t 00:12:00
#SBATCH -c 4
#SBATCH --mem=64G
#SBATCH --gres=gpu:l40s:4
#SBATCH --account=torch_pr_119_tandon_priority
#SBATCH -o logs_train/tp_smoke_4xl40s_%j.out
#SBATCH -e logs_train/tp_smoke_4xl40s_%j.err

set -euo pipefail

cd /scratch/hx2493/project/llm_example_run
mkdir -p logs_train

source /scratch/hx2493/conda/miniforge3/bin/activate
conda activate llm_env

export HF_HOME=/scratch/hx2493/hf_cache
export TRANSFORMERS_CACHE=/scratch/hx2493/hf_cache
export TMPDIR=/scratch/hx2493/tmp
export TRITON_CACHE_DIR=/scratch/hx2493/tmp/triton
export TORCH_EXTENSIONS_DIR=/scratch/hx2493/tmp/torch_ext
mkdir -p "$HF_HOME" "$TMPDIR" "$TRITON_CACHE_DIR" "$TORCH_EXTENSIONS_DIR"

export MASTER_PORT=$((12000 + SLURM_JOB_ID % 10000))

echo "[TP_SMOKE] starting deepspeed test"
deepspeed --num_gpus=4 pybench/tp_smoke_deepspeed.py

echo "[TP_SMOKE] done"
