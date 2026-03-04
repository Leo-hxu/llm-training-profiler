#!/bin/bash

#SBATCH --job-name=single-accelerate      # Job name
#SBATCH --nodes=1                         # Request 1 node
#SBATCH --ntasks-per-node=1               # 1 task on that node
#SBATCH --cpus-per-task=4                 # CPU cores for that task
#SBATCH --gres=gpu:4                      # GPUs on this node
#SBATCH --mem=16GB                        # RAM
#SBATCH --time=00:05:00                   # Max runtime
#SBATCH --account=pr_372_general          # Slurm account

set -euo pipefail
mkdir -p logs
module purge

echo "[JOB] ===== SLURM INFO ====="
echo "[JOB] Hostname:            $(hostname)"
echo "[JOB] SLURM_JOB_ID:        $SLURM_JOB_ID"
echo "[JOB] CUDA_VISIBLE_DEVICES:$CUDA_VISIBLE_DEVICES"

echo "[JOB] ===== ENV SETUP ====="
echo "[JOB] Sourcing /home/my3188/env/env.sh ..."
source /home/my3188/env/env.sh
echo "[JOB] after source:"
echo "[JOB] which python:        $(which python)"
echo "[JOB] which accelerate:    $(which accelerate)"

echo "[JOB] ===== GPU INFO ====="
nvidia-smi

echo "[JOB] ===== RUN TRAINING ====="
python pybench/test-accelerate.py

echo "[JOB] done."
echo "[JOB] Finished job $SLURM_JOB_ID on $(hostname)"