#!/bin/bash

#SBATCH --job-name=accelerate-single      # Job name
#SBATCH --nodes=1                         # Request 1 node
#SBATCH --ntasks-per-node=1               # 1 task on that node
#SBATCH --cpus-per-task=4                 # CPU cores for that task
#SBATCH --gres=gpu:4                      # GPUs on this node
#SBATCH --mem=16GB                        # RAM
#SBATCH --time=00:05:00                   # Max runtime
#SBATCH --account=pr_372_general          # Slurm account

set -euo pipefail
module purge

echo "[JOB] ===== SLURM INFO ====="
echo "[JOB] Hostname:                    $(hostname)"
echo "[JOB] SLURM_JOB_ID:                $SLURM_JOB_ID"
echo "[JOB] SLURM_NODELIST:              $SLURM_NODELIST"
echo "[JOB] SLURM_NNODES:                $SLURM_NNODES"
echo "[JOB] SLURM_NTASKS:                $SLURM_NTASKS"
echo "[JOB] CUDA_VISIBLE_DEVICES (head): $CUDA_VISIBLE_DEVICES"
echo "[JOB] GPU model:                   $(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)"

echo "[JOB] ===== ENV SETUP ====="
source /home/my3188/env/env.sh
echo "[JOB] which python:                $(which python)"
echo "[JOB] which accelerate:            $(which accelerate)"

echo "[JOB] ===== DIST INFO ====="
NUM_PROCS_PER_NODE=${SLURM_GPUS_ON_NODE:-$(nvidia-smi -L | wc -l)}   # processes per node (≈ GPUs per node)
NODE_RANK=${SLURM_PROCID:-0}                                         # node index; default 0 if not set (single-node case)
MASTER_ADDR=$(scontrol show hostnames "$SLURM_NODELIST" | head -n 1)
MASTER_PORT=29500                                                    # fixed port for rendezvous
WORLD_SIZE=$(( SLURM_NNODES * NUM_PROCS_PER_NODE ))                  # total global processes
echo "[JOB] NODE_RANK:                   $NODE_RANK"
echo "[JOB] NUM_PROCS_PER_NODE:          $NUM_PROCS_PER_NODE"
echo "[JOB] MASTER_ADDR:                 $MASTER_ADDR"
echo "[JOB] MASTER_PORT:                 $MASTER_PORT"
echo "[JOB] WORLD_SIZE:                  $WORLD_SIZE"

echo "[JOB] ===== RUN TRAINING ====="
accelerate launch \
  --num_machines=$SLURM_NNODES \
  --num_processes=$NUM_PROCS_PER_NODE \
  --machine_rank=$NODE_RANK \
  --main_process_ip=$MASTER_ADDR \
  --main_process_port=$MASTER_PORT \
  --mixed_precision=bf16 \
  --dynamo_backend=no \
  pybench/test_accelerate.py

echo "[JOB] done."
echo "[JOB] Finished job $SLURM_JOB_ID on $(hostname)"