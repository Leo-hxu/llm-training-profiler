#!/bin/bash
#SBATCH --job-name=llm_gpwr_monitor
#SBATCH --gres=gpu:A100:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=80G
#SBATCH --time=00:15:00
#SBATCH --account=pr_372_general
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=mingyuan.yan0@gmail.com

# Safety flags
set -euo pipefail

# User-configurable run params
MODEL_NAME="$MODEL_NAME"          # HF model id
METHOD="$METHOD"                  # full | lora | qlora
TIMEOUT_SEC="$TIMEOUT_SEC"        # how long to log power
BATCH_SIZE="$BATCH_SIZE"          # microbatch size per forward/backward per GPU
ACCUM_STEPS="$ACCUM_STEPS"        # gradient accumulation steps
SEQ_LEN="$SEQ_LEN"                # tokens per sample (pad/truncate to this)
TOTAL_STEPS="$TOTAL_STEPS"        # big number; job stops via timeout, not by finishing steps
LR="$LR"                          # base learning rate
WARMUP_STEPS="$WARMUP_STEPS"      # LR warmup steps

echo "====================================================="
echo " Run params:"
echo "   MODEL_NAME   = $MODEL_NAME"
echo "   METHOD       = $METHOD"
echo "   TIMEOUT_SEC  = $TIMEOUT_SEC"
echo "   BATCH_SIZE   = $BATCH_SIZE"
echo "   ACCUM_STEPS  = $ACCUM_STEPS"
echo "   SEQ_LEN      = $SEQ_LEN"
echo "   TOTAL_STEPS  = $TOTAL_STEPS"
echo "   LR           = $LR"
echo "   WARMUP_STEPS = $WARMUP_STEPS"
echo "====================================================="

# Basic setup
module purge
mkdir -p logs

JOB_BASENAME="${SLURM_JOB_NAME}-${SLURM_JOB_ID}"
LOG_DIR="logs/${JOB_BASENAME}"
mkdir -p "$LOG_DIR"
LOGFILE="${LOG_DIR}/power_trace.csv"

echo "===================== SYSTEM INFO ====================="
echo " Job Name        : $SLURM_JOB_NAME"
echo " Job ID          : $SLURM_JOB_ID"
echo " Node Name       : $SLURMD_NODENAME"
echo " Partition       : ${SLURM_JOB_PARTITION:-N/A}"
echo " GPUs requested  : ${SLURM_GPUS_PER_TASK:-N/A}"
echo " CPUs per task   : ${SLURM_CPUS_PER_TASK:-N/A}"
echo " Mem requested   : ${SLURM_MEM_PER_NODE:-N/A} MB"
echo " Time limit req  : ${SLURM_TIMELIMIT:-N/A} minutes"
echo " Submit dir      : ${SLURM_SUBMIT_DIR:-$PWD}"
echo " Log dir         : $LOG_DIR"
echo " Power log file  : $LOGFILE"
echo "====================================================="

echo "---------- Partition detailed config ----------"
if [ -n "${SLURM_JOB_PARTITION:-}" ]; then
    scontrol show partition "$SLURM_JOB_PARTITION"
else
    echo "No SLURM_JOB_PARTITION found."
fi
echo "------------------------------------------------"
echo "---------------- GPU Info ----------------------"
nvidia-smi --query-gpu=name,index,memory.total,driver_version \
           --format=csv,noheader
echo "------------------------------------------------"
echo "---------------- CPU Info ----------------------"
lscpu | egrep "Model name|Socket|Thread|NUMA|CPU\(s\)"
echo "------------------------------------------------"
echo "---------------- Mem Info ----------------------"
free -h
echo "------------------------------------------------"
echo " Python on host (may differ in container):"
which python || true
python --version || true
echo "====================================================="

# ======================================================
# Run your workload inside Singularity container
# This is what actually drives GPU load
# ======================================================
if [ -e /dev/nvidia0 ]; then nv="--nv"; fi
singularity exec --nv \
    --overlay /scratch/my3188/llm_example/my_pytorch.ext3:ro \
    /scratch/work/public/singularity/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif \
    /bin/bash /scratch/my3188/llm_example/templates/run_inside_container.sh \
        --logdir        "$LOG_DIR" \
        --model         "$MODEL_NAME" \
        --method        "$METHOD" \
        --timeout-sec   "$TIMEOUT_SEC" \
        --batch-size    "$BATCH_SIZE" \
        --accum-steps   "$ACCUM_STEPS" \
        --seq-len       "$SEQ_LEN" \
        --total-steps   "$TOTAL_STEPS" \
        --lr            "$LR" \
        --warmup-steps  "$WARMUP_STEPS"

echo "====================================================="
echo " Finished at $(date)"
echo " Logs are under: $LOG_DIR"
echo " Slurm stdout: logs/${JOB_BASENAME}.out"
echo " Slurm stderr: logs/${JOB_BASENAME}.err"
echo "====================================================="

