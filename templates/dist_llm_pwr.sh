#!/bin/bash
#SBATCH --job-name=dist_llm_pwr               # Job name
#SBATCH --nodes=1                             # How many nodes
#SBATCH --ntasks-per-node=1                   # One launcher task per node
#SBATCH --gres=gpu:4                          # GPUs per node
#SBATCH --cpus-per-task=16                    # CPU cores for dataloading etc.
#SBATCH --mem=64GB                            # Memory per node
#SBATCH --time=00:20:00                       # Walltime
#SBATCH --output=logs/%x-%j.out               # STDOUT log
#SBATCH --error=logs/%x-%j.err                # STDERR log

# ============================================================
# Safety: exit on error, unset var, or pipe failure
# ============================================================
set -euo pipefail
module purge
source ~/env/env.sh

# ============================================================
# User-tunable run config (can override via sbatch --export)
# ============================================================

BATCH_SIZE="${BATCH_SIZE:-1}"          # per-rank microbatch
ACCUM_STEPS="${ACCUM_STEPS:-4}"        # gradient accumulation steps
SEQ_LEN="${SEQ_LEN:-512}"              # sequence length
TOTAL_STEPS="${TOTAL_STEPS:-200}"      # total optimizer steps
LR="${LR:-2e-4}"                       # base LR
WARMUP_STEPS="${WARMUP_STEPS:-5}"      # warmup steps
PRINT_EVERY="${PRINT_EVERY:-10}"       # training log interval
DATASET_SIZE="${DATASET_SIZE:-128}"    # how many rows to sample
PIN_MEMORY="${PIN_MEMORY:-1}"          # 1 -> pass --pin_memory
SLEEP_EVERY="${SLEEP_EVERY:-0}"        # inject idle every N steps (0 = off)
SLEEP_SEC="${SLEEP_SEC:-0.0}"          # idle duration

MIXED_PRECISION="${MIXED_PRECISION}"   # accelerate --mixed_precision
DYNAMO_BACKEND="${DYNAMO_BACKEND}"     # accelerate --dynamo_backend

# Force port if cluster blocks random ports
MASTER_PORT="${MASTER_PORT:-29500}"

# ============================================================
# Prep log dir
# ============================================================
mkdir -p logs
JOB_BASENAME="${SLURM_JOB_NAME}-${SLURM_JOB_ID}"
LOG_DIR="logs/${JOB_BASENAME}"
mkdir -p  "${LOG_DIR}"

POWER_LOG="${LOG_DIR}/power_trace.csv"
TRAIN_LOG="${LOG_DIR}/train_runtime.log"

# ============================ Runtime config ============================
echo "[CFG]  ===== Runtime config ====="
printf "%-20s = %s\n" "MODEL_NAME"         "${MODEL_NAME}"
printf "%-20s = %s\n" "METHOD"             "${METHOD}"
printf "%-20s = %s\n" "SYNC_MODE"          "${SYNC_MODE}"
printf "%-20s = %s\n" "SEQ_LEN"            "${SEQ_LEN}"
printf "%-20s = %s\n" "BATCH_SIZE"         "${BATCH_SIZE}"
printf "%-20s = %s\n" "ACCUM_STEPS"        "${ACCUM_STEPS}"
printf "%-20s = %s\n" "TOTAL_STEPS"        "${TOTAL_STEPS}"
printf "%-20s = %s\n" "LR"                 "${LR}"
printf "%-20s = %s\n" "WARMUP_STEPS"       "${WARMUP_STEPS}"
printf "%-20s = %s\n" "PRINT_EVERY"        "${PRINT_EVERY}"
printf "%-20s = %s\n" "DATASET_SIZE"       "${DATASET_SIZE}"
printf "%-20s = %s\n" "PIN_MEMORY"         "${PIN_MEMORY}"
printf "%-20s = %s\n" "SLEEP_EVERY"        "${SLEEP_EVERY}"
printf "%-20s = %s\n" "SLEEP_SEC"          "${SLEEP_SEC}"
printf "%-20s = %s\n" "MIXED_PRECISION"    "${MIXED_PRECISION}"
printf "%-20s = %s\n" "DYNAMO_BACKEND"     "${DYNAMO_BACKEND}"
echo

# ============================== SLURM env ===============================
echo "[SLURM] ===== SLURM env ====="
printf "%-20s = %s\n" "HOSTNAME"           "$(hostname)"
printf "%-20s = %s\n" "SLURM_JOB_ID"       "${SLURM_JOB_ID}"
printf "%-20s = %s\n" "NODELIST"           "${SLURM_NODELIST}"
printf "%-20s = %s\n" "NNODES"             "${SLURM_NNODES}"
printf "%-20s = %s\n" "NTASKS"             "${SLURM_NTASKS}"
printf "%-20s = %s\n" "CPUS_PER_TASK"      "${SLURM_CPUS_PER_TASK}"
printf "%-20s = %s\n" "GPUS_ON_NODE"       "${SLURM_GPUS_ON_NODE:-N/A}"
printf "%-20s = %s\n" "CUDA_VISIBLE_DEV"   "${CUDA_VISIBLE_DEVICES:-N/A}"
echo

# ========================= Compute distributed ==========================
PARALLEL_MODE="${PARALLEL_MODE:-tp}"
TP_SIZE=${TP_SIZE:-1}
GPUS_ON_NODE=${SLURM_GPUS_ON_NODE:-$(nvidia-smi -L 2>/dev/null | wc -l)}

if [[ "${PARALLEL_MODE}" == "tp" ]]; then
  # --- Tensor Parallel (single process, multi-GPU within the process)
  NUM_PROCS_PER_NODE=1
  export CUDA_VISIBLE_DEVICES=$(seq 0 $((GPUS_ON_NODE-1)) | paste -sd, -)
  export HF_TP_MODE=1                 # hint for your Python to use device_map="auto"
  echo "[DIST] Using TP mode: 1 process, CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
else
  # --- Data Parallel (one process per GPU)
  NUM_PROCS_PER_NODE=${GPUS_ON_NODE}
  # In DP, each process should only see its own GPU; accelerate sets LOCAL_RANK
  # so your Python should map to that single device (see snippet below).
  unset HF_TP_MODE
  echo "[DIST] Using DP mode: ${NUM_PROCS_PER_NODE} processes per node"
fi

NODE_RANK=${SLURM_PROCID:-0}                    # global node index in the job
MASTER_ADDR=$(scontrol show hostnames "$SLURM_NODELIST" 2>/dev/null | head -n1)
WORLD_SIZE=$(( SLURM_NNODES * NUM_PROCS_PER_NODE ))   # total processes

printf "%-20s = %s\n" "PARALLEL_MODE"      "${PARALLEL_MODE}"
printf "%-20s = %s\n" "NUM_PROCS_PER_NODE" "${NUM_PROCS_PER_NODE}"
printf "%-20s = %s\n" "WORLD_SIZE"         "${WORLD_SIZE}"
printf "%-20s = %s\n" "MASTER_ADDR"        "${MASTER_ADDR}"
printf "%-20s = %s\n" "MASTER_PORT"        "${MASTER_PORT}"
printf "%-20s = %s\n" "NODE_RANK"          "${NODE_RANK}"
echo

# Brief HW snapshot
echo "[HW]   ===== Hardware ====="
set +e
num_gpus=$(timeout 2s nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | wc -l)
gpu_name=$(timeout 2s nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n1)
mem_mib=$(timeout 2s nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -n1 | awk '{printf "%d", ($1==""?0:$1)}')
set -e

mem_gib=$((mem_mib / 1000))

printf "%-20s = %s\n" "NUM_GPUS"          "${num_gpus:-0}"
printf "%-20s = %s\n" "GPU_NAME"          "${gpu_name:-Unknown}"
printf "%-20s = %s\n" "GPU_MEM"           "${mem_gib:-0} GiB"
echo

echo "[JOB] ===== CPU ====="
cpu_model=$(lscpu | grep "Model name" | sed 's/Model name:[ \t]*//')
cpu_sockets=$(lscpu | grep "Socket(s):" | awk '{print $2}')
cpu_threads=$(lscpu | grep "^CPU(s):" | awk '{print $2}')
numa_nodes=$(lscpu | grep "NUMA node(s):" | awk '{print $3}')

printf "%-20s = %s\n" "CPU_MODEL"         "${cpu_model}"
printf "%-20s = %s\n" "CPU_SOCKETS"       "${cpu_sockets}"
printf "%-20s = %s\n" "CPU_THREADS"       "${cpu_threads}"
printf "%-20s = %s\n" "NUMA_NODES"        "${numa_nodes}"
echo

echo "[MEM]  ===== Memory ====="
total_mem=$(free -h | awk '/^Mem:/{print $2}')
used_mem=$(free -h | awk '/^Mem:/{print $3}')
printf "%-20s = %s\n" "MEM_TOTAL"         "${total_mem}"
printf "%-20s = %s\n" "MEM_USED"          "${used_mem}"
echo

# ============================================================
# Start power logger in background
# - Sample GPU power every 100 ms
# - Slurm walltime will terminate everything automatically
# ============================================================
echo "[JOB] start nvidia-smi power logging..."
nvidia-smi \
  --query-gpu=timestamp,index,power.draw,clocks.sm,utilization.gpu,utilization.memory \
  --format=csv -lms 100 > "${POWER_LOG}" &
echo ""

# ============================================================
# Build optional flags for training script
# ============================================================
# Build extra flags for python based on PIN_MEMORY
PIN_FLAG=""
if [[ "$PIN_MEMORY" == "1" ]]; then
    PIN_FLAG="--pin_memory"
fi

# ============================================================
# Build accelerate args (support WORLD_SIZE=1 or >1)
# ============================================================
ACC_ARGS=()

if [[ "${WORLD_SIZE}" -eq 1 ]]; then
  # Single-process run: let Accelerate handle defaults.
  ACC_ARGS+=( --num_processes=1 )
else
  # Multi-process distributed run.
  ACC_ARGS+=(
    --num_machines="${SLURM_NNODES}"
    --num_processes="${NUM_PROCS_PER_NODE}"
    --machine_rank="${NODE_RANK}"
    --main_process_ip="${MASTER_ADDR}"
    --main_process_port="${MASTER_PORT}"
  )
fi

# ============================================================
# Launch distributed training via accelerate
# - tee stdout/stderr into TRAIN_LOG
# ============================================================
echo "[JOB] ===== RUN TRAINING ====="
accelerate launch \
  "${ACC_ARGS[@]}" \
  --mixed_precision="${MIXED_PRECISION}" \
  --dynamo_backend="${DYNAMO_BACKEND}" \
  pybench/dist_llm_train.py \
    --model        "${MODEL_NAME}" \
    --method       "${METHOD}" \
    --sync_mode    "${SYNC_MODE}" \
    --seq_len      "${SEQ_LEN}" \
    --batch_size   "${BATCH_SIZE}" \
    --accum_steps  "${ACCUM_STEPS}" \
    --dataset_size "${DATASET_SIZE}" \
    --total_steps  "${TOTAL_STEPS}" \
    --print_every  "${PRINT_EVERY}" \
    --lr           "${LR}" \
    --warmup_steps "${WARMUP_STEPS}" \
    --sleep_every  "${SLEEP_EVERY}" \
    --sleep_sec    "${SLEEP_SEC}" \
    ${PIN_FLAG} \
    2>&1 | tee -a "${TRAIN_LOG}"

# ============================================================
# Final message
# ============================================================
echo "[JOB] DONE at $(date)"
echo "[JOB] Slurm STDOUT:  logs/${JOB_BASENAME}.out"
echo "[JOB] Slurm STDERR:  logs/${JOB_BASENAME}.err"
