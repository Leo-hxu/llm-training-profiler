#!/bin/bash

# Parse args from sbatch wrapper
LOG_DIR=""
MODEL_NAME=""
METHOD=""
TIMEOUT_SEC=""
BATCH_SIZE=""
ACCUM_STEPS=""
SEQ_LEN=""
TOTAL_STEPS=""
LR=""
WARMUP_STEPS=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --logdir)        LOG_DIR="$2"; shift 2;;
        --model)         MODEL_NAME="$2"; shift 2;;
        --method)        METHOD="$2"; shift 2;;
        --timeout-sec)   TIMEOUT_SEC="$2"; shift 2;;
        --batch-size)    BATCH_SIZE="$2"; shift 2;;
        --accum-steps)   ACCUM_STEPS="$2"; shift 2;;
        --seq-len)       SEQ_LEN="$2"; shift 2;;
        --total-steps)   TOTAL_STEPS="$2"; shift 2;;
        --lr)            LR="$2"; shift 2;;
        --warmup-steps)  WARMUP_STEPS="$2"; shift 2;;
        *)
            echo "[run_inside_container] Unknown arg: $1"
            exit 1;;
    esac
done
# Debug: print all raw arguments for inspection
echo "[DEBUG] Raw args passed to run_inside_container.sh:"
echo "$@"
# validation
if [[ -z "$LOG_DIR" || -z "$MODEL_NAME" || -z "$METHOD" || -z "$TIMEOUT_SEC" \
   || -z "$BATCH_SIZE" || -z "$ACCUM_STEPS" || -z "$SEQ_LEN" || -z "$TOTAL_STEPS" \
   || -z "$LR" || -z "$WARMUP_STEPS" ]]; then
    echo "[run_inside_container] Missing required args."
    exit 1
fi
# Record container runtime meta info
POWER_LOG="${LOG_DIR}/power_trace.csv"
META_FILE="${LOG_DIR}/container_meta.txt"
TRAIN_LOG="${LOG_DIR}/train_runtime.log"

# Activate container overlay env
source /ext3/env.sh

# Print all effective run config to meta file
{
    echo "================ CONTAINER RUNTIME META ================"
    echo "Timestamp        : $(date)"
    echo "Host Job ID      : ${SLURM_JOB_ID:-N/A}"
    echo "Node Name        : ${SLURMD_NODENAME:-N/A}"
    echo "Model            : ${MODEL_NAME}"
    echo "Method           : ${METHOD}"
    echo "Timeout (sec)    : ${TIMEOUT_SEC}"
    echo "Batch size       : ${BATCH_SIZE}"
    echo "Accum steps      : ${ACCUM_STEPS}"
    echo "Seq len          : ${SEQ_LEN}"
    echo "Total steps      : ${TOTAL_STEPS}"
    echo "LR               : ${LR}"
    echo "Warmup steps     : ${WARMUP_STEPS}"
    echo "--------------------------------------------------------"
    echo "Python in container:"
    which python || true
    python --version || true
    echo "--------------------------------------------------------"
    echo "Torch CUDA info:"
    python - << 'EOF' || true
import torch
print("torch version:", torch.__version__)
print("cuda available:", torch.cuda.is_available())
print("num gpus:", torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    props = torch.cuda.get_device_properties(i)
    print(f"[GPU {i}] {props.name}, {props.total_memory/1024**3:.1f} GiB")
EOF
    echo "========================================================"
} > "${META_FILE}"

# -------------------------------------------------
# Start power logging NOW, inside the container.
# This timestamp is our T0.
# -------------------------------------------------
timeout $TIMEOUT_SEC nvidia-smi \
  --query-gpu=timestamp,index,power.draw,clocks.sm,utilization.gpu,utilization.memory \
  --format=csv -lms 100 > "${POWER_LOG}" &
SMI_PID=$!

# -------------------------------------------------
# Run the burn-in training loop with passed params
# -------------------------------------------------
python /scratch/my3188/llm_example/pybench/power_burn_train.py \
    --model        "${MODEL_NAME}" \
    --method       "${METHOD}" \
    --seq_len      "${SEQ_LEN}" \
    --batch_size   "${BATCH_SIZE}" \
    --accum_steps  "${ACCUM_STEPS}" \
    --dataset_size 52000 \
    --total_steps  "${TOTAL_STEPS}" \
    --print_every  10 \
    --lr           "${LR}" \
    --warmup_steps "${WARMUP_STEPS}" \
    | tee -a "${TRAIN_LOG}"

# -------------------------------------------------
# Cleanup logger if still alive
# (If timeout already killed it, this is a no-op)
# -------------------------------------------------
kill $SMI_PID 2>/dev/null || true
wait $SMI_PID 2>/dev/null || true

echo "[run_inside_container] Done."
echo "[run_inside_container] Logs:"
echo "  META      : ${META_FILE}"
echo "  TRAIN LOG : ${TRAIN_LOG}"
echo "  POWER LOG : ${POWER_LOG}"

