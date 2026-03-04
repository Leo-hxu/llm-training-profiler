#!/usr/bin/env bash
set -euo pipefail

# ====== Config (you usually only change MODEL) ======
MODEL="${1:-deepseek-ai/DeepSeek-R1-Distill-Llama-8B}"
METHOD="${METHOD:-qlora}"
SEQ_LEN="${SEQ_LEN:-512}"
BS="${BS:-1}"
ACCUM="${ACCUM_STEPS:-1}"
DATASET="${DATASET_SIZE:-128}"
STEPS="${TOTAL_STEPS:-50}"
PRINT_EVERY="${PRINT_EVERY:-5}"

# ====== Setup ======
cd /scratch/hx2493/project/llm_example_run
source ~/env.sh
mkdir -p traces

GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1 | tr ' ' '_' )"
ts="$(date +%Y%m%d_%H%M%S)"

# sanitize model id for filename
MODEL_TAG="$(echo "$MODEL" | sed 's#/#_#g')"
RUN_TAG="${MODEL_TAG}_${METHOD}_seq${SEQ_LEN}_bs${BS}_steps${STEPS}_${GPU_NAME}_${ts}"

echo "[RUN_TAG] $RUN_TAG"

# ====== Start power logging ======
nvidia-smi --query-gpu=timestamp,power.draw,utilization.gpu,memory.used --format=csv -l 1 \
  > "traces/${RUN_TAG}_power.csv" &
NV_PID=$!
echo "$NV_PID" > "traces/${RUN_TAG}_nvsmi.pid"
echo "[INFO] nvidia-smi logger pid=$NV_PID"

# Make sure we always stop logger even if training crashes
cleanup() {
  if kill -0 "$NV_PID" 2>/dev/null; then
    kill "$NV_PID" || true
  fi
}
trap cleanup EXIT

# ====== Train ======
python pybench/power_burn_train.py \
  --model "$MODEL" \
  --method "$METHOD" \
  --seq_len "$SEQ_LEN" \
  --batch_size "$BS" \
  --accum_steps "$ACCUM" \
  --dataset_size "$DATASET" \
  --total_steps "$STEPS" \
  --print_every "$PRINT_EVERY" \
  2>&1 | tee "traces/${RUN_TAG}_train.log"

echo "[DONE] traces/${RUN_TAG}_power.csv"
echo "[DONE] traces/${RUN_TAG}_train.log"
