#!/bin/bash
#SBATCH -J gptneox20b_qlora_tp_h200
#SBATCH -p h200_tandon
#SBATCH -t 01:00:00
#SBATCH -c 12
#SBATCH --mem=240G
#SBATCH --gres=gpu:h200:4
#SBATCH --account=torch_pr_119_tandon_priority
#SBATCH -o logs_train/gptneox20b_qlora_tp_h200_%j.out
#SBATCH -e logs_train/gptneox20b_qlora_tp_h200_%j.err

set -euo pipefail

cd /scratch/hx2493/project/llm_example_run
mkdir -p traces logs_train checkpoints bundles

source /scratch/hx2493/conda/miniforge3/bin/activate
conda activate llm_env

export HF_HOME=/scratch/hx2493/hf_cache
export TRANSFORMERS_CACHE=/scratch/hx2493/hf_cache
export TMPDIR=/scratch/hx2493/tmp
export TRITON_CACHE_DIR=/scratch/hx2493/tmp/triton
export TORCH_EXTENSIONS_DIR=/scratch/hx2493/tmp/torch_ext
mkdir -p "$HF_HOME" "$TMPDIR" "$TRITON_CACHE_DIR" "$TORCH_EXTENSIONS_DIR"

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_DEBUG=WARN

MODEL="EleutherAI/gpt-neox-20b"

# TP mode: single process sees all 4 GPUs and HF shards with device_map=auto
export PARALLEL_MODE=tp
export CUDA_VISIBLE_DEVICES=0,1,2,3

SEQ_LEN=512
BATCH_SIZE=1
ACCUM_STEPS=32
TOTAL_STEPS=999999
LR=5e-7
WARMUP_STEPS=20
PRINT_EVERY=1
DATASET_SIZE=2048

# TP + QLoRA pre-checks (fail early if setup is not healthy)
echo "[PRECHECK] PARALLEL_MODE=$PARALLEL_MODE CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
python - <<'PY'
import os, sys, torch
pm = os.getenv("PARALLEL_MODE", "").lower()
vis = os.getenv("CUDA_VISIBLE_DEVICES", "")
cnt = torch.cuda.device_count()
print(f"[PRECHECK] tp_mode={pm} visible={vis} cuda_count={cnt}", flush=True)
if pm != "tp":
    print("[PRECHECK][FAIL] PARALLEL_MODE is not tp", flush=True)
    sys.exit(2)
if cnt < 4:
    print("[PRECHECK][FAIL] fewer than 4 GPUs visible", flush=True)
    sys.exit(3)

try:
    import bitsandbytes  # noqa: F401
except Exception as e:
    print(f"[PRECHECK][FAIL] bitsandbytes unavailable: {e}", flush=True)
    sys.exit(4)

from transformers import AutoConfig
try:
    cfg = AutoConfig.from_pretrained("EleutherAI/gpt-neox-20b", trust_remote_code=True)
    print(f"[PRECHECK] model_type={cfg.model_type}", flush=True)
except Exception as e:
    print(f"[PRECHECK][FAIL] model config load failed: {e}", flush=True)
    sys.exit(5)

print("[PRECHECK][PASS] TP + QLoRA prerequisites satisfied", flush=True)
PY

echo "[CFG] model=$MODEL method=qlora parallel=tp gpus=$CUDA_VISIBLE_DEVICES"
echo "[CFG] seq_len=$SEQ_LEN batch_size=$BATCH_SIZE accum_steps=$ACCUM_STEPS lr=$LR"

export RUN_TAG="gptneox20b_qlora_tp_4xH200_seq${SEQ_LEN}_bs${BATCH_SIZE}_accum${ACCUM_STEPS}_ckpt20_light_${SLURM_JOB_ID}_$(date +%Y%m%d_%H%M%S)"
CSV="traces/${RUN_TAG}_power.csv"
PIDF="traces/${RUN_TAG}.pid"

echo "timestamp,gpu,power_w,util_gpu,util_mem,mem_used_mb,mem_total_mb,temp_c" > "$CSV"
(
  while true; do
    ts=$(date +%s.%3N)
    nvidia-smi --query-gpu=index,power.draw,utilization.gpu,utilization.memory,memory.used,memory.total,temperature.gpu \
      --format=csv,noheader,nounits \
    | awk -v t="$ts" -F',' '{gsub(/^[ \t]+|[ \t]+$/,"",$0); print t","$0}'
    sleep 0.2
  done
) >> "$CSV" &
echo $! > "$PIDF"

cleanup () {
  kill "$(cat "$PIDF")" 2>/dev/null || true
}
trap cleanup EXIT

# 30 min timed run
(timeout --signal=SIGINT 1800 \
accelerate launch \
  --num_processes=1 \
  --mixed_precision=no \
  --dynamo_backend=no \
  pybench/dist_llm_train.py \
    --model "$MODEL" \
    --method qlora \
    --sync_mode async \
    --seq_len "$SEQ_LEN" \
    --batch_size "$BATCH_SIZE" \
    --accum_steps "$ACCUM_STEPS" \
    --dataset_size "$DATASET_SIZE" \
    --total_steps "$TOTAL_STEPS" \
    --print_every "$PRINT_EVERY" \
    --lr "$LR" \
    --warmup_steps "$WARMUP_STEPS" \
    --ckpt_every 20 \
    --ckpt_mode light \
    --ckpt_dir checkpoints \
) || true

cleanup
python plot_power_grid_4gpu.py "$CSV" || true

BUNDLE="bundles/job${SLURM_JOB_ID}_${RUN_TAG}.tgz"
tar -czf "$BUNDLE" \
  "logs_train/gptneox20b_qlora_tp_h200_${SLURM_JOB_ID}.out" \
  "logs_train/gptneox20b_qlora_tp_h200_${SLURM_JOB_ID}.err" \
  "$CSV" \
  "traces/${RUN_TAG}_power_grid.png" \
  || true

echo "[DONE] RUN_TAG=$RUN_TAG"
echo "[BUNDLE] $BUNDLE"
ls -lh "$CSV" "traces/${RUN_TAG}_power_grid.png" "$BUNDLE" || true
