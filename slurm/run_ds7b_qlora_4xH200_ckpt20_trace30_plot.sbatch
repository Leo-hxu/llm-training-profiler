#!/bin/bash
#SBATCH -J ds7b_qlora_h200_ckpt
#SBATCH -p h200_tandon
#SBATCH -t 01:40:00
#SBATCH -c 8
#SBATCH --mem=180G
#SBATCH --gres=gpu:h200:4
#SBATCH --account=torch_pr_119_tandon_priority
#SBATCH -o logs_train/ds7b_qlora_h200_ckpt_%j.out
#SBATCH -e logs_train/ds7b_qlora_h200_ckpt_%j.err

set -euo pipefail

cd /scratch/hx2493/project/llm_example_run
mkdir -p traces logs_train checkpoints bundles

# ---- env ----
source /scratch/hx2493/conda/miniforge3/bin/activate
conda activate llm_env

export HF_HOME=/scratch/hx2493/hf_cache
export TRANSFORMERS_CACHE=/scratch/hx2493/hf_cache
export TMPDIR=/scratch/hx2493/tmp
mkdir -p "$HF_HOME" "$TMPDIR"

export PYTORCH_ALLOC_CONF=expandable_segments:True
export USE_8BIT_ADAM=1
export NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_DEBUG=WARN

MODEL="deepseek-ai/deepseek-llm-7b-base"

# ---- prefetch (just tokenizer + model weights) ----
echo "[STEP] Prefetch model (NOT traced)"
python - <<PY
from transformers import AutoTokenizer, AutoModelForCausalLM
repo="$MODEL"
AutoTokenizer.from_pretrained(repo)
AutoModelForCausalLM.from_pretrained(repo)
print("PREFETCH DONE:", repo)
PY

# ---- tag (jobid included; PowerShell can pull by jobid) ----
export RUN_TAG="deepseek7b_Dense_7B_qlora_4xH200_seq1024_bs1_accum32_ckpt20_30min_${SLURM_JOB_ID}_$(date +%Y%m%d_%H%M%S)"
CSV="traces/${RUN_TAG}_power.csv"
PIDF="traces/${RUN_TAG}.pid"

echo "timestamp,gpu,power_w,util_gpu,util_mem,mem_used_mb,mem_total_mb,temp_c" > "$CSV"

# ---- power logger (starts AFTER prefetch => clean trace) ----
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
echo "[LOGGER] pid=$(cat "$PIDF") out=$CSV"

cleanup () {
  kill "$(cat "$PIDF")" 2>/dev/null || true
}
trap cleanup EXIT

# ---- train 30 min exactly using QLoRA ----
# key parameters: seq_len=1024, bs=1, accum32, ckpt_every 20, qlora method
# ckpt_mode=light (safe)
timeout --signal=SIGINT 1800 \
python -m torch.distributed.run --nproc_per_node=4 \
  pybench/power_burn_train.py \
  --model "$MODEL" \
  --method qlora \
  --seq_len 1024 \
  --batch_size 1 \
  --accum_steps 32 \
  --total_steps 999999 \
  --print_every 20 \
  --ckpt_every 20 \
  --ckpt_mode light \
  --ckpt_root checkpoints \
|| true

# ---- stop logger + plot ----
cleanup
python plot_power_grid_4gpu.py "$CSV"

# ---- bundle (same as before) ----
BUNDLE="bundles/job${SLURM_JOB_ID}_${RUN_TAG}.tgz"
tar -czf "$BUNDLE" \
  "logs_train/ds7b_qlora_h200_ckpt_${SLURM_JOB_ID}.out" \
  "logs_train/ds7b_qlora_h200_ckpt_${SLURM_JOB_ID}.err" \
  "traces/${RUN_TAG}_power.csv" \
  "traces/${RUN_TAG}_power_grid.png" \
  "checkpoints/${RUN_TAG}" \
  || true

echo "[DONE] RUN_TAG=$RUN_TAG"
echo "[BUNDLE] $BUNDLE"
ls -lh "traces/${RUN_TAG}_power.csv" "traces/${RUN_TAG}_power_grid.png" "$BUNDLE" || true
