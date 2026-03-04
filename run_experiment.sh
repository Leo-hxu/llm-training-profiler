#!/usr/bin/env bash
set -euo pipefail

# =========================
# Defaults (match your playbook)
# =========================
PROJECT_ROOT="/scratch/hx2493/project/llm_example_run"
CONDA_ACTIVATE="/scratch/hx2493/conda/miniforge3/bin/activate"
CONDA_ENV="llm_env"
HF_CACHE="/scratch/hx2493/hf_cache"
TMPDIR_PATH="/scratch/hx2493/tmp"

PARTITION_DEFAULT="h200_tand"
ACCOUNT_DEFAULT="torch_pr_119_tandon_priority"
TIME_DEFAULT="01:00:00"
CPUS_DEFAULT=8
MEM_DEFAULT="120G"
SEQ_LEN_DEFAULT=512
BATCH_SIZE_DEFAULT=1
ACCUM_DEFAULT=4
TOTAL_STEPS_DEFAULT=999999
PRINT_EVERY_DEFAULT=20
DTYPE_DEFAULT="bf16"   # used by your python script if it reads it; exported anyway

# =========================
# Usage
# =========================
usage() {
  cat <<EOF
Usage:
  ./run_experiment.sh --model <hf_repo_or_path> [options]

Required:
  --model           HuggingFace model repo or local path (e.g., deepseek-ai/deepseek-llm-7b-base)

Common options:
  --gpus            Number of GPUs (default: 4)
  --method          full | lora | qlora (default: qlora)
  --partition       Slurm partition (default: ${PARTITION_DEFAULT})
  --account         Slurm account (default: ${ACCOUNT_DEFAULT})
  --time            Wall time (default: ${TIME_DEFAULT})
  --cpus            CPUs per task (default: ${CPUS_DEFAULT})
  --mem             Memory (default: ${MEM_DEFAULT})

Training options:
  --seq_len         (default: ${SEQ_LEN_DEFAULT})
  --batch_size      (default: ${BATCH_SIZE_DEFAULT})
  --accum_steps     (default: ${ACCUM_DEFAULT})
  --total_steps     (default: ${TOTAL_STEPS_DEFAULT})
  --print_every     (default: ${PRINT_EVERY_DEFAULT})

Power trace options:
  --trace_interval  Seconds between nvidia-smi polls (default: 0.2)

Naming:
  --job_name        Slurm job-name prefix (default: auto from model+method)

Example:
  ./run_experiment.sh \\
    --model deepseek-ai/deepseek-llm-7b-base \\
    --gpus 4 --method qlora \\
    --partition h200_tand --account torch_pr_119_tandon_priority

EOF
}

# =========================
# Parse args
# =========================
MODEL=""
GPUS=4
METHOD="qlora"
PARTITION="${PARTITION_DEFAULT}"
ACCOUNT="${ACCOUNT_DEFAULT}"
TIME="${TIME_DEFAULT}"
CPUS="${CPUS_DEFAULT}"
MEM="${MEM_DEFAULT}"
SEQ_LEN="${SEQ_LEN_DEFAULT}"
BATCH_SIZE="${BATCH_SIZE_DEFAULT}"
ACCUM_STEPS="${ACCUM_DEFAULT}"
TOTAL_STEPS="${TOTAL_STEPS_DEFAULT}"
PRINT_EVERY="${PRINT_EVERY_DEFAULT}"
TRACE_INTERVAL="0.2"
JOB_NAME=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model) MODEL="$2"; shift 2 ;;
    --gpus) GPUS="$2"; shift 2 ;;
    --method) METHOD="$2"; shift 2 ;;
    --partition) PARTITION="$2"; shift 2 ;;
    --account) ACCOUNT="$2"; shift 2 ;;
    --time) TIME="$2"; shift 2 ;;
    --cpus) CPUS="$2"; shift 2 ;;
    --mem) MEM="$2"; shift 2 ;;
    --seq_len) SEQ_LEN="$2"; shift 2 ;;
    --batch_size) BATCH_SIZE="$2"; shift 2 ;;
    --accum_steps) ACCUM_STEPS="$2"; shift 2 ;;
    --total_steps) TOTAL_STEPS="$2"; shift 2 ;;
    --print_every) PRINT_EVERY="$2"; shift 2 ;;
    --trace_interval) TRACE_INTERVAL="$2"; shift 2 ;;
    --job_name) JOB_NAME="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown arg: $1"; usage; exit 1 ;;
  esac
done

if [[ -z "${MODEL}" ]]; then
  echo "ERROR: --model is required"
  usage
  exit 1
fi

# =========================
# Basic guardrails
# =========================
if [[ "${METHOD}" != "full" && "${METHOD}" != "lora" && "${METHOD}" != "qlora" ]]; then
  echo "ERROR: --method must be one of: full | lora | qlora"
  exit 1
fi

# L40S full is known to OOM; we can't detect GPU type here, but warn loudly.
if [[ "${METHOD}" == "full" ]]; then
  echo "[WARN] method=full: ensure you are on H200 and have enough memory, otherwise expect OOM."
fi

# Auto job name
if [[ -z "${JOB_NAME}" ]]; then
  # sanitize model for job-name: replace / and : with _
  MODEL_TAG="$(echo "${MODEL}" | sed 's#[/:]#_#g')"
  JOB_NAME="${MODEL_TAG}_${METHOD}"
fi

mkdir -p "${PROJECT_ROOT}/slurm" "${PROJECT_ROOT}/logs_train" "${PROJECT_ROOT}/traces"

# =========================
# Generate sbatch file
# =========================
TS="$(date +%Y%m%d_%H%M%S)"
SBATCH_FILE="${PROJECT_ROOT}/slurm/run_${JOB_NAME}_${GPUS}g_${TS}.sbatch"

cat > "${SBATCH_FILE}" <<EOF
#!/bin/bash
#SBATCH --job-name=${JOB_NAME}
#SBATCH --partition=${PARTITION}
#SBATCH --account=${ACCOUNT}
#SBATCH --gres=gpu:${GPUS}
#SBATCH --cpus-per-task=${CPUS}
#SBATCH --mem=${MEM}
#SBATCH --time=${TIME}
#SBATCH --output=${PROJECT_ROOT}/logs_train/%x_%j.out

set -euo pipefail

source ${CONDA_ACTIVATE}
conda activate ${CONDA_ENV}

export HF_HOME=${HF_CACHE}
export TRANSFORMERS_CACHE=${HF_CACHE}
export TMPDIR=${TMPDIR_PATH}
export PYTORCH_ALLOC_CONF=expandable_segments:True
export USE_8BIT_ADAM=1
export DTYPE=${DTYPE_DEFAULT}

cd ${PROJECT_ROOT}

mkdir -p traces
RUN_TAG="${JOB_NAME}_\${SLURM_JOB_ID}"
OUT="traces/\${RUN_TAG}.csv"

echo "timestamp,gpu,power_w,util_gpu,util_mem,mem_used_mb,mem_total_mb,temp_c" > "\$OUT"

(
while true; do
  ts=\$(date +%s.%3N)
  nvidia-smi --query-gpu=index,power.draw,utilization.gpu,utilization.memory,memory.used,memory.total,temperature.gpu \\
    --format=csv,noheader,nounits \\
  | awk -v t="\$ts" -F',' '{gsub(/^[ \\t]+|[ \\t]+\$/,"",\$0); print t","\$0}'
  sleep ${TRACE_INTERVAL}
done
) >> "\$OUT" &

LOGGER_PID=\$!

python -m torch.distributed.run --nproc_per_node=${GPUS} \\
  pybench/power_burn_train.py \\
  --model ${MODEL} \\
  --method ${METHOD} \\
  --seq_len ${SEQ_LEN} \\
  --batch_size ${BATCH_SIZE} \\
  --accum_steps ${ACCUM_STEPS} \\
  --total_steps ${TOTAL_STEPS} \\
  --print_every ${PRINT_EVERY}

kill \$LOGGER_PID || true

python plot_power_grid_4gpu.py "\$OUT"
EOF

chmod +x "${SBATCH_FILE}"

# =========================
# Submit
# =========================
echo "------------------------------------------------------------"
echo "SBATCH file: ${SBATCH_FILE}"
echo "Model:       ${MODEL}"
echo "GPUs:        ${GPUS}"
echo "Method:      ${METHOD}"
echo "Partition:   ${PARTITION}"
echo "Account:     ${ACCOUNT}"
echo "Time:        ${TIME}"
echo "Trace dt:    ${TRACE_INTERVAL}s"
echo "------------------------------------------------------------"

JOB_SUBMIT_OUT="$(sbatch "${SBATCH_FILE}")"
echo "${JOB_SUBMIT_OUT}"

# Print job id if parseable
JOB_ID="$(echo "${JOB_SUBMIT_OUT}" | awk '{print $NF}' || true)"
if [[ -n "${JOB_ID}" ]]; then
  echo "Track: squeue -u \$USER | grep ${JOB_ID} || true"
  echo "Logs : ${PROJECT_ROOT}/logs_train/${JOB_NAME}_${JOB_ID}.out (when started)"
  echo "Trace: ${PROJECT_ROOT}/traces/${JOB_NAME}_${JOB_ID}.csv"
fi
