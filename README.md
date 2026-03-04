# LLM Training Profiler (Multi‑GPU Power Tracing + Trace ML)

This repository contains scripts I used to **profile multi‑GPU LLM fine‑tuning workloads** (Full / LoRA / QLoRA) and to **analyze GPU power traces** via plotting and a small **machine‑learning classifier**.

The code is designed for an HPC/Slurm environment (see the generated `sbatch` files), but most components are straightforward to adapt.

## What’s inside

- **End‑to‑end Slurm job launcher** that:
  - runs a distributed burn‑in training loop
  - logs power/utilization via `nvidia-smi`
  - produces a standardized trace CSV format
  - generates quick plots
- **Plotting utilities** for 4‑GPU power traces.
- **Trace ML** pipeline to classify traces (model / GPU type / fine‑tuning method).

## Repository layout

- [run_experiment.sh](run_experiment.sh): creates and submits an `sbatch` job that logs traces and runs training.
- [pybench/power_burn_train.py](pybench/power_burn_train.py): distributed training burn‑in (Accelerate + Transformers) with method selection (full/LoRA/QLoRA).
- [traces/](traces/): generated trace CSV files (not tracked in git).
- [plot_power_grid_4gpu.py](plot_power_grid_4gpu.py), [plot_power_csv.py](plot_power_csv.py), [plot_4gpu_power.py](plot_4gpu_power.py): plotting scripts.
- [trace_ml/](trace_ml/): preprocessing + training + evaluation for trace classification.

## Power trace format

Most analysis scripts expect a “long” CSV with one row per GPU per timestamp:

```csv
timestamp,gpu,power_w,util_gpu,util_mem,mem_used_mb,mem_total_mb,temp_c
1772173346.614,0,76.41,0,0,0,143771,21
...
```

This format is produced by the `nvidia-smi` logger embedded in [run_experiment.sh](run_experiment.sh).

## Run an experiment (Slurm)

The launcher writes an `sbatch` file under `slurm/`, submits it, streams logs to `logs_train/`, and writes traces to `traces/`.

```bash
./run_experiment.sh \
  --model deepseek-ai/deepseek-llm-7b-base \
  --gpus 4 \
  --method qlora \
  --seq_len 512 \
  --batch_size 1 \
  --accum_steps 4 \
  --trace_interval 0.2
```

Notes:

- Defaults (partition/account/conda env/cache paths) are set at the top of [run_experiment.sh](run_experiment.sh). Update them for your cluster.
- `--method full` can OOM on smaller GPUs; see the warning in the script.

## Plot traces

If you have a trace CSV in the standardized format above:

```bash
python plot_power_grid_4gpu.py traces/<RUN_TAG>.csv
python plot_power_csv.py traces/<RUN_TAG>.csv "Power trace"
```

If you are logging raw `nvidia-smi` CSV (with headers like `power.draw [W]`), use:

```bash
python plot_4gpu_power.py <raw_nvsmi.csv> "4-GPU Power Trace" <out.png>
```

## Trace ML (classify model / GPU / method)

The `trace_ml/` pipeline trains a small multi‑task classifier on windowed time‑series features derived from power traces.

### 1) Preprocess traces

This consumes `traces/*_power.csv` files and writes a windowed NPZ dataset + metadata:

```bash
python trace_ml/preprocess_traces.py \
  --traces-dir traces \
  --output-dir trace_ml/data \
  --window-size 256 \
  --stride 128 \
  --min-timesteps 512 \
  --norm zscore
```

Outputs:

- `trace_ml/data/trace_dataset.npz`
- `trace_ml/data/metadata.json`

### 2) Train

```bash
python trace_ml/train_classifier.py \
  --dataset trace_ml/data/trace_dataset.npz \
  --metadata trace_ml/data/metadata.json \
  --output-dir trace_ml/ckpts \
  --epochs 40 \
  --batch-size 128 \
  --lr 1e-3
```

### 3) Evaluate + visualize

```bash
python trace_ml/evaluate_and_plot.py \
  --dataset trace_ml/data/trace_dataset.npz \
  --metadata trace_ml/data/metadata.json \
  --checkpoint trace_ml/ckpts/best.pt \
  --output-dir trace_ml/plots \
  --split test
```

### One‑shot helper

If you keep a repo‑local venv at `.venv_trace_ml/`, you can run:

```bash
./run_trace_ml.sh
```

## Large files and privacy

This repo intentionally does **not** track:

- model checkpoints (`checkpoints/`)
- raw traces (`traces/`)
- ML artifacts (`trace_ml/data`, `trace_ml/ckpts`, `trace_ml/plots`)

See [.gitignore](.gitignore) for the full list.
