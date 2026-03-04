#!/usr/bin/env python3
import argparse
import csv
import glob
import json
import os
import random
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


TRACE_PATTERN = re.compile(
    r"(?P<model>deepseek7b_(?:Dense|Chat)_7B)_(?P<method>full|lora|qlora)_(?P<gpu>4xH200|4xL40s).+_power\.csv$"
)


@dataclass
class TraceSample:
    path: str
    trace_id: str
    model: str
    gpu: str
    method: str
    seq: np.ndarray


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preprocess power traces into windowed NPZ datasets.")
    parser.add_argument("--traces-dir", type=str, default="traces", help="Directory with *_power.csv files.")
    parser.add_argument("--output-dir", type=str, default="trace_ml/data", help="Directory to write processed dataset.")
    parser.add_argument(
        "--features",
        type=str,
        nargs="+",
        default=["power_w", "util_gpu", "util_mem", "mem_used_mb"],
        help="Feature columns to keep.",
    )
    parser.add_argument("--window-size", type=int, default=256, help="Window length in timesteps.")
    parser.add_argument("--stride", type=int, default=128, help="Sliding window stride.")
    parser.add_argument("--min-timesteps", type=int, default=512, help="Minimum timesteps per trace.")
    parser.add_argument("--val-ratio", type=float, default=0.2, help="Validation trace ratio.")
    parser.add_argument("--test-ratio", type=float, default=0.2, help="Test trace ratio.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--norm",
        choices=["zscore", "maxabs", "none"],
        default="zscore",
        help="Feature normalization mode; statistics are fit on train split only.",
    )
    return parser.parse_args()


def parse_label_from_name(filename: str) -> Tuple[str, str, str]:
    match = TRACE_PATTERN.search(os.path.basename(filename))
    if not match:
        raise ValueError(f"Cannot parse labels from filename: {filename}")
    return match.group("model"), match.group("gpu"), match.group("method")


def read_trace_csv(path: str, feature_names: List[str]) -> np.ndarray:
    per_ts: Dict[float, List[List[float]]] = defaultdict(list)
    with open(path, "r", encoding="utf-8", errors="ignore") as file:
        reader = csv.DictReader(file)
        missing = [column for column in feature_names + ["timestamp"] if column not in reader.fieldnames]
        if missing:
            raise ValueError(f"Missing columns {missing} in {path}")

        for row in reader:
            try:
                timestamp = float(str(row["timestamp"]).strip())
            except Exception:
                continue

            values = []
            valid = True
            for feature in feature_names:
                raw_value = str(row[feature]).strip()
                try:
                    values.append(float(raw_value))
                except Exception:
                    valid = False
                    break
            if valid:
                per_ts[timestamp].append(values)

    if not per_ts:
        return np.zeros((0, len(feature_names)), dtype=np.float32)

    timestamps = sorted(per_ts.keys())
    reduced_rows: List[List[float]] = []
    for timestamp in timestamps:
        gpu_rows = np.asarray(per_ts[timestamp], dtype=np.float32)
        reduced_rows.append(gpu_rows.mean(axis=0).tolist())

    return np.asarray(reduced_rows, dtype=np.float32)


def train_val_test_split(items: List[TraceSample], val_ratio: float, test_ratio: float, seed: int):
    if not (0 <= val_ratio < 1) or not (0 <= test_ratio < 1) or (val_ratio + test_ratio >= 1):
        raise ValueError("val_ratio and test_ratio must be in [0,1) and sum to < 1")

    rng = random.Random(seed)
    shuffled = items[:]
    rng.shuffle(shuffled)

    total = len(shuffled)
    n_test = max(1, int(round(total * test_ratio))) if total >= 3 else 0
    n_val = max(1, int(round(total * val_ratio))) if total >= 4 else 0

    if n_test + n_val >= total:
        n_test = max(0, min(n_test, total - 2))
        n_val = max(0, min(n_val, total - 1 - n_test))

    test = shuffled[:n_test]
    val = shuffled[n_test : n_test + n_val]
    train = shuffled[n_test + n_val :]

    if not train:
        raise RuntimeError("Train split is empty after split; provide more traces or smaller val/test ratios.")
    return train, val, test


def window_trace(sequence: np.ndarray, window_size: int, stride: int) -> np.ndarray:
    timesteps = sequence.shape[0]
    if timesteps < window_size:
        pad_rows = window_size - timesteps
        pad = np.zeros((pad_rows, sequence.shape[1]), dtype=sequence.dtype)
        return np.expand_dims(np.vstack([sequence, pad]), axis=0)

    windows = []
    for start in range(0, timesteps - window_size + 1, stride):
        windows.append(sequence[start : start + window_size])
    if not windows:
        windows.append(sequence[-window_size:])
    return np.asarray(windows, dtype=np.float32)


def collect_windows(
    samples: List[TraceSample],
    label_maps: Dict[str, Dict[str, int]],
    window_size: int,
    stride: int,
) -> Dict[str, np.ndarray]:
    x_list = []
    model_list = []
    gpu_list = []
    method_list = []
    trace_id_list = []

    for sample in samples:
        windows = window_trace(sample.seq, window_size=window_size, stride=stride)
        x_list.append(windows)
        model_id = label_maps["model_to_id"][sample.model]
        gpu_id = label_maps["gpu_to_id"][sample.gpu]
        method_id = label_maps["method_to_id"][sample.method]
        model_list.extend([model_id] * len(windows))
        gpu_list.extend([gpu_id] * len(windows))
        method_list.extend([method_id] * len(windows))
        trace_id_list.extend([sample.trace_id] * len(windows))

    if not x_list:
        return {
            "X": np.zeros((0, window_size, 1), dtype=np.float32),
            "y_model": np.zeros((0,), dtype=np.int64),
            "y_gpu": np.zeros((0,), dtype=np.int64),
            "y_method": np.zeros((0,), dtype=np.int64),
            "trace_ids": np.asarray([], dtype=np.str_),
        }

    return {
        "X": np.concatenate(x_list, axis=0).astype(np.float32),
        "y_model": np.asarray(model_list, dtype=np.int64),
        "y_gpu": np.asarray(gpu_list, dtype=np.int64),
        "y_method": np.asarray(method_list, dtype=np.int64),
        "trace_ids": np.asarray(trace_id_list, dtype=np.str_),
    }


def fit_normalizer(train_x: np.ndarray, mode: str) -> Dict[str, np.ndarray]:
    if mode == "none":
        return {"mode": "none"}
    flat = train_x.reshape(-1, train_x.shape[-1])
    if mode == "zscore":
        mean = flat.mean(axis=0)
        std = flat.std(axis=0)
        std = np.where(std < 1e-6, 1.0, std)
        return {"mode": "zscore", "mean": mean, "std": std}
    maxabs = np.abs(flat).max(axis=0)
    maxabs = np.where(maxabs < 1e-6, 1.0, maxabs)
    return {"mode": "maxabs", "maxabs": maxabs}


def apply_normalizer(x: np.ndarray, stats: Dict[str, np.ndarray]) -> np.ndarray:
    mode = stats["mode"]
    if mode == "none":
        return x
    if mode == "zscore":
        return (x - stats["mean"]) / stats["std"]
    if mode == "maxabs":
        return x / stats["maxabs"]
    raise ValueError(f"Unknown normalization mode: {mode}")


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    csv_files = sorted(glob.glob(os.path.join(args.traces_dir, "*_power.csv")))
    if not csv_files:
        raise RuntimeError(f"No *_power.csv files found in {args.traces_dir}")

    samples: List[TraceSample] = []
    skipped = []
    for path in csv_files:
        try:
            model, gpu, method = parse_label_from_name(path)
            sequence = read_trace_csv(path, feature_names=args.features)
            if sequence.shape[0] < args.min_timesteps:
                skipped.append((path, f"timesteps<{args.min_timesteps}"))
                continue
            trace_id = os.path.basename(path).replace("_power.csv", "")
            samples.append(
                TraceSample(
                    path=path,
                    trace_id=trace_id,
                    model=model,
                    gpu=gpu,
                    method=method,
                    seq=sequence,
                )
            )
        except Exception as exc:
            skipped.append((path, str(exc)))

    if not samples:
        raise RuntimeError("No usable traces after parsing/filtering.")

    models = sorted({sample.model for sample in samples})
    gpus = sorted({sample.gpu for sample in samples})
    methods = sorted({sample.method for sample in samples})

    label_maps = {
        "model_to_id": {label: idx for idx, label in enumerate(models)},
        "id_to_model": {idx: label for idx, label in enumerate(models)},
        "gpu_to_id": {label: idx for idx, label in enumerate(gpus)},
        "id_to_gpu": {idx: label for idx, label in enumerate(gpus)},
        "method_to_id": {label: idx for idx, label in enumerate(methods)},
        "id_to_method": {idx: label for idx, label in enumerate(methods)},
    }

    train_samples, val_samples, test_samples = train_val_test_split(
        samples, args.val_ratio, args.test_ratio, seed=args.seed
    )

    train_data = collect_windows(
        train_samples, label_maps=label_maps, window_size=args.window_size, stride=args.stride
    )
    val_data = collect_windows(val_samples, label_maps=label_maps, window_size=args.window_size, stride=args.stride)
    test_data = collect_windows(
        test_samples, label_maps=label_maps, window_size=args.window_size, stride=args.stride
    )

    norm_stats = fit_normalizer(train_data["X"], mode=args.norm)
    train_data["X"] = apply_normalizer(train_data["X"], norm_stats)
    val_data["X"] = apply_normalizer(val_data["X"], norm_stats)
    test_data["X"] = apply_normalizer(test_data["X"], norm_stats)

    npz_path = os.path.join(args.output_dir, "trace_dataset.npz")
    np.savez_compressed(
        npz_path,
        X_train=train_data["X"],
        y_model_train=train_data["y_model"],
        y_gpu_train=train_data["y_gpu"],
        y_method_train=train_data["y_method"],
        trace_id_train=train_data["trace_ids"],
        X_val=val_data["X"],
        y_model_val=val_data["y_model"],
        y_gpu_val=val_data["y_gpu"],
        y_method_val=val_data["y_method"],
        trace_id_val=val_data["trace_ids"],
        X_test=test_data["X"],
        y_model_test=test_data["y_model"],
        y_gpu_test=test_data["y_gpu"],
        y_method_test=test_data["y_method"],
        trace_id_test=test_data["trace_ids"],
    )

    metadata = {
        "features": args.features,
        "window_size": args.window_size,
        "stride": args.stride,
        "min_timesteps": args.min_timesteps,
        "normalization": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in norm_stats.items()},
        "labels": label_maps,
        "num_traces_total": len(samples),
        "num_traces_train": len(train_samples),
        "num_traces_val": len(val_samples),
        "num_traces_test": len(test_samples),
        "num_windows_train": int(train_data["X"].shape[0]),
        "num_windows_val": int(val_data["X"].shape[0]),
        "num_windows_test": int(test_data["X"].shape[0]),
        "skipped": [{"path": path, "reason": reason} for path, reason in skipped],
    }
    metadata_path = os.path.join(args.output_dir, "metadata.json")
    with open(metadata_path, "w", encoding="utf-8") as file:
        json.dump(metadata, file, ensure_ascii=False, indent=2)

    print(f"Wrote dataset: {npz_path}")
    print(f"Wrote metadata: {metadata_path}")
    print(
        f"Windows -> train: {train_data['X'].shape[0]}, val: {val_data['X'].shape[0]}, test: {test_data['X'].shape[0]}"
    )


if __name__ == "__main__":
    main()
