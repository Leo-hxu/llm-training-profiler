#!/usr/bin/env python3
import argparse
import copy
import json
import os
import random
from typing import Dict

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import AdamW

from models import MultiTaskTraceClassifier
from trace_dataset import create_dataloaders


def parse_args():
    parser = argparse.ArgumentParser(description="Train multi-task classifier for GPU power traces.")
    parser.add_argument("--dataset", type=str, default="trace_ml/data/trace_dataset.npz", help="Path to preprocessed NPZ dataset.")
    parser.add_argument("--metadata", type=str, default="trace_ml/data/metadata.json", help="Path to metadata JSON.")
    parser.add_argument("--output-dir", type=str, default="trace_ml/ckpts", help="Directory for checkpoints and logs.")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--w-model", type=float, default=1.0)
    parser.add_argument("--w-gpu", type=float, default=1.0)
    parser.add_argument("--w-method", type=float, default=1.0)
    return parser.parse_args()


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def safe_macro_f1(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> float:
    f1_scores = []
    for class_id in range(num_classes):
        tp = np.sum((y_true == class_id) & (y_pred == class_id))
        fp = np.sum((y_true != class_id) & (y_pred == class_id))
        fn = np.sum((y_true == class_id) & (y_pred != class_id))
        precision = tp / (tp + fp + 1e-12)
        recall = tp / (tp + fn + 1e-12)
        f1 = 2 * precision * recall / (precision + recall + 1e-12)
        f1_scores.append(f1)
    return float(np.mean(f1_scores))


@torch.no_grad()
def evaluate(model, loader, device, num_models, num_gpus, num_methods) -> Dict[str, float]:
    model.eval()
    losses = []

    model_true, model_pred = [], []
    gpu_true, gpu_pred = [], []
    method_true, method_pred = [], []

    for x, y_model, y_gpu, y_method in loader:
        x = x.to(device)
        y_model = y_model.to(device)
        y_gpu = y_gpu.to(device)
        y_method = y_method.to(device)

        out = model(x)
        loss_model = F.cross_entropy(out["model_logits"], y_model)
        loss_gpu = F.cross_entropy(out["gpu_logits"], y_gpu)
        loss_method = F.cross_entropy(out["method_logits"], y_method)
        loss = loss_model + loss_gpu + loss_method
        losses.append(loss.item())

        model_true.append(y_model.cpu().numpy())
        gpu_true.append(y_gpu.cpu().numpy())
        method_true.append(y_method.cpu().numpy())
        model_pred.append(out["model_logits"].argmax(dim=1).cpu().numpy())
        gpu_pred.append(out["gpu_logits"].argmax(dim=1).cpu().numpy())
        method_pred.append(out["method_logits"].argmax(dim=1).cpu().numpy())

    if not losses:
        return {
            "loss": 0.0,
            "acc_model": 0.0,
            "acc_gpu": 0.0,
            "acc_method": 0.0,
            "f1_model": 0.0,
            "f1_gpu": 0.0,
            "f1_method": 0.0,
        }

    model_true = np.concatenate(model_true)
    gpu_true = np.concatenate(gpu_true)
    method_true = np.concatenate(method_true)
    model_pred = np.concatenate(model_pred)
    gpu_pred = np.concatenate(gpu_pred)
    method_pred = np.concatenate(method_pred)

    return {
        "loss": float(np.mean(losses)),
        "acc_model": float((model_true == model_pred).mean()),
        "acc_gpu": float((gpu_true == gpu_pred).mean()),
        "acc_method": float((method_true == method_pred).mean()),
        "f1_model": safe_macro_f1(model_true, model_pred, num_classes=num_models),
        "f1_gpu": safe_macro_f1(gpu_true, gpu_pred, num_classes=num_gpus),
        "f1_method": safe_macro_f1(method_true, method_pred, num_classes=num_methods),
    }


def main():
    args = parse_args()
    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    with open(args.metadata, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    pin_memory = device.type == "cuda"

    train_loader, val_loader, test_loader = create_dataloaders(
        npz_path=args.dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )

    sample_x, _, _, _ = train_loader.dataset[0]
    in_channels = sample_x.shape[0]
    num_models = len(metadata["labels"]["model_to_id"])
    num_gpus = len(metadata["labels"]["gpu_to_id"])
    num_methods = len(metadata["labels"]["method_to_id"])

    model = MultiTaskTraceClassifier(
        in_channels=in_channels,
        num_models=num_models,
        num_gpus=num_gpus,
        num_methods=num_methods,
    ).to(device)

    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_score = -1.0
    best_state = None
    bad_epochs = 0
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_losses = []
        for x, y_model, y_gpu, y_method in train_loader:
            x = x.to(device)
            y_model = y_model.to(device)
            y_gpu = y_gpu.to(device)
            y_method = y_method.to(device)

            optimizer.zero_grad(set_to_none=True)
            out = model(x)
            loss_model = F.cross_entropy(out["model_logits"], y_model)
            loss_gpu = F.cross_entropy(out["gpu_logits"], y_gpu)
            loss_method = F.cross_entropy(out["method_logits"], y_method)
            loss = args.w_model * loss_model + args.w_gpu * loss_gpu + args.w_method * loss_method
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())

        train_loss = float(np.mean(train_losses)) if train_losses else 0.0
        val_metrics = evaluate(
            model,
            val_loader,
            device=device,
            num_models=num_models,
            num_gpus=num_gpus,
            num_methods=num_methods,
        )

        composite = (val_metrics["f1_model"] + val_metrics["f1_gpu"] + val_metrics["f1_method"]) / 3.0
        epoch_log = {
            "epoch": epoch,
            "train_loss": train_loss,
            **{f"val_{key}": value for key, value in val_metrics.items()},
            "val_composite_f1": composite,
        }
        history.append(epoch_log)
        print(
            f"Epoch {epoch:03d} | train_loss={train_loss:.4f} | "
            f"val_acc(model/gpu/method)={val_metrics['acc_model']:.3f}/{val_metrics['acc_gpu']:.3f}/{val_metrics['acc_method']:.3f} | "
            f"val_f1(model/gpu/method)={val_metrics['f1_model']:.3f}/{val_metrics['f1_gpu']:.3f}/{val_metrics['f1_method']:.3f}"
        )

        if composite > best_score:
            best_score = composite
            bad_epochs = 0
            best_state = {
                "model_state_dict": copy.deepcopy(model.state_dict()),
                "epoch": epoch,
                "best_val_composite_f1": best_score,
                "config": {
                    "in_channels": in_channels,
                    "num_models": num_models,
                    "num_gpus": num_gpus,
                    "num_methods": num_methods,
                },
            }
            torch.save(best_state, os.path.join(args.output_dir, "best.pt"))
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print(f"Early stopping triggered at epoch {epoch}.")
                break

    if best_state is None:
        raise RuntimeError("Training did not produce a best checkpoint.")

    best_checkpoint_path = os.path.join(args.output_dir, "best.pt")
    best_state = torch.load(best_checkpoint_path, map_location=device)
    model.load_state_dict(best_state["model_state_dict"])
    test_metrics = evaluate(
        model,
        test_loader,
        device=device,
        num_models=num_models,
        num_gpus=num_gpus,
        num_methods=num_methods,
    )

    summary = {
        "best_epoch": best_state["epoch"],
        "best_val_composite_f1": best_state["best_val_composite_f1"],
        "test_metrics": test_metrics,
        "history": history,
    }
    with open(os.path.join(args.output_dir, "train_summary.json"), "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    print("Training finished.")
    print(json.dumps({"best_val_composite_f1": best_score, "test_metrics": test_metrics}, indent=2))


if __name__ == "__main__":
    main()
