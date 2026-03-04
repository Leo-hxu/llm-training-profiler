#!/usr/bin/env python3
import argparse
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import torch

from models import MultiTaskTraceClassifier
from trace_dataset import create_dataloaders

try:
    from sklearn.manifold import TSNE
except Exception:
    TSNE = None


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate trained trace classifier and plot analysis figures.")
    parser.add_argument("--dataset", type=str, default="trace_ml/data/trace_dataset.npz")
    parser.add_argument("--metadata", type=str, default="trace_ml/data/metadata.json")
    parser.add_argument("--checkpoint", type=str, default="trace_ml/ckpts/best.pt")
    parser.add_argument("--output-dir", type=str, default="trace_ml/plots")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--max-points", type=int, default=2000)
    return parser.parse_args()


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> np.ndarray:
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    for true_label, pred_label in zip(y_true, y_pred):
        matrix[true_label, pred_label] += 1
    return matrix


def plot_confusion(cm: np.ndarray, labels, title: str, output_path: str):
    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    fig.colorbar(image, ax=ax)
    ax.set(
        xticks=np.arange(cm.shape[1]),
        yticks=np.arange(cm.shape[0]),
        xticklabels=labels,
        yticklabels=labels,
        ylabel="True label",
        xlabel="Predicted label",
        title=title,
    )
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right", rotation_mode="anchor")
    thresh = cm.max() / 2.0 if cm.size else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], "d"), ha="center", va="center", color="white" if cm[i, j] > thresh else "black")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def pca_2d(x: np.ndarray) -> np.ndarray:
    centered = x - x.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    components = vt[:2]
    return centered @ components.T


def scatter_plot(points: np.ndarray, labels: np.ndarray, id_to_label: dict, title: str, output_path: str):
    fig, ax = plt.subplots(figsize=(7, 6))
    unique_ids = sorted(np.unique(labels).tolist())
    for label_id in unique_ids:
        mask = labels == label_id
        ax.scatter(points[mask, 0], points[mask, 1], s=10, alpha=0.7, label=id_to_label[str(label_id)] if str(label_id) in id_to_label else str(label_id))
    ax.set_title(title)
    ax.set_xlabel("Dim-1")
    ax.set_ylabel("Dim-2")
    ax.legend(markerscale=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    with open(args.metadata, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    _, val_loader, test_loader = create_dataloaders(
        npz_path=args.dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    loader = test_loader if args.split == "test" else val_loader

    checkpoint = torch.load(args.checkpoint, map_location=device)
    config = checkpoint["config"]
    model = MultiTaskTraceClassifier(
        in_channels=config["in_channels"],
        num_models=config["num_models"],
        num_gpus=config["num_gpus"],
        num_methods=config["num_methods"],
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    all_embeddings = []
    y_model_true, y_model_pred = [], []
    y_gpu_true, y_gpu_pred = [], []
    y_method_true, y_method_pred = [], []

    with torch.no_grad():
        for x, y_model, y_gpu, y_method in loader:
            x = x.to(device)
            out = model(x)
            all_embeddings.append(out["embedding"].cpu().numpy())

            y_model_true.append(y_model.numpy())
            y_gpu_true.append(y_gpu.numpy())
            y_method_true.append(y_method.numpy())
            y_model_pred.append(out["model_logits"].argmax(dim=1).cpu().numpy())
            y_gpu_pred.append(out["gpu_logits"].argmax(dim=1).cpu().numpy())
            y_method_pred.append(out["method_logits"].argmax(dim=1).cpu().numpy())

    if not all_embeddings:
        raise RuntimeError(f"No samples found in {args.split} split.")

    embedding = np.concatenate(all_embeddings, axis=0)
    y_model_true = np.concatenate(y_model_true)
    y_gpu_true = np.concatenate(y_gpu_true)
    y_method_true = np.concatenate(y_method_true)
    y_model_pred = np.concatenate(y_model_pred)
    y_gpu_pred = np.concatenate(y_gpu_pred)
    y_method_pred = np.concatenate(y_method_pred)

    cm_model = confusion_matrix(y_model_true, y_model_pred, num_classes=config["num_models"])
    cm_gpu = confusion_matrix(y_gpu_true, y_gpu_pred, num_classes=config["num_gpus"])
    cm_method = confusion_matrix(y_method_true, y_method_pred, num_classes=config["num_methods"])

    id_to_model = metadata["labels"]["id_to_model"]
    id_to_gpu = metadata["labels"]["id_to_gpu"]
    id_to_method = metadata["labels"]["id_to_method"]

    plot_confusion(
        cm_model,
        [id_to_model[str(i)] for i in range(config["num_models"])],
        f"Model Confusion ({args.split})",
        os.path.join(args.output_dir, f"cm_model_{args.split}.png"),
    )
    plot_confusion(
        cm_gpu,
        [id_to_gpu[str(i)] for i in range(config["num_gpus"])],
        f"GPU Confusion ({args.split})",
        os.path.join(args.output_dir, f"cm_gpu_{args.split}.png"),
    )
    plot_confusion(
        cm_method,
        [id_to_method[str(i)] for i in range(config["num_methods"])],
        f"Method Confusion ({args.split})",
        os.path.join(args.output_dir, f"cm_method_{args.split}.png"),
    )

    acc_model = float((y_model_true == y_model_pred).mean())
    acc_gpu = float((y_gpu_true == y_gpu_pred).mean())
    acc_method = float((y_method_true == y_method_pred).mean())

    if embedding.shape[0] > args.max_points:
        selected = np.random.RandomState(42).choice(embedding.shape[0], size=args.max_points, replace=False)
        embedding = embedding[selected]
        y_model_true = y_model_true[selected]
        y_gpu_true = y_gpu_true[selected]
        y_method_true = y_method_true[selected]

    pca_points = pca_2d(embedding)
    scatter_plot(
        pca_points,
        y_model_true,
        id_to_model,
        f"PCA by Model ({args.split})",
        os.path.join(args.output_dir, f"pca_model_{args.split}.png"),
    )
    scatter_plot(
        pca_points,
        y_gpu_true,
        id_to_gpu,
        f"PCA by GPU ({args.split})",
        os.path.join(args.output_dir, f"pca_gpu_{args.split}.png"),
    )
    scatter_plot(
        pca_points,
        y_method_true,
        id_to_method,
        f"PCA by Method ({args.split})",
        os.path.join(args.output_dir, f"pca_method_{args.split}.png"),
    )

    if TSNE is not None and embedding.shape[0] >= 30:
        tsne_points = TSNE(n_components=2, random_state=42, init="pca", learning_rate="auto", perplexity=30).fit_transform(embedding)
        scatter_plot(
            tsne_points,
            y_model_true,
            id_to_model,
            f"t-SNE by Model ({args.split})",
            os.path.join(args.output_dir, f"tsne_model_{args.split}.png"),
        )
        scatter_plot(
            tsne_points,
            y_gpu_true,
            id_to_gpu,
            f"t-SNE by GPU ({args.split})",
            os.path.join(args.output_dir, f"tsne_gpu_{args.split}.png"),
        )
        scatter_plot(
            tsne_points,
            y_method_true,
            id_to_method,
            f"t-SNE by Method ({args.split})",
            os.path.join(args.output_dir, f"tsne_method_{args.split}.png"),
        )

    summary = {
        "split": args.split,
        "num_samples": int(len(y_model_pred)),
        "acc_model": acc_model,
        "acc_gpu": acc_gpu,
        "acc_method": acc_method,
    }
    with open(os.path.join(args.output_dir, f"eval_summary_{args.split}.json"), "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    print("Evaluation artifacts saved to:", args.output_dir)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
