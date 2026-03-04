#!/usr/bin/env python3
from typing import Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


class TraceWindowDataset(Dataset):
    def __init__(self, npz_path: str, split: str = "train"):
        if split not in {"train", "val", "test"}:
            raise ValueError("split must be one of: train, val, test")
        data = np.load(npz_path, allow_pickle=False)

        self.x = data[f"X_{split}"].astype(np.float32)
        self.y_model = data[f"y_model_{split}"].astype(np.int64)
        self.y_gpu = data[f"y_gpu_{split}"].astype(np.int64)
        self.y_method = data[f"y_method_{split}"].astype(np.int64)

        if len(self.x) != len(self.y_model) or len(self.x) != len(self.y_gpu) or len(self.x) != len(self.y_method):
            raise RuntimeError("Feature and label lengths do not match in NPZ file")

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        sequence = self.x[idx]
        tensor = torch.from_numpy(sequence).transpose(0, 1).contiguous()
        return (
            tensor,
            torch.tensor(self.y_model[idx], dtype=torch.long),
            torch.tensor(self.y_gpu[idx], dtype=torch.long),
            torch.tensor(self.y_method[idx], dtype=torch.long),
        )


def create_dataloaders(
    npz_path: str,
    batch_size: int = 64,
    num_workers: int = 0,
    pin_memory: bool = False,
):
    train_set = TraceWindowDataset(npz_path=npz_path, split="train")
    val_set = TraceWindowDataset(npz_path=npz_path, split="val")
    test_set = TraceWindowDataset(npz_path=npz_path, split="test")

    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return train_loader, val_loader, test_loader
