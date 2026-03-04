#!/usr/bin/env python3
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock1D(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 7, dropout: float = 0.1):
        super().__init__()
        padding = kernel_size // 2
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=kernel_size, padding=padding, bias=False)
        self.bn1 = nn.BatchNorm1d(channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=kernel_size, padding=padding, bias=False)
        self.bn2 = nn.BatchNorm1d(channels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = F.gelu(out)
        out = self.dropout(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out = out + residual
        return F.gelu(out)


class TraceResNetBackbone(nn.Module):
    def __init__(self, in_channels: int, hidden_dim: int = 128, num_blocks: int = 4, dropout: float = 0.1):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, hidden_dim, kernel_size=9, padding=4, bias=False),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
        )
        self.blocks = nn.Sequential(
            *[ResidualBlock1D(channels=hidden_dim, kernel_size=7, dropout=dropout) for _ in range(num_blocks)]
        )
        self.pool = nn.AdaptiveAvgPool1d(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        h = self.blocks(h)
        h = self.pool(h).squeeze(-1)
        return h


class MultiTaskTraceClassifier(nn.Module):
    def __init__(
        self,
        in_channels: int,
        num_models: int,
        num_gpus: int,
        num_methods: int,
        hidden_dim: int = 128,
        num_blocks: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.backbone = TraceResNetBackbone(
            in_channels=in_channels,
            hidden_dim=hidden_dim,
            num_blocks=num_blocks,
            dropout=dropout,
        )
        self.dropout = nn.Dropout(dropout)
        self.model_head = nn.Linear(hidden_dim, num_models)
        self.gpu_head = nn.Linear(hidden_dim, num_gpus)
        self.method_head = nn.Linear(hidden_dim, num_methods)

    def forward(self, x: torch.Tensor):
        embedding = self.backbone(x)
        embedding = self.dropout(embedding)
        return {
            "embedding": embedding,
            "model_logits": self.model_head(embedding),
            "gpu_logits": self.gpu_head(embedding),
            "method_logits": self.method_head(embedding),
        }
