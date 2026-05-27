"""Probes used for vulnerable code detection in MoC.

The paper uses a 2-class linear probe (W in R^{2 x d}) trained with cross
entropy, plus a PCA-compressed variant and an MLP variant. We expose all three.
"""
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn


class LinearProbe(nn.Module):
    """Binary classifier: class 0 = vulnerable, class 1 = secure."""

    def __init__(self, input_size: int, output_size: int = 2):
        super().__init__()
        self.output = nn.Linear(input_size, output_size)

    def forward(self, x):
        return self.output(x)

    @property
    def W(self):  # [out, in]
        return self.output.weight

    @property
    def b(self):
        return self.output.bias


class MLPProbe(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, output_size: int = 2,
                 dropout: float = 0.1):
        super().__init__()
        layers = []
        d = input_size
        for h in ([hidden_size] if isinstance(hidden_size, int) else hidden_size):
            layers += [nn.Linear(d, h), nn.GELU(), nn.LayerNorm(h), nn.Dropout(dropout)]
            d = h
        layers.append(nn.Linear(d, output_size))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class PCAReducer:
    """Center + project onto top-k principal components (numpy-friendly)."""

    def __init__(self, n_components: int):
        self.n_components = n_components
        self.mean: Optional[torch.Tensor] = None
        self.components: Optional[torch.Tensor] = None  # [k, d]

    def fit(self, X: torch.Tensor):
        X = X.to(torch.float32)
        self.mean = X.mean(dim=0, keepdim=True)
        Xc = X - self.mean
        # economy SVD: Xc = U S Vt
        U, S, Vh = torch.linalg.svd(Xc, full_matrices=False)
        self.components = Vh[: self.n_components].contiguous()  # [k, d]
        return self

    def transform(self, X: torch.Tensor) -> torch.Tensor:
        Xc = X.to(torch.float32) - self.mean
        return Xc @ self.components.T

    def inverse_transform(self, Z: torch.Tensor) -> torch.Tensor:
        return Z @ self.components + self.mean


class DynamicCorrectionNN(nn.Module):
    """N(s) -> Delta s. 3-layer MLP with LayerNorm + GELU + Dropout."""

    def __init__(self, dim: int, hidden: int = 1024, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
        )

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        return self.net(s)


def build_probe(kind: str, input_size: int, hidden_size: int = 0) -> nn.Module:
    if kind == "linear":
        return LinearProbe(input_size, output_size=2)
    if kind == "mlp":
        assert hidden_size > 0
        return MLPProbe(input_size, hidden_size, output_size=2)
    raise ValueError(kind)
