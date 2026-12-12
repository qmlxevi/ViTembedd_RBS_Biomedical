r"""Classification heads that sit on top of (PCA-reduced) ViT embeddings.

All heads map a batch of ``k`` features to 2 logits, so they are interchangeable in
the training loop and in the experiment configuration.

``QOPCHead`` - the paper's model (Eqs. 8-11)
    :math:`z \mapsto \hat z = z/\lVert z\rVert \mapsto y = P U(\theta)\hat z
    \mapsto \text{logits} = W f(y) + b`, with ``f(y) = y`` (amplitude read-out) or
    ``f(y) = y^2`` (probability read-out). Parameters: ``(2k-1-h)h/2`` angles plus
    ``2h + 2`` in the linear layer.

``LinearHead`` - logistic regression on the same features, the classical reference
    head (with amplitude read-out and ``h = k``, ``QOPCHead`` on unit-normalised inputs
    spans the same functions).

``MLPHead`` - a one-hidden-layer perceptron *without* normalisation in the hidden
    layer (a LayerNorm on a 2-unit hidden layer collapses it to one bit).
"""
from __future__ import annotations

from typing import Any

import torch
from torch import nn

from ..quantum.layer import QOPCLayer
from ..quantum.loaders import normalize_rows

__all__ = ["QOPCHead", "LinearHead", "MLPHead", "build_head", "count_parameters"]


def count_parameters(module: nn.Module) -> int:
    """Number of trainable scalar parameters."""
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


class QOPCHead(nn.Module):
    """PCA scores -> unit vector -> RBS pyramid (k -> h) -> linear (h -> 2).

    Args:
        k: Number of input features (qubits).
        h: Number of read-out wires.
        readout: ``"amplitude"`` (paper) or ``"probability"`` (measurable).
        backend: Simulator used in the forward pass (``"unary"`` for training).
        layout: Gate layout name.
        shots: Shots per input at evaluation time (probability read-out only).
        append_norm: Also give the linear layer ``log(1 + ||z||)``, the information
            Eq. 8 removes. Off by default.
        bias_wire: Append a constant feature 1 before loading (``k + 1`` qubits).
            With probability read-out this restores the linear terms that
            squaring removes: ``(u . [z; c])^2`` contains ``2 c u_c (u_z . z)``.
        init: Angle initialisation (``"uniform"`` or ``"small"``).
    """

    def __init__(self, k: int, h: int, readout: str = "amplitude", backend: str = "unary",
                 layout: str = "pyramid", shots: int | None = None, append_norm: bool = False,
                 init: str = "uniform", bias_wire: bool = False, **layer_kwargs: Any) -> None:
        super().__init__()
        self.bias_wire = bias_wire
        self.circuit = QOPCLayer(k + int(bias_wire), h, layout=layout, backend=backend, readout=readout,
                                 normalize=True, shots=shots, init=init, **layer_kwargs)
        self.append_norm = append_norm
        self.linear = nn.Linear(h + int(append_norm), 2)

    def features(self, z: torch.Tensor) -> torch.Tensor:
        """Read-out features fed to the linear layer."""
        f = self.circuit(torch.cat([z, torch.ones_like(z[:, :1])], 1) if self.bias_wire else z)
        if self.append_norm:
            f = torch.cat([f, torch.log1p(z.norm(dim=1, keepdim=True))], dim=1)
        return f

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.linear(self.features(z))


class LinearHead(nn.Module):
    """Logistic regression on ``k`` features; optionally on unit-normalised inputs."""

    def __init__(self, k: int, normalize: bool = False) -> None:
        super().__init__()
        self.normalize = normalize
        self.linear = nn.Linear(k, 2)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.linear(normalize_rows(z) if self.normalize else z)


class MLPHead(nn.Module):
    """``k -> hidden -> 2`` with GELU and dropout, no normalisation layer."""

    def __init__(self, k: int, hidden: int = 16, dropout: float = 0.1) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(k, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, 2))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


def build_head(spec: dict[str, Any], k: int) -> nn.Module:
    """Instantiate a head from a configuration entry.

    ``spec["type"]`` is ``"qopc"``, ``"linear"`` or ``"mlp"``; the other keys are the
    constructor arguments (``h`` for QOPC, ``hidden`` for the MLP, ...).
    """
    kind = spec["type"]
    kwargs = {key: val for key, val in spec.items() if key not in ("type", "k", "name", "pca", "features")}
    if kind == "qopc":
        return QOPCHead(k, **kwargs)
    if kind == "linear":
        return LinearHead(k, **kwargs)
    if kind == "mlp":
        return MLPHead(k, **kwargs)
    raise ValueError(f"unknown head type {kind!r}")
