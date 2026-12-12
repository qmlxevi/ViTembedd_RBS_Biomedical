r"""One training loop for every model (ViT and heads).

* loss: cross-entropy on 2 logits;
* optimiser: AdamW. Weight decay is applied to weight matrices only - never to
  biases, LayerNorm parameters, embeddings or RBS angles (decaying an angle has no
  geometric meaning: it pulls the circuit towards the identity);
* model selection: the epoch with the best validation criterion (``loss`` =
  validation cross-entropy, or ``auc``) is restored at the end; training stops
  after ``patience`` epochs without improvement;
* the test set is never seen here.
"""
from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn
from sklearn.metrics import roc_auc_score

__all__ = ["FitConfig", "FitResult", "fit", "predict_proba", "seed_everything"]


@dataclass
class FitConfig:
    """Optimisation settings (defaults: the article's AdamW settings)."""

    lr: float = 3e-4
    weight_decay: float = 0.01
    eps: float = 1e-8
    batch_size: int = 16
    max_epochs: int = 50
    patience: int = 10
    select_on: str = "loss"          # "loss" or "auc"
    grad_clip: float | None = None
    seed: int = 0

    @classmethod
    def from_dict(cls, d: dict | None) -> "FitConfig":
        d = dict(d or {})
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


@dataclass
class FitResult:
    best_epoch: int
    best_score: float
    epochs_run: int
    seconds: float
    history: list = field(default_factory=list)


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and PyTorch (CPU and CUDA)."""
    import random

    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _param_groups(model: nn.Module, weight_decay: float):
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_matrix = p.ndim >= 2 and not name.endswith(("pos", "cls"))
        (decay if is_matrix else no_decay).append(p)
    return [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]


@torch.no_grad()
def predict_proba(model: nn.Module, x: torch.Tensor, device="cpu", batch_size: int = 256) -> np.ndarray:
    """P(class 1) for every row of ``x`` (model in eval mode)."""
    model.eval()
    out = []
    for i in range(0, len(x), batch_size):
        logits = model(x[i:i + batch_size].to(device))
        out.append(torch.softmax(logits.float(), dim=1)[:, 1].cpu())
    return torch.cat(out).numpy()


def _val_score(model, xv, yv, device, select_on) -> float:
    p = predict_proba(model, xv, device)
    yv_np = yv.cpu().numpy()
    if select_on == "auc":
        return roc_auc_score(yv_np, p) if len(np.unique(yv_np)) > 1 else 0.5
    eps = 1e-7
    loss = -np.mean(yv_np * np.log(p + eps) + (1 - yv_np) * np.log(1 - p + eps))
    return -loss                                    # higher is better


def fit(model: nn.Module, x_train: torch.Tensor, y_train: torch.Tensor, x_val: torch.Tensor,
        y_val: torch.Tensor, cfg: FitConfig, device="cpu") -> FitResult:
    """Train ``model`` in place with early stopping on the validation set."""
    seed_everything(cfg.seed)
    model.to(device)
    opt = torch.optim.AdamW(_param_groups(model, cfg.weight_decay), lr=cfg.lr, eps=cfg.eps)
    loss_fn = nn.CrossEntropyLoss()
    n = len(x_train)
    gen = torch.Generator().manual_seed(cfg.seed)
    best, best_state, best_epoch, wait, history = -math.inf, None, 0, 0, []
    start = time.perf_counter()
    epoch = 0
    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        perm = torch.randperm(n, generator=gen)
        total = 0.0
        for i in range(0, n, cfg.batch_size):
            idx = perm[i:i + cfg.batch_size]
            if len(idx) < 2 and n > 2:
                continue
            xb, yb = x_train[idx].to(device), y_train[idx].to(device)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)
            loss.backward()
            if cfg.grad_clip:
                nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            total += loss.item() * len(idx)
        score = _val_score(model, x_val, y_val, device, cfg.select_on)
        history.append({"epoch": epoch, "train_loss": total / n, "val_score": score})
        if score > best + 1e-9:
            best, best_epoch, wait = score, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            wait += 1
            if wait >= cfg.patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return FitResult(best_epoch, float(best), epoch, time.perf_counter() - start, history)
