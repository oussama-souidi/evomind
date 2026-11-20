"""Backpropagation baseline: same network, Adam, mini-batches, validation-based early stopping."""
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from src.data import Splits
from src.model import MLP, to_vector

BACKWARD_COST = 2  # a backward pass costs ~2x a forward pass, so one epoch = 3 * n_train sample forwards


@dataclass
class BPConfig:
    epochs: int = 50
    lr: float = 1e-3
    batch_size: int = 32
    patience: int = 10
    seed: int = 0

    def __post_init__(self):
        if self.epochs < 1 or self.lr <= 0 or self.batch_size < 1 or self.patience < 1:
            raise ValueError("epochs, batch_size and patience must be >= 1 and lr > 0")


def run_backprop(cfg: BPConfig, s: Splits, callback=None) -> tuple[list[dict], np.ndarray]:
    torch.manual_seed(cfg.seed)
    gen = torch.Generator().manual_seed(cfg.seed)
    X, y = torch.from_numpy(s.X_train), torch.from_numpy(s.y_train)
    Xv, yv = torch.from_numpy(s.X_val), torch.from_numpy(s.y_val)
    model = MLP()
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    start, compute = time.perf_counter(), 0
    history, best_val, best_vec, wait = [], -1.0, None, 0

    for epoch in range(cfg.epochs + 1):
        if epoch > 0:
            model.train()
            for idx in torch.randperm(len(y), generator=gen).split(cfg.batch_size):
                opt.zero_grad()
                F.cross_entropy(model(X[idx]), y[idx]).backward()
                opt.step()
            compute += (1 + BACKWARD_COST) * len(y)

        with torch.no_grad():
            logits = model(X)
            train_loss = F.cross_entropy(logits, y).item()
            train_acc = (logits.argmax(1) == y).float().mean().item()
            val_acc = (model(Xv).argmax(1) == yv).float().mean().item()
        if val_acc > best_val:
            best_val, best_vec, wait = val_acc, to_vector(model), 0
        else:
            wait += 1
        row = {"step": epoch, "train_loss": train_loss, "train_acc": train_acc, "val_acc": val_acc,
               "compute": compute, "time": time.perf_counter() - start}
        history.append(row)
        if callback:
            callback(row)
        if wait >= cfg.patience:
            break
    return history, best_vec
