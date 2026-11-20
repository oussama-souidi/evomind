"""Random-search baseline: same initialization and evaluation budget as the GA, no selection or variation."""
import time
from dataclasses import dataclass

import numpy as np
import torch

from src.data import Splits
from src.model import evaluate_population, init_population


@dataclass
class RSConfig:
    pop_size: int = 100      # individuals sampled per step (matches GA population)
    generations: int = 300   # steps after the initial batch (matches GA generations)
    seed: int = 0

    def __post_init__(self):
        if self.pop_size < 1 or self.generations < 0:
            raise ValueError("pop_size must be >= 1 and generations >= 0")


def run_random_search(cfg: RSConfig, s: Splits, callback=None) -> tuple[list[dict], np.ndarray]:
    rng = np.random.default_rng(cfg.seed)
    X, y = torch.from_numpy(s.X_train), torch.from_numpy(s.y_train)
    Xv, yv = torch.from_numpy(s.X_val), torch.from_numpy(s.y_val)
    start = time.perf_counter()
    history, best_loss, best_acc, best, best_val, best_vec = [], np.inf, 0.0, None, -1.0, None

    for step in range(cfg.generations + 1):
        batch = init_population(rng, cfg.pop_size)
        loss, acc = evaluate_population(batch, X, y)
        i = int(loss.argmin())
        if loss[i] < best_loss:
            best_loss, best_acc, best = float(loss[i]), float(acc[i]), batch[i].copy()
            val_acc = float(evaluate_population(best[None], Xv, yv)[1][0])
            if val_acc > best_val:
                best_val, best_vec = val_acc, best
        row = {"step": step, "train_loss": best_loss, "mean_loss": float(loss.mean()), "train_acc": best_acc,
               "val_acc": val_acc, "compute": (step + 1) * cfg.pop_size * len(y), "time": time.perf_counter() - start}
        history.append(row)
        if callback:
            callback(row)
    return history, best_vec
