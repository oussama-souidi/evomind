"""Hand-written Genetic Algorithm over the network's weight vector.

Fitness = -(mean training cross-entropy), so higher is better everywhere.
"""
import time
from dataclasses import dataclass

import numpy as np
import torch

from src.data import Splits
from src.model import N_GROUPS, NEURON_GROUP, evaluate_population, init_population

CROSSOVERS = ("neuron", "one_point", "none")


@dataclass
class GAConfig:
    pop_size: int = 100
    generations: int = 300
    tournament_size: int = 3
    n_elite: int = 2
    crossover: str = "neuron"
    crossover_prob: float = 0.7
    mutation_rate: float = 0.05
    sigma_start: float = 0.1
    sigma_end: float = 0.01
    seed: int = 0

    def __post_init__(self):
        checks = {
            "pop_size must be >= 2": self.pop_size >= 2,
            "generations must be >= 1": self.generations >= 1,
            "tournament_size must be in [1, pop_size]": 1 <= self.tournament_size <= self.pop_size,
            "n_elite must be in [0, pop_size)": 0 <= self.n_elite < self.pop_size,
            f"crossover must be one of {CROSSOVERS}": self.crossover in CROSSOVERS,
            "crossover_prob must be in [0, 1]": 0 <= self.crossover_prob <= 1,
            "mutation_rate must be in [0, 1]": 0 <= self.mutation_rate <= 1,
            "sigma_start and sigma_end must be > 0": self.sigma_start > 0 and self.sigma_end > 0,
        }
        errors = [msg for msg, ok in checks.items() if not ok]
        if errors:
            raise ValueError("; ".join(errors))


def tournament_select(rng: np.random.Generator, fitness: np.ndarray, n: int, k: int) -> np.ndarray:
    """Indices of n winners, each the fittest of k individuals drawn at random."""
    entrants = rng.integers(0, len(fitness), (n, k))
    return entrants[np.arange(n), fitness[entrants].argmax(1)]


def crossover(rng: np.random.Generator, a: np.ndarray, b: np.ndarray, kind: str, prob: float) -> np.ndarray:
    """One child per (a, b) pair. Pairs that skip crossover (prob) return a copy of a."""
    n, d = a.shape
    if kind == "neuron":
        take_a = (rng.random((n, N_GROUPS)) < 0.5)[:, NEURON_GROUP]
    elif kind == "one_point":
        take_a = np.arange(d) < rng.integers(1, d, (n, 1))
    else:
        take_a = np.ones((n, d), bool)
    take_a |= (rng.random(n) >= prob)[:, None]
    return np.where(take_a, a, b)


def mutate(rng: np.random.Generator, pop: np.ndarray, rate: float, sigma: float) -> np.ndarray:
    """Add N(0, sigma) noise to each gene with probability rate."""
    mask = rng.random(pop.shape) < rate
    return (pop + mask * rng.normal(0, sigma, pop.shape)).astype(np.float32)


def sigma_at(cfg: GAConfig, gen: int) -> float:
    """Exponential decay from sigma_start (generation 1) to sigma_end (last generation)."""
    t = (gen - 1) / max(cfg.generations - 1, 1)
    return cfg.sigma_start * (cfg.sigma_end / cfg.sigma_start) ** t


def run_ga(cfg: GAConfig, s: Splits, callback=None, watch=None) -> tuple[list[dict], np.ndarray]:
    """Returns the per-generation history and the individual with the best validation accuracy seen.

    watch(gen, pop, loss), if given, sees the whole population each generation (used by the dashboard's inside view).
    """
    rng = np.random.default_rng(cfg.seed)
    X, y = torch.from_numpy(s.X_train), torch.from_numpy(s.y_train)
    Xv, yv = torch.from_numpy(s.X_val), torch.from_numpy(s.y_val)
    start = time.perf_counter()

    pop = init_population(rng, cfg.pop_size)
    loss, acc = evaluate_population(pop, X, y)
    compute = cfg.pop_size * len(y)
    history, best_val, best_vec = [], -1.0, None

    for gen in range(cfg.generations + 1):
        if gen > 0:
            fitness = -loss
            elites = pop[np.argsort(loss)[: cfg.n_elite]]
            n_children = cfg.pop_size - cfg.n_elite
            a = pop[tournament_select(rng, fitness, n_children, cfg.tournament_size)]
            b = pop[tournament_select(rng, fitness, n_children, cfg.tournament_size)]
            children = mutate(rng, crossover(rng, a, b, cfg.crossover, cfg.crossover_prob), cfg.mutation_rate, sigma_at(cfg, gen))
            pop = np.concatenate([elites, children])
            loss, acc = evaluate_population(pop, X, y)
            compute += cfg.pop_size * len(y)

        i = int(loss.argmin())
        val_acc = float(evaluate_population(pop[i : i + 1], Xv, yv)[1][0])
        if val_acc > best_val:
            best_val, best_vec = val_acc, pop[i].copy()
        row = {"step": gen, "train_loss": float(loss[i]), "mean_loss": float(loss.mean()), "train_acc": float(acc[i]),
               "val_acc": val_acc, "compute": compute, "time": time.perf_counter() - start}
        history.append(row)
        if callback:
            callback(row)
        if watch:
            watch(gen, pop, loss)
    return history, best_vec
