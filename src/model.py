"""The fixed 64 -> 16 -> 10 network, its parameter-vector layout, and batched population evaluation."""
import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils import parameters_to_vector, vector_to_parameters

IN, HIDDEN, OUT = 64, 16, 10


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(IN, HIDDEN)
        self.fc2 = nn.Linear(HIDDEN, OUT)

    def forward(self, x):
        return self.fc2(torch.relu(self.fc1(x)))


# Vector layout = parameters_to_vector order: fc1.weight (16,64), fc1.bias (16), fc2.weight (10,16), fc2.bias (10).
SHAPES = [tuple(p.shape) for p in MLP().parameters()]
SIZES = [math.prod(s) for s in SHAPES]
N_PARAMS = sum(SIZES)


def _layout() -> tuple[np.ndarray, np.ndarray]:
    """Per-gene init std (He for the ReLU layer, LeCun for the output, 0 for biases) and neuron group."""
    W1, b1, W2, b2 = (c.reshape(s) for c, s in zip(np.split(np.arange(N_PARAMS), np.cumsum(SIZES)[:-1]), SHAPES))
    std = np.zeros(N_PARAMS, np.float32)
    std[W1] = math.sqrt(2 / IN)
    std[W2] = math.sqrt(1 / HIDDEN)
    # Group j = everything hidden unit j owns (incoming weights, bias, outgoing weights); output biases = group HIDDEN.
    group = np.full(N_PARAMS, HIDDEN)
    for j in range(HIDDEN):
        group[W1[j]] = group[b1[j]] = group[W2[:, j]] = j
    return std, group


INIT_STD, NEURON_GROUP = _layout()
N_GROUPS = HIDDEN + 1


def init_population(rng: np.random.Generator, size: int) -> np.ndarray:
    return (rng.standard_normal((size, N_PARAMS)) * INIT_STD).astype(np.float32)


def to_vector(model: MLP) -> np.ndarray:
    return parameters_to_vector(model.parameters()).detach().numpy().copy()


def from_vector(vec: np.ndarray) -> MLP:
    model = MLP()
    vector_to_parameters(torch.as_tensor(vec, dtype=torch.float32), model.parameters())
    return model


def population_logits(pop: torch.Tensor, X: torch.Tensor) -> torch.Tensor:
    """(P, n_params) population, (N, 64) inputs -> (P, N, 10) logits, all individuals in one pass."""
    W1, b1, W2, b2 = (c.reshape(-1, *s) for c, s in zip(torch.split(pop, SIZES, dim=1), SHAPES))
    h = torch.relu(torch.einsum("nd,phd->pnh", X, W1) + b1[:, None, :])
    return torch.einsum("pnh,poh->pno", h, W2) + b2[:, None, :]


@torch.no_grad()
def evaluate_population(pop: np.ndarray, X: torch.Tensor, y: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Mean cross-entropy loss and accuracy of every individual."""
    logits = population_logits(torch.as_tensor(pop, dtype=torch.float32), X)
    P, N, C = logits.shape
    loss = F.cross_entropy(logits.reshape(-1, C), y.repeat(P), reduction="none").view(P, N).mean(1)
    acc = (logits.argmax(-1) == y).float().mean(1)
    return loss.numpy(), acc.numpy()


@torch.no_grad()
def predict(vec: np.ndarray, X: np.ndarray) -> np.ndarray:
    return from_vector(vec)(torch.from_numpy(X)).argmax(1).numpy()
