import numpy as np
import torch

from src.model import (HIDDEN, MLP, N_GROUPS, N_PARAMS, NEURON_GROUP, evaluate_population, from_vector,
                       init_population, population_logits, to_vector)


def test_vector_round_trip_is_exact():
    model = MLP()
    vec = to_vector(model)
    assert vec.shape == (N_PARAMS,) == (sum(p.numel() for p in model.parameters()),)
    assert np.array_equal(to_vector(from_vector(vec)), vec)


def test_batched_forward_matches_module():
    pop = init_population(np.random.default_rng(0), 5)
    pop += np.random.default_rng(1).normal(0, 0.1, pop.shape).astype(np.float32)  # non-zero biases too
    X = torch.randn(20, 64)
    batched = population_logits(torch.from_numpy(pop), X)
    for i in range(5):
        with torch.no_grad():
            assert torch.allclose(batched[i], from_vector(pop[i])(X), atol=1e-5)


def test_evaluate_population_shapes_and_ranges():
    pop = init_population(np.random.default_rng(0), 7)
    loss, acc = evaluate_population(pop, torch.randn(30, 64), torch.randint(0, 10, (30,)))
    assert loss.shape == acc.shape == (7,)
    assert np.all(np.isfinite(loss)) and np.all((acc >= 0) & (acc <= 1))


def test_neuron_groups_cover_every_hidden_unit():
    counts = np.bincount(NEURON_GROUP, minlength=N_GROUPS)
    assert counts.sum() == N_PARAMS
    assert np.all(counts[:HIDDEN] == 64 + 1 + 10)  # incoming weights + bias + outgoing weights
    assert counts[HIDDEN] == 10                     # output biases
