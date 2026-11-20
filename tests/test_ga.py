import json
import math

import numpy as np
import pytest

from src.backprop import BPConfig
from src.data import load_splits
from src.ga import GAConfig, crossover, mutate, run_ga, sigma_at, tournament_select
from src.model import NEURON_GROUP, N_PARAMS
from src.random_search import RSConfig
from src.run_experiment import load_runs, run

RNG = lambda: np.random.default_rng(0)


@pytest.fixture(scope="module")
def splits():
    return load_splits(0)


def test_tournament_returns_valid_indices_and_favors_fitter():
    fitness = np.arange(10.0)
    idx = tournament_select(RNG(), fitness, 1000, 3)
    assert idx.min() >= 0 and idx.max() < 10
    assert fitness[idx].mean() > fitness.mean()
    assert np.all(tournament_select(RNG(), fitness, 50, 10) >= 0)  # k = pop_size still works


def test_full_size_tournament_always_picks_best():
    k = 200  # with replacement, 200 draws from 10 contain the best with near-certainty
    assert np.all(tournament_select(RNG(), np.arange(10.0), 50, k) == 9)


def test_one_point_crossover_is_prefix_of_a_then_suffix_of_b():
    a, b = np.zeros((20, N_PARAMS), np.float32), np.ones((20, N_PARAMS), np.float32)
    child = crossover(RNG(), a, b, "one_point", prob=1.0)
    assert child.shape == a.shape
    for row in child:
        cut = int(row.argmax())
        assert 0 < cut < N_PARAMS and np.all(row[:cut] == 0) and np.all(row[cut:] == 1)


def test_neuron_crossover_keeps_each_neuron_from_one_parent():
    a, b = np.zeros((20, N_PARAMS), np.float32), np.ones((20, N_PARAMS), np.float32)
    child = crossover(RNG(), a, b, "neuron", prob=1.0)
    for row in child:
        for g in np.unique(NEURON_GROUP):
            assert len(np.unique(row[NEURON_GROUP == g])) == 1
    assert 0 < child.mean() < 1  # mixes both parents


def test_no_crossover_and_zero_probability_copy_parent_a():
    a, b = np.zeros((5, N_PARAMS), np.float32), np.ones((5, N_PARAMS), np.float32)
    assert np.all(crossover(RNG(), a, b, "none", prob=1.0) == 0)
    assert np.all(crossover(RNG(), a, b, "neuron", prob=0.0) == 0)


def test_mutation_keeps_shape_and_respects_rate():
    pop = np.zeros((10, N_PARAMS), np.float32)
    assert np.array_equal(mutate(RNG(), pop, 0.0, 0.1), pop)
    full = mutate(RNG(), pop, 1.0, 0.1)
    assert full.shape == pop.shape and full.dtype == np.float32 and np.all(full != 0)
    assert 0.03 < (mutate(RNG(), pop, 0.05, 0.1) != 0).mean() < 0.07


def test_sigma_decays_from_start_to_end():
    cfg = GAConfig(generations=10, sigma_start=0.1, sigma_end=0.01)
    assert math.isclose(sigma_at(cfg, 1), 0.1) and math.isclose(sigma_at(cfg, 10), 0.01)


@pytest.mark.parametrize("bad", [dict(pop_size=1), dict(n_elite=100), dict(crossover="two_point"),
                                 dict(mutation_rate=1.5), dict(sigma_end=0), dict(tournament_size=0)])
def test_invalid_ga_settings_raise(bad):
    with pytest.raises(ValueError):
        GAConfig(**bad)


def test_ga_loop_keeps_size_elites_and_finite_metrics(splits):
    cfg = GAConfig(pop_size=20, generations=15, n_elite=2)
    history, best = run_ga(cfg, splits)
    assert len(history) == 16 and best.shape == (N_PARAMS,)
    losses = [r["train_loss"] for r in history]
    # Elites survive unchanged, so the best training loss can never get worse.
    assert all(b <= a + 1e-6 for a, b in zip(losses, losses[1:]))
    assert history[-1]["compute"] == 20 * 16 * len(splits.y_train)
    assert all(np.isfinite(v) for r in history for v in r.values())


def test_ga_same_seed_is_reproducible(splits):
    cfg = GAConfig(pop_size=10, generations=5, seed=7)
    assert np.array_equal(run_ga(cfg, splits)[1], run_ga(cfg, splits)[1])


@pytest.mark.parametrize("method,cfg", [("ga", GAConfig(pop_size=10, generations=3)),
                                        ("random", RSConfig(pop_size=10, generations=3)),
                                        ("backprop", BPConfig(epochs=3))])
def test_run_saves_results(tmp_path, splits, method, cfg):
    history, final, _ = run(method, cfg, splits, out_dir=tmp_path / method, tags={"study": "t"})
    assert set(json.loads((tmp_path / method / "config.json").read_text())) >= {"method", "seed", "study"}
    assert 0 <= final["test_acc"] <= 1 and final["total_compute"] == history[-1]["compute"]
    assert len(load_runs(tmp_path)) == 1


def test_backprop_learns(splits):
    _, final, _ = run("backprop", BPConfig(epochs=10), splits)
    assert final["val_acc"] > 0.9
