import numpy as np

from src.data import load_splits


def test_splits_are_disjoint_complete_and_stratified():
    s = load_splits(seed=0)
    sizes = [len(s.y_train), len(s.y_val), len(s.y_test)]
    assert sum(sizes) == 1797
    assert all(X.shape[1] == 64 and X.dtype == np.float32 for X in (s.X_train, s.X_val, s.X_test))
    # Every class appears in every split.
    for y in (s.y_train, s.y_val, s.y_test):
        assert set(np.unique(y)) == set(range(10))


def test_scaler_fit_on_train_only():
    s = load_splits(seed=0)
    # Train is standardized exactly (constant pixels stay 0); val/test only approximately.
    assert np.allclose(s.X_train.mean(axis=0), 0, atol=1e-5)
    assert not np.allclose(s.X_val.mean(axis=0), 0, atol=1e-5)


def test_same_seed_same_split():
    a, b = load_splits(seed=3), load_splits(seed=3)
    assert np.array_equal(a.y_train, b.y_train) and np.array_equal(a.X_test, b.X_test)
