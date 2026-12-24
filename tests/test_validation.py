from __future__ import annotations

import math

import pytest

from validation import monte_carlo_resample, purged_k_fold, walk_forward


def test_walk_forward_has_nonoverlapping_purged_chronological_windows():
    windows = walk_forward(list(range(20)), train_size=6, test_size=3, step=3, purge=2)
    assert windows
    for train_start, test_start, test_end in windows:
        assert test_start - train_start == 6 + 2
        assert test_end - test_start == 3
        assert test_start > train_start
        assert test_end <= 20
    assert all(a[2] <= b[1] for a, b in zip(windows, windows[1:]))


def test_purged_k_fold_keeps_test_and_train_disjoint_and_adjacent_purged():
    folds = purged_k_fold(20, folds=4, purge=2)
    assert len(folds) == 4
    for train, test in folds:
        assert not set(train) & set(test)
        assert max(train) < min(test) or max(train) > max(test)
        assert min(test) - max(train) <= 3


def test_monte_carlo_is_deterministic_and_rejects_empty_samples():
    first = monte_carlo_resample([-1, 2, 3.5], iterations=1000, seed=42)
    second = monte_carlo_resample([-1, 2, 3.5], iterations=1000, seed=42)
    assert first == second
    assert 0 <= first["probability_loss"] <= 1
    assert first["p05"] <= first["p50"] <= first["p95"]
    with pytest.raises(ValueError):
        monte_carlo_resample([], iterations=10)
