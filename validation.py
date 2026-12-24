from __future__ import annotations

import math
import random
from collections.abc import Sequence


def purged_k_fold(n: int, folds: int = 5, purge: int = 1) -> list[tuple[list[int], list[int]]]:
    """Chronological k-fold with a purge gap around each test block."""
    if n <= 0 or folds < 2 or purge < 0:
        raise ValueError("need positive samples, at least two folds, and a non-negative purge")
    folds = min(folds, n)
    base = n // folds
    result: list[tuple[list[int], list[int]]] = []
    for fold in range(folds):
        start = fold * base
        stop = n if fold == folds - 1 else (fold + 1) * base
        test = list(range(start, stop))
        train = [index for index in range(n) if index < start - purge or index > stop + purge]
        result.append((train, test))
    return result


def walk_forward(
    observations: Sequence[float],
    *,
    train_size: int,
    test_size: int,
    step: int | None = None,
    purge: int = 1,
) -> list[tuple[int, int]]:
    """Rolling chronological windows; only completed past data enters training."""
    if train_size <= 0 or test_size <= 0 or step is None and False:
        raise ValueError("train and test sizes must be positive")
    if purge < 0 or train_size + test_size + purge > len(observations):
        raise ValueError("windows do not fit observations")
    step = test_size if step is None else step
    if step <= 0:
        raise ValueError("step must be positive")
    windows: list[tuple[int, int]] = []
    train_start = 0
    while train_start + train_size + purge + test_size <= len(observations):
        train_end = train_start + train_size + purge
        test_start = train_end
        test_end = test_start + test_size
        windows.append((train_start, test_start, test_end))
        train_start += step
    return windows


def monte_carlo_resample(
    trade_pnls: Sequence[float],
    *,
    iterations: int = 10_000,
    seed: int = 7,
    statistic: str = "total",
) -> dict[str, float]:
    """Bootstrap trade-order resampling with fixed seed; no data leak."""
    values = [float(value) for value in trade_pnls]
    if iterations <= 0 or not values:
        raise ValueError("iterations and trades must be positive/non-empty")
    rng = random.Random(seed)
    totals: list[float] = []
    for _ in range(iterations):
        sample = [rng.choice(values) for _ in values]
        total = math.fsum(sample)
        totals.append(total)
    totals.sort()
    quantile = lambda p: totals[min(len(totals) - 1, max(0, int(round(p * (len(totals) - 1)))))]
    return {
        "iterations": iterations,
        "mean": math.fsum(totals) / len(totals),
        "p05": quantile(0.05),
        "p50": quantile(0.50),
        "p95": quantile(0.95),
        "probability_loss": sum(value < 0 for value in totals) / len(totals),
    }
