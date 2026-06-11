"""Helpers for repeated timing studies."""

from __future__ import annotations

from statistics import mean, median, pstdev
from typing import Callable


def summarize_values(values: list[float]) -> dict:
    """Return simple summary stats for repeated numeric measurements."""
    if not values:
        raise ValueError("values must not be empty")

    result = {
        'n': len(values),
        'median': median(values),
        'mean': mean(values),
        'min': min(values),
        'max': max(values),
    }
    result['stdev'] = pstdev(values) if len(values) > 1 else 0.0
    return result


def run_repeated(
    factory: Callable[[], dict],
    *,
    repeats: int = 5,
    warmup: int = 1,
) -> dict:
    """Run a study repeatedly and keep only measured trials."""
    if repeats <= 0:
        raise ValueError("repeats must be > 0")
    if warmup < 0:
        raise ValueError("warmup must be >= 0")

    for _ in range(warmup):
        factory()

    trials = [factory() for _ in range(repeats)]
    return {
        'repeats': repeats,
        'warmup': warmup,
        'trials': trials,
    }


def summarize_named_metrics(
    trials: list[dict],
    metrics: dict[str, Callable[[dict], float]],
) -> dict[str, dict]:
    """Summarize named numeric metrics extracted from repeated trial payloads."""
    return {
        name: summarize_values([metric(trial) for trial in trials])
        for name, metric in metrics.items()
    }


def all_trials(trials: list[dict], predicate: Callable[[dict], bool]) -> bool:
    """Return True if a predicate holds for all trials."""
    return all(predicate(trial) for trial in trials)
