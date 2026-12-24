"""Compare two groups of sessions at equal neural evidence.

Sessions whose reconstructed classifier agrees with the archived online choices also hold stronger neural evidence,
so a difference between groups can come from either. Shortening the recorded flashes of the high-agreement sessions
lowers their evidence and leaves their classifier unchanged; reading that curve where its neural accuracy equals the
other group's full-length accuracy compares the groups at equal evidence. A target outside the curve is NaN.
"""
from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np


def path_at(path: np.ndarray, n_flashes: int) -> np.ndarray:
    """Posterior after ``n_flashes`` recorded flashes, or after the last one if fewer were recorded."""
    if n_flashes < 1:
        raise ValueError("n_flashes must be at least 1")
    return path[min(int(n_flashes), len(path)) - 1]


def shorten(paths: Sequence[np.ndarray], n_flashes: int) -> np.ndarray:
    return np.stack([path_at(path, n_flashes) for path in paths])


def value_at_accuracy(accuracy, value, target: float) -> float:
    """Linear reading of ``value`` in the first segment (shortest first) whose accuracies bracket ``target``."""
    x, y = np.asarray(accuracy, dtype=float), np.asarray(value, dtype=float)
    if not np.isfinite(target):
        return float("nan")
    for i in range(len(x) - 1):
        a, b = x[i], x[i + 1]
        if np.isfinite([a, b, y[i], y[i + 1]]).all() and min(a, b) <= target <= max(a, b):
            return float(y[i]) if a == b else float(y[i] + (y[i + 1] - y[i]) * (target - a) / (b - a))
    return float("nan")


def explained_share(low: float, high: float, matched: float) -> float:
    """Share of the difference low - high that is present once the evidence is matched."""
    gap = low - high
    return float("nan") if not np.isfinite(gap) or gap == 0 else float((matched - high) / gap)


def group_curves(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """(replicates, columns) participant means; ``weights`` counts how often each participant was drawn."""
    present = np.isfinite(values)
    total = weights @ present.astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(total > 0, (weights @ np.where(present, values, 0.0)) / total, np.nan)


def match_groups(curve: Mapping[str, np.ndarray], other: Mapping[str, float], outcomes: Sequence[str],
                 on: str = "accuracy") -> dict[str, dict[str, float]]:
    """Read ``curve`` (last point = full length) where ``on`` equals the other group's full-length value."""
    out = {}
    for name in outcomes:
        matched = value_at_accuracy(curve[on], curve[name], other[on])
        full = float(curve[name][-1])
        out[name] = {"low": float(other[name]), "high": full, "matched": matched,
                     "remaining": float(other[name]) - matched,
                     "explained": explained_share(float(other[name]), full, matched)}
    return out
