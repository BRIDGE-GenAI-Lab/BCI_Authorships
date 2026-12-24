"""Flash evidence without attention, built from recorded responses, for replaying stopping rules.

``nontarget``: every flash takes the score of a flash of the same selection that did not light the target.
``late``: as ``nontarget``, from flashes that began more than 0.8 s after the latest target flash, so that no target
response overlaps the scored window.
``rotated``: the selection's own scores shifted by a random number of flashes. Every large response is kept, and its
link to the symbols that were lit is broken.
"""
from __future__ import annotations

import numpy as np

MODES = ("nontarget", "late", "rotated")
RESPONSE_SECONDS = 0.8
MIN_POOL = 5


def source_flashes(lit_target: np.ndarray, onset_s: np.ndarray, mode: str) -> np.ndarray:
    """Positions whose scores may stand in for an unattended flash."""
    lit = np.asarray(lit_target, dtype=bool)
    if mode == "nontarget":
        return np.flatnonzero(~lit)
    if mode == "late":
        onset = np.asarray(onset_s, dtype=float)
        last = np.maximum.accumulate(np.where(lit, onset, -np.inf))
        return np.flatnonzero(~lit & (onset - last > RESPONSE_SECONDS))
    raise ValueError(f"no source flashes for mode {mode!r}")


def no_attention_scores(scores, lit_target, onset_s, rng: np.random.Generator, mode: str):
    """Scores of the selection's flashes without attention, or None when fewer than five flashes qualify."""
    values = np.asarray(scores, dtype=float)
    if mode == "rotated":
        return np.roll(values, int(rng.integers(1, len(values))))
    pool = source_flashes(lit_target, onset_s, mode)
    return None if len(pool) < MIN_POOL else values[rng.choice(pool, size=len(values))]
