"""How many letters did the language model correct or overturn? A reading that learns from known counts.

Among the letters that the language model changed, the share that it corrected and the share that it overturned are each a linear
function of six measures that need no target: disagreement, neural confidence, the entropies of output, EEG and language model, and
shared bits. The coefficients are learned from spellers whose targets are known, each counting as much as it has changed letters.
Of the regressions on these measures that were tried (with squares or without, on counts or on shares, on three to six of the
measures), this one came closest to the counts in typed text.
"""
from __future__ import annotations

import numpy as np

SIX = ("changed", "neural_top", "fused_entropy", "shared_bits", "neural_entropy", "prior_entropy")
KINDS = ("rescue", "capture")


def fitted(measures: dict, counts: dict) -> tuple:
    """(centre, spread, coefficients [7, 2]) from ``measures`` {name: [spellers]} and ``counts`` {"rescue", "capture"} in shares of all letters."""
    changed = np.ravel(measures["changed"]).astype(float)
    some = changed > 0
    x, n = np.column_stack([np.ravel(measures[k]) for k in SIX])[some], changed[some]
    y = np.column_stack([np.ravel(counts[k])[some] / n for k in KINDS])
    centre, spread = x.mean(0), x.std(0)
    spread = np.where(spread > 0, spread, 1.0)
    design, weight = np.column_stack([np.ones(len(x)), (x - centre) / spread]), np.sqrt(n)[:, None]
    return centre, spread, np.linalg.lstsq(design * weight, y * weight, rcond=None)[0]


def read(learned: tuple, measures: dict) -> dict:
    """{"rescue", "capture"}: shares of all letters, between nothing and the letters that were changed."""
    centre, spread, coefficients = learned
    x = (np.stack([measures[k] for k in SIX], -1) - centre) / spread
    return {k: np.clip(coefficients[0, i] + np.einsum("...m,m->...", x, coefficients[1:, i]), 0, 1) * measures["changed"] for i, k in enumerate(KINDS)}
