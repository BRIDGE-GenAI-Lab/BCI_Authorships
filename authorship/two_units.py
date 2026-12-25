"""NCF in two units (Proposition 5, Note S1.47).

Score the output of a speller, the choice of the EEG alone and the choice of the language model alone. What the output gains over the
language model alone is the neural contribution, what it gains over the EEG alone is the model's, and NCF is the neural
contribution divided by the sum of the two. A score says what a symbol t would be worth if it were the target:

    in bits      log2 of the probability given to t
    in letters   1 if t is the most probable symbol, 0 otherwise

Which symbol is the target is unknown, so every symbol counts by a chance g(t) of being it. The choice of g completes the reading:

    bits, g = the output's own posterior             pooled NCF: the contributions are D(f || p) and D(f || q)
    letters, g = the chances of the forecast         the model's contribution is the forecast of corrected minus overturned letters
    either unit, g = 1 for the known target          ablation: the counted fall when one source is taken away

With the output's own posterior neither contribution can be negative, in either unit, so such a reading cannot show that the language
model cost letters. The forecast's chances rest on how far the two sources agree over many letters (``authorship.audit``) and can show it.
"""
from __future__ import annotations

import numpy as np

from authorship.information_share import FLOOR


def in_bits(rows):
    """Score of every symbol under the probabilities ``rows`` [..., symbols]: the base-2 logarithm of its probability."""
    return np.log2(np.maximum(rows, FLOOR))


def in_letters(rows):
    """Score of every symbol under ``rows`` [..., symbols]: 1 for the most probable one, the choice, 0 for the others."""
    rows = np.asarray(rows)
    return (np.arange(rows.shape[-1]) == rows.argmax(-1)[..., None]).astype(float)


def parts(chance, both, eeg, model):
    """(neural contribution, model contribution) of every letter. ``both``, ``eeg`` and ``model`` are the scores [..., symbols] of the output, the
    EEG alone and the language model alone; ``chance`` says how probable each symbol is as the target."""
    return (chance * (both - model)).sum(-1), (chance * (both - eeg)).sum(-1)


def ncf(neural, model):
    """Neural contribution over the sum of the two, taken after averaging over letters; NaN where they cancel. As long as the sum is positive, a
    value above 1 says that the language model took away more than it gave. Where the model took away more than the EEG gave, the sum is
    negative and only the two parts can be read."""
    neural, total = np.asarray(neural, float), np.add(neural, model, dtype=float)
    return np.divide(neural, total, out=np.full(np.shape(total), np.nan), where=total != 0)
