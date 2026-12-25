"""EEG posteriors whose confidence follows the amount of EEG, with a small flat share.

One temperature per decoder treats all letters alike. Letters that ended early, after one or two stimulation sequences, may then
be stated with too little confidence, and a letter that the person did not look at with too much. Here

    q = (1 - share) softmax(log(row) / T) + share / n,    log T = level + slope (log(sequences) - centre),

with level, slope and share fitted by maximum likelihood on letters with known targets. The order of the symbols does not change,
so the EEG's own choice stays the same.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from authorship.information_share import FLOOR

BOUNDS = ((np.log(0.05), np.log(20.0)), (-2.0, 2.0), (1e-6, 0.5))


def confident(rows, sequences, fitted) -> np.ndarray:
    """Rows (letters, symbols) with the fitted confidence; ``sequences`` counts each letter's stimulation sequences."""
    level, slope, share, centre = fitted
    warmth = np.exp(level + slope * (np.log(np.asarray(sequences, float)) - centre))
    logs = np.log(np.maximum(rows, FLOOR)) / warmth[:, None]
    out = np.exp(logs - logs.max(1, keepdims=True))
    out /= out.sum(1, keepdims=True)
    return (1 - share) * out + share / out.shape[1]


def fit_confidence(rows, sequences, targets) -> tuple:
    """(level, slope, share, centre); the slope is 0 if every letter has the same number of sequences."""
    logs, i = np.log(np.asarray(sequences, float)), np.arange(len(targets))
    centre, varies = float(logs.mean()), np.ptp(logs) > 0

    def loss(x):
        return -np.log(confident(rows, sequences, (x[0], x[1] if varies else 0.0, x[2], centre))[i, targets]).mean()
    starts = [minimize(loss, (np.log(t), 0.0, 0.01), method="L-BFGS-B", bounds=BOUNDS) for t in (1.0, 2.5)]
    level, slope, share = min(starts, key=lambda s: s.fun).x
    return float(level), float(slope) if varies else 0.0, float(share), centre
