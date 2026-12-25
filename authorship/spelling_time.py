"""Seconds of flashing behind a letter, and the seconds after which the EEG alone reaches an accuracy."""
from __future__ import annotations

import numpy as np


def seconds_after(onsets, sequences, people, amounts) -> np.ndarray:
    """Mean seconds of flashing [participant, amount] when every selection stops after a number of stimulation sequences.

    ``onsets`` and ``sequences`` hold, for every selection, the onset of each flash in seconds and the sequence it belongs to. The last
    flash counts as one step between flashes. A selection with fewer sequences ends after its last one."""
    found = np.empty((len(onsets), len(amounts)))
    for i, (t, s) in enumerate(zip(onsets, sequences)):
        t, order = np.asarray(t, float), np.unique(s, return_inverse=True)[1]
        for k, amount in enumerate(amounts):
            of = t[order < amount]
            found[i, k] = of.max() - of.min() + np.median(np.diff(t))
    return np.stack([found[people == p].mean(0) for p in np.unique(people)])


def seconds_to_reach(accuracy: float, seconds, curve) -> float:
    """Seconds after which ``curve``, the accuracy at ``seconds``, reaches an accuracy (linear in between); the first value for less,
    NaN for more than it ever reaches."""
    return float(np.interp(accuracy, np.maximum.accumulate(curve), seconds, right=np.nan))
