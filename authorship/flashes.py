"""Helpers for per-flash decoder evidence: packed flash membership, sequences and posterior paths.

A selection is a run of flashes, each of which lights a subset of the 36 grid symbols. Storing the
decoder score of every flash together with the symbols it lit lets a posterior be rebuilt after any
number of flashes, which is what dynamic stopping, split-half analyses and replays need.
"""

from __future__ import annotations

import numpy as np

from authorship.grid import FLASH_CHANNELS

N_SYMBOLS = len(FLASH_CHANNELS)
_BIT_VALUES = np.int64(1) << np.arange(N_SYMBOLS, dtype=np.int64)

# Every symbol is lit exactly twice in one full sequence of flashes, in both the row-column
# recordings (12 flashes per sequence) and the checkerboard recordings (18 flashes per sequence).
FLASHES_PER_SYMBOL_PER_SEQUENCE = 2


def pack_membership(membership: np.ndarray) -> np.ndarray:
    """Pack an (n, 36) 0/1 membership matrix into int64 bitmasks (bit i = symbol index i)."""
    values = np.asarray(membership)
    if values.ndim != 2 or values.shape[1] != N_SYMBOLS:
        raise ValueError("flash membership must be (n_flashes, 36)")
    if not np.isin(values, (0, 1)).all():
        raise ValueError("flash membership must contain only 0 and 1")
    return (values.astype(np.int64) * _BIT_VALUES).sum(axis=1).astype(np.int64)


def unpack_membership(masks: np.ndarray) -> np.ndarray:
    """Inverse of pack_membership: (n,) bitmasks -> (n, 36) float 0/1 membership."""
    values = np.asarray(masks, dtype=np.int64)
    if values.ndim != 1:
        raise ValueError("flash masks must be a one-dimensional array")
    return ((values[:, None] & _BIT_VALUES) != 0).astype(float)


def sequence_index_from_codes(codes: np.ndarray) -> np.ndarray:
    """Number the sequences of a run of flashes from their stimulus codes.

    A new sequence starts at the first flash whose code already occurred in the current
    sequence. This reads row-column recordings, whose codes 1 to 12 recur in every sequence.
    Checkerboard recordings give every flash of a selection a fresh code, so their codes carry
    no sequence boundary; use sequence_index_from_membership for those.
    """
    values = np.asarray(codes)
    if values.ndim != 1:
        raise ValueError("stimulus codes must be a one-dimensional array")
    index = np.zeros(len(values), dtype=np.int64)
    seen: set = set()
    sequence = 0
    for position, code in enumerate(values.tolist()):
        if code in seen:
            sequence += 1
            seen = set()
        seen.add(code)
        index[position] = sequence
    return index


def sequence_index_from_membership(
    membership: np.ndarray, flashes_per_symbol: int = FLASHES_PER_SYMBOL_PER_SEQUENCE
) -> np.ndarray:
    """Number the sequences of a run of flashes from the symbols each flash lit.

    A sequence is a pass in which every symbol is lit `flashes_per_symbol` times; a new
    sequence starts at the first flash that would light a symbol once more than that. This
    needs no stimulus codes, so it reads row-column and checkerboard recordings alike, and a
    final sequence cut short by the end of the selection keeps its own index.
    """
    values = np.asarray(membership)
    if values.ndim != 2 or values.shape[1] != N_SYMBOLS:
        raise ValueError("flash membership must be (n_flashes, 36)")
    counts = np.zeros(N_SYMBOLS, dtype=np.int64)
    index = np.zeros(len(values), dtype=np.int64)
    sequence = 0
    for position, flash in enumerate(values.astype(np.int64)):
        if ((counts + flash) > flashes_per_symbol).any():
            sequence += 1
            counts[:] = 0
        counts += flash
        index[position] = sequence
    return index


def posterior_path(scores: np.ndarray, membership: np.ndarray, use: np.ndarray) -> np.ndarray:
    """Posterior over the 36 symbols after each flash, shape (n_flashes, 36).

    Evidence accumulates additively in log space, as in accumulate_evidence. A flash with
    use=False adds nothing, so its row equals the previous row (uniform before any used
    flash); its score is never read and may be missing.
    """
    flash_scores = np.asarray(scores, dtype=float)
    flash_membership = np.asarray(membership, dtype=float)
    used = np.asarray(use, dtype=bool)
    if flash_membership.ndim != 2 or flash_membership.shape[1] != N_SYMBOLS:
        raise ValueError("flash membership must be (n_flashes, 36)")
    n_flashes = len(flash_membership)
    if flash_scores.shape != (n_flashes,) or used.shape != (n_flashes,):
        raise ValueError("flash scores and use flags must align with flash membership")
    if not np.isfinite(flash_scores[used]).all():
        raise ValueError("scores of used flashes must be finite")
    contribution = flash_membership * np.where(used, flash_scores, 0.0)[:, None]
    log_evidence = np.cumsum(contribution, axis=0)
    log_evidence = log_evidence - log_evidence.max(axis=1, keepdims=True)
    weights = np.exp(log_evidence)
    return weights / weights.sum(axis=1, keepdims=True)
