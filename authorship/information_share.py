"""How much of the information in an output each source supplied, estimated without knowing the target.

For one letter, ``q`` is the neural posterior, ``p`` the language prior and ``f`` the fused posterior
(``q * p``, normalised), all as they enter fusion. Two quantities need no target:

    moved by the neural evidence   D(f || p) = sum_x f(x) log2 f(x) / p(x)
    moved by the prior             D(f || q) = sum_x f(x) log2 f(x) / q(x)

and two need it (``t`` is the target):

    supplied by the neural evidence   log2 f(t) / p(t)
    supplied by the prior             log2 f(t) / q(t)

The first pair is the expectation of the second pair when the target is drawn from ``f``. If ``f`` is
calibrated the two pairs therefore have the same average, and the ratio of the averages,

    share of the prior = moved by the prior / (moved by the prior + moved by the neural evidence),

estimates the prior's share of the information about the target from unlabelled letters. The ratio is
taken after the bits are averaged (``summed_share``): the mean of per-letter ratios, the prior share of
``attribution_row``, is a different number and does not have this property. The supplied bits can be
negative (a source that misleads), so the share computed with the target can fall below 0 or exceed 1.
"""

from __future__ import annotations

import numpy as np

from authorship.attribution import PROBABILITY_FLOOR as FLOOR


def _log2(values):
    return np.log2(np.maximum(values, FLOOR))


def entropy_bits(rows):
    """Entropy of each row (last axis) in bits."""
    return -(rows * _log2(rows)).sum(-1)


def fuse(neural, prior):
    """Product of the two sources, normalised over the last axis."""
    fused = neural * prior
    return fused / fused.sum(-1, keepdims=True)


def bits_moved(fused, neural, prior):
    """(moved by the neural evidence, moved by the prior), in bits, without the target."""
    log_fused = _log2(fused)
    return (fused * (log_fused - _log2(prior))).sum(-1), (fused * (log_fused - _log2(neural))).sum(-1)


def bits_supplied(fused, neural, prior, targets):
    """(supplied by the neural evidence, supplied by the prior), in bits, read at the target."""
    index = np.asarray(targets)[..., None]

    def at(rows):
        return _log2(np.take_along_axis(rows, np.broadcast_to(index, rows.shape[:-1] + (1,)), -1)[..., 0])

    log_fused = at(fused)
    return log_fused - at(prior), log_fused - at(neural)


def shared_bits(neural, prior):
    """Bits either source could have supplied, log2(number of symbols * sum of q p), one value per row.

    With a flat starting point, log2(36 q_t) = bits the EEG supplies beyond the model + shared bits, and
    log2(36 p_t) = bits the model supplies beyond the EEG + shared bits, for every possible target t. The value
    therefore needs no target. It is below zero when the two sources contradict each other."""
    neural = np.asarray(neural, float)
    return np.log2(np.maximum(neural.shape[-1] * (neural * prior).sum(-1), FLOOR))


def summed_share(prior_bits, neural_bits):
    """Prior's share of the averaged bits; NaN where the two averages cancel exactly."""
    prior_bits, neural_bits = np.asarray(prior_bits, float), np.asarray(neural_bits, float)
    total = prior_bits + neural_bits
    return np.divide(prior_bits, total, out=np.full(np.shape(total), np.nan), where=total != 0)


def three_entropy_share(neural_entropy, prior_entropy, fused_entropy):
    """The same share written with three average entropies: (Hq - Hf) / (Hq + Hp - 2 Hf)."""
    return summed_share(np.asarray(neural_entropy, float) - fused_entropy, np.asarray(prior_entropy, float) - fused_entropy)


def hellinger_squared(a, b):
    return 1.0 - np.sqrt(a * b).sum(-1)


def jensen_shannon_bits(a, b):
    middle = 0.5 * (a + b)
    return entropy_bits(middle) - 0.5 * (entropy_bits(a) + entropy_bits(b))


def total_variation(a, b):
    return 0.5 * np.abs(a - b).sum(-1)


def squared_distance(a, b):
    return ((a - b) ** 2).sum(-1)


def reverse_kl_bits(a, b):
    """D(b || a): the divergence read in the other direction."""
    return (b * (_log2(b) - _log2(a))).sum(-1)


OTHER_DISTANCES = {
    "hellinger": hellinger_squared,
    "jensen_shannon": jensen_shannon_bits,
    "total_variation": total_variation,
    "squared_distance": squared_distance,
    "reverse_kl": reverse_kl_bits,
}
