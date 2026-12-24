"""Where the information in a typed letter came from: three lines that add up exactly.

``q`` is the neural posterior, ``p`` the language prior, ``f = q p / Z`` the fused posterior, ``n`` the number of symbols.

    unique neural bits   D(f || p)    what is lost if the EEG is removed
    unique model bits    D(f || q)    what is lost if the language model is removed
    shared bits          log2(n Z)    what either source alone would have supplied

Three statements hold.

1. For every letter and every target t, log2(n f_t) = log2(f_t / p_t) + log2(f_t / q_t) + log2(n Z). Averaged over f this is
   log2 n - H(f) = D(f || p) + D(f || q) + log2(n Z). Nothing is assumed.
2. If f gives the chance of each target, the first two lines equal, on average, log2(f_t / p_t) and log2(f_t / q_t): the
   fall in log loss when the EEG or the language model is added to the other source (``ablation``). If q and p also give the
   chances they state, the same averages follow from entropies alone (``entropy_forms``).
3. If the EEG carries nothing about the text (it does not depend on the context, and its average posterior is flat), n Z
   averages 1. Shared bits then average 0 or less, and their running sum ever reaches log2(1 / a) with a chance of at
   most a (``letters_to_certify``): the running product of n Z is a nonnegative martingale.
"""
from __future__ import annotations

import numpy as np

from authorship.information_share import bits_moved, bits_supplied, entropy_bits, fuse, shared_bits


def ledger(neural, prior) -> dict:
    """The three lines and their total for every letter, in bits, without the target."""
    neural, prior = np.asarray(neural, float), np.asarray(prior, float)
    fused = fuse(neural, prior)
    unique_neural, unique_model = bits_moved(fused, neural, prior)
    return {"unique_neural": unique_neural, "unique_model": unique_model, "shared": shared_bits(neural, prior),
            "total": np.log2(neural.shape[-1]) - entropy_bits(fused)}


def entropy_forms(neural, prior) -> dict:
    """The same lines from the three entropies alone; they equal ``ledger`` on average when the sources are calibrated."""
    neural, prior = np.asarray(neural, float), np.asarray(prior, float)
    of_neural, of_prior, of_fused = entropy_bits(neural), entropy_bits(prior), entropy_bits(fuse(neural, prior))
    return {"unique_neural": of_prior - of_fused, "unique_model": of_neural - of_fused,
            "shared": np.log2(neural.shape[-1]) - of_neural - of_prior + of_fused}


def ablation(neural, prior, targets) -> dict:
    """What the target loses when one source is removed, for every letter, in bits."""
    neural, prior = np.asarray(neural, float), np.asarray(prior, float)
    unique_neural, unique_model = bits_supplied(fuse(neural, prior), neural, prior, targets)
    return {"unique_neural": unique_neural, "unique_model": unique_model}


def hedged(shared, stake: float = 0.5) -> np.ndarray:
    """Shared bits when the language model is mixed with a flat one, log2(1 - stake + stake n Z).

    Without information n Z still averages 1, so ``letters_to_certify`` keeps its meaning, and a letter on which the two
    sources contradict each other costs at most log2(1 - stake) bits."""
    return np.log2(1 - stake + stake * np.exp2(np.asarray(shared, float)))


def letters_to_certify(shared, alpha: float = 0.05) -> np.ndarray:
    """Letters read (last axis, counted from one) when the running sum of shared bits first reaches log2(1 / alpha); 0 if never."""
    reached = np.cumsum(shared, -1) >= -np.log2(alpha)
    return np.where(reached.any(-1), reached.argmax(-1) + 1, 0)
