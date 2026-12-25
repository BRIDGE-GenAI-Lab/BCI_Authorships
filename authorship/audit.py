"""Did the language model's changes help? A forecast without targets.

``q`` is the calibrated EEG posterior of a letter, ``p`` the language prior, made before the EEG of that letter is read. Where the
output differs from the EEG's own choice, the change was a rescue (the output is right), a capture (the EEG's choice was right) or
neither. Which one it was depends on the target, but its chance does not: if ``q`` gives the chances of the symbols on the EEG
alone, and ``r`` their chances in this text before the EEG is read, then the chance of every symbol given both is

    g(x) = q(x) r(x) / sum_x q(x) r(x),

so a change is a rescue with chance g(output) and a capture with chance g(EEG's choice).

``r`` is not ``p``: the text may not be of the kind that the language model expects, or the context may hold errors. ``r`` is
therefore looked for among p sharpened or flattened and mixed with a flat prior,

    r = m p^a / sum(p^a) + (1 - m) / n,

at the exponent ``a`` and share ``m`` whose mean shared bits, log2(n sum_x q r), are largest over the unlabelled letters. n sum_x q r is
the likelihood ratio of the recorded EEG under r and under a flat prior, so this is the most likely trust. If no trust makes the EEG
more likely than a flat prior does, r is flat.

What is assumed: the EEG posterior is calibrated, the EEG of a letter does not depend on the text before it once the target
is known, and r comes close to a member of the family.
"""
from __future__ import annotations

from itertools import product

import numpy as np

EXPONENTS = (0.15, 0.3, 0.45, 0.6, 0.8, 1.0, 1.3, 1.7)
SHARES = (0.15, 0.3, 0.45, 0.6, 0.75, 0.88, 0.96, 1.0)
GRID = ((0.0, 1.0), *product(EXPONENTS, SHARES))  # the first is a flat prior: no trust
FACE_VALUE = GRID.index((1.0, 1.0))
BITS, RESCUE, CAPTURE = range(3)
_SHARES = np.array(SHARES)


def powered(log_prior):
    """The prior raised to every exponent and normalised, [..., exponents, symbols], from its base-2 logarithms."""
    logs = np.asarray(log_prior)[..., None, :] * np.array(EXPONENTS)[:, None]
    out = np.exp2(logs - logs.max(-1, keepdims=True))
    return out / out.sum(-1, keepdims=True)


def letter_terms(neural, raised, output, own):
    """Shared bits, chance of a rescue and chance of a capture of every letter under every trust, [..., GRID, 3].

    ``raised`` is ``powered`` of the letter's prior; ``output`` and ``own`` are the symbols chosen by the speller and by the EEG alone.
    Both chances are 0 where the two agree."""
    neural, n = np.asarray(neural, float), raised.shape[-1]
    shape = raised.shape[:-2]
    neural = np.broadcast_to(neural, (*shape, n))
    met = np.einsum("...ax,...x->...a", raised, neural)[..., None]  # sum of q p^a
    mass = _SHARES * met + (1 - _SHARES) / n  # sum of q r, [..., exponents, shares]
    out = np.zeros((*shape, len(GRID), 3))
    out[..., 1:, BITS] = np.log2(n * mass).reshape(*shape, -1)
    changed = np.asarray(output) != np.asarray(own)
    for column, symbol in ((RESCUE, output), (CAPTURE, own)):
        symbol = np.broadcast_to(symbol, shape)[..., None]
        q = np.take_along_axis(neural, symbol, -1)[..., 0]
        r = _SHARES * np.take_along_axis(raised, np.broadcast_to(symbol[..., None], (*raised.shape[:-1], 1)), -1) + (1 - _SHARES) / n
        chance = np.concatenate([q[..., None], (q[..., None, None] * r / mass).reshape(*shape, -1)], -1)  # flat prior: g = q
        out[..., column] = np.where(changed[..., None], chance, 0.0)
    return out


def trusted(bits):
    """Position in ``GRID`` of the trust with the most mean shared bits [..., GRID]; 0, a flat prior, if none has more than 0
    (beyond rounding)."""
    return np.where(np.max(bits, -1) > 1e-9, np.argmax(bits, -1), 0)


def read(terms) -> dict:
    """Forecast from the mean terms [..., GRID, 3] at the most likely trust: rescues and captures as shares of all letters, the
    trust's place in ``GRID`` and its shared bits."""
    position = trusted(terms[..., BITS])
    found = np.take_along_axis(terms, position[..., None, None], -2)[..., 0, :]
    return {"rescue": found[..., RESCUE], "capture": found[..., CAPTURE], "position": position, "shared_bits": found[..., BITS]}


def counted(neural, output, targets):
    """(rescue, capture) of every letter with known targets, as 0 or 1."""
    own = np.asarray(neural).argmax(-1)
    right, own_right = np.asarray(output) == targets, own == targets
    return np.stack([right & ~own_right, own_right & ~right], -1).astype(int)


def over_people(terms, people=None):
    """Means over persons (third axis from the end) of their mean terms; a person without letters (NaN) is left out."""
    w = np.ones(terms.shape[-3]) if people is None else np.asarray(people, float)
    ok = np.isfinite(terms[..., 0, 0]) * w
    return np.einsum("...pgk,...p->...gk", np.nan_to_num(terms), ok, optimize=True) / ok.sum(-1)[..., None, None]


class Listener:
    """A language for ``free_text.type_messages`` that keeps the rows it last gave (base-2 logarithms, before any weight)."""

    def __init__(self, language) -> None:
        self.language, self.rows = language, None

    def start(self, shape):
        return self.language.start(shape)

    def advance(self, states, symbols):
        return self.language.advance(states, symbols)

    def log_lookup(self, states):
        self.rows = self.language.log_lookup(states)
        return self.rows
