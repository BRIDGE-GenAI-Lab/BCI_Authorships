"""Neural evidence read from the archived online choices alone: no decoder is rebuilt and no EEG is read.

An online choice that is right with probability ``a`` says ``a`` for the chosen symbol and shares ``1 - a`` among the
other 35. ``a`` is the reliability of the online system in that recording session and condition. It is estimated from the
other choices made there and drawn towards the other participants' sessions with a beta distribution fitted on them, so
neither the choice itself nor a reconstruction enters. The posterior is coarse: it does not say which symbol came
second, so few choices can be changed by a language prior, but the amount of evidence it holds is that of the archive.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import betaln

from authorship.attribution import N_SYMBOLS

SIDE = 6
_ROW, _COLUMN = np.divmod(np.arange(N_SYMBOLS), SIDE)
NEIGHBOURS = ((_ROW[:, None] == _ROW) ^ (_COLUMN[:, None] == _COLUMN))  # same row or same column, not the symbol itself


def beta_of_rates(right, total) -> tuple[float, float]:
    """The beta distribution of the units' success rates (beta-binomial maximum likelihood)."""
    right, total = np.asarray(right, float), np.asarray(total, float)

    def loss(logs):
        a, b = np.exp(logs)
        return -(betaln(right + a, total - right + b) - betaln(a, b)).sum()
    best = minimize(loss, [1.0, 0.0], method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-9, "maxiter": 4000})
    return tuple(float(v) for v in np.exp(best.x))


def reliability(right, units, people, known=None) -> np.ndarray:
    """Probability that each choice is right, from the other choices of its unit and the other participants' units.
    Only the choices marked in ``known`` (default: all) are counted."""
    right, units, people = np.asarray(right, float), np.asarray(units), np.asarray(people)
    known = np.ones(len(right)) if known is None else np.asarray(known, float)
    names, code = np.unique(units, return_inverse=True)
    hits, total = np.bincount(code, right * known), np.bincount(code, known)
    owner = np.empty(len(names), dtype=object)
    owner[code] = people
    if any(len(set(people[code == i])) > 1 for i in range(len(names))):
        raise ValueError("a unit holds choices of more than one participant")
    out = np.zeros(len(right))
    for person in np.unique(people):
        others, mine = (owner != person) & (total > 0), people == person
        a, b = beta_of_rates(hits[others], total[others])
        out[mine] = (hits[code[mine]] - (right * known)[mine] + a) / (total[code[mine]] - known[mine] + a + b)
    return out


def neighbour_share(chosen, targets, people, known=None) -> np.ndarray:
    """Of the other participants' wrong choices (those marked in ``known``), the share that fell in the row or column of the target."""
    chosen, targets, people = np.asarray(chosen), np.asarray(targets), np.asarray(people)
    wrong, near = (chosen != targets) & (True if known is None else np.asarray(known, bool)), NEIGHBOURS[chosen, targets]
    out = np.zeros(len(chosen))
    for person in np.unique(people):
        others = wrong & (people != person)
        out[people == person] = near[others].mean()
    return out


def choice_posterior(chosen, right_probability, near=None) -> np.ndarray:
    """The posterior held by one choice. ``near``: share of the errors in the chosen symbol's row and column (evenly
    spread over all other symbols when it is None)."""
    chosen, a = np.asarray(chosen, int), np.asarray(right_probability, float)
    rows = np.arange(len(chosen))
    if near is None:
        out = np.repeat(((1.0 - a) / (N_SYMBOLS - 1))[:, None], N_SYMBOLS, 1)
    else:
        close = NEIGHBOURS[chosen]
        count = close.sum(1, keepdims=True)
        near = np.broadcast_to(np.asarray(near, float), a.shape)[:, None]
        out = (1.0 - a)[:, None] * np.where(close, near / count, (1.0 - near) / (N_SYMBOLS - 1 - count))
    out[rows, chosen] = a
    return out


def read_at_accuracy(accuracy, rate, decoder, at, related=None) -> dict:
    """A rate read at a given neural accuracy from its curve over many rebuilt spellers.

    ``accuracy`` and ``rate``: one row per speller, one column per replicate (the estimate first). ``decoder`` names the
    decoder of every speller, ``at`` is the accuracy wanted in every column. The curve is a quadratic. ``left_out`` tells
    how far the curve of the other decoders falls from the spellers of a decoder that took no part in it. ``related``,
    {decoder: decoders built from it or with it}, repeats this with those left out as well (``left_out_with_related``).
    """
    accuracy, rate, decoder, at = np.asarray(accuracy, float), np.asarray(rate, float), np.asarray(decoder), np.asarray(at, float)
    known = np.isfinite(accuracy).all(0) & np.isfinite(rate).all(0) & np.isfinite(at)
    read = np.full(at.shape, np.nan)
    for i in np.flatnonzero(known):
        read[i] = np.polyval(np.polyfit(accuracy[:, i], rate[:, i], 2), at[i])

    def left_out(others):
        errors = {}
        for name in np.unique(decoder):
            mine, away = decoder == name, np.isin(decoder, [name, *others.get(name, ())])
            curve = np.polyfit(accuracy[~away, 0], rate[~away, 0], 2)
            errors[str(name)] = np.abs(np.polyval(curve, accuracy[mine, 0]) - rate[mine, 0])
        every = np.concatenate(list(errors.values()))
        return {"mean": float(every.mean()), "largest": float(every.max()), "by_decoder": {k: float(v.mean()) for k, v in errors.items()}}
    return {"read": read, "left_out": left_out({}), **({} if related is None else {"left_out_with_related": left_out(related)})}
