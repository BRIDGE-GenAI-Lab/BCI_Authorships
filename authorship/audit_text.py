"""The forecast of ``audit`` in typed text, where a letter may follow an error.

After an error the language model reads a text that nobody meant, and deserves less trust than after right text. Where the errors are
is unknown, but the posterior of every letter gives the chance that it is right. Every letter is therefore read under two trusts, one in
case the text before it is right and one in case it is not. With c the chance that the text before a letter is right (1 at the start
of a message), r1 and r2 the prior under the two trusts, q the EEG posterior and n symbols:

    evidence of the letter                 S = c sum(q r1) + (1 - c) sum(q r2),   shared bits log2(n S)
    chance that symbol x is the target     g(x) = q(x) (c r1(x) + (1 - c) r2(x)) / S
    chance that the next text is right     (c q(o) r1(o) + recovery (1 - c) q(o) r2(o)) / S,   with o the output,

so the text stays right if it was and the letter is, and after an error a right letter puts it in order again with the chance
``recovery`` (a model that reads the last k letters has forgotten an error after k right ones). The two trusts and the recovery are those
with the most mean shared bits over the unlabelled letters, found by changing one of the three at a time until none changes.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
from scipy.sparse import csr_matrix

from authorship.audit import EXPONENTS, FACE_VALUE, GRID, SHARES

RECOVERY = np.array([0.0, 0.1, 0.25, 0.5, 1.0], np.float32)
START = (FACE_VALUE, GRID.index((0.3, 1.0)), 2)  # the first guess: the model as it comes, little trust after an error, recovery 0.25
_M = np.array(SHARES, np.float32)


class Letters(NamedTuple):
    """What the forecast needs of every letter: sum(q p^a), p^a at the output and at the EEG's choice for every exponent, q at both."""
    met: np.ndarray
    prior_output: np.ndarray
    prior_own: np.ndarray
    output: np.ndarray
    own: np.ndarray
    changed: np.ndarray


class Order(NamedTuple):
    """Reading order, position by position and the longest message first: ``letters[start:stop]`` of the t-th block are the t-th letters
    of the messages that have one, and the k-th letter of every block belongs to the same message."""
    letters: np.ndarray
    blocks: list


class Tables(NamedTuple):
    """In reading order, for every letter and trust: sum(q r), and q r at the output and at the EEG's own choice."""
    mass: np.ndarray
    output: np.ndarray
    own: np.ndarray
    changed: np.ndarray
    symbols: int
    order: Order


def letters_of(neural, raised, output, own) -> Letters:
    """``raised`` is ``audit.powered`` of the priors, [..., exponents, symbols]; ``output`` and ``own`` are symbols."""
    shape = raised.shape[:-2]
    neural, output, own = np.broadcast_to(neural, (*shape, raised.shape[-1])), np.broadcast_to(output, shape), np.broadcast_to(own, shape)

    def of_prior(symbol):
        return np.take_along_axis(raised, np.broadcast_to(symbol[..., None, None], (*raised.shape[:-1], 1)), -1)[..., 0]

    def of_eeg(symbol):
        return np.take_along_axis(neural, symbol[..., None], -1)[..., 0]
    return Letters(np.einsum("...ax,...x->...a", raised, neural), of_prior(output), of_prior(own), of_eeg(output), of_eeg(own), output != own)


def order_of(messages) -> Order:
    length = np.array([len(m) for m in messages])
    longest = np.argsort(-length, kind="stable")
    parts = [np.array([messages[m][t] for m in longest[:(length > t).sum()]]) for t in range(length.max())]
    ends = np.cumsum([len(p) for p in parts])
    return Order(np.concatenate(parts), list(zip(ends - [len(p) for p in parts], ends)))


def tables(x: Letters, symbols: int, order: Order) -> Tables:
    """``x`` [letters, ...] of one speller; ``symbols`` is the number of symbols that it offers."""
    x = Letters(*(v[order.letters] if v.dtype == bool else v[order.letters].astype(np.float32) for v in x))

    def under(values, factor):
        flat = np.broadcast_to(np.float32(1 / symbols), (len(values), 1))
        return np.hstack([flat, (_M * values[..., None] + (1 - _M) / symbols).reshape(len(values), -1)]) * factor[:, None]
    return Tables(under(x.met, np.ones(len(x.met), np.float32)), under(x.prior_output, x.output), under(x.prior_own, x.own), x.changed, symbols, order)


def followed(t: Tables, right, wrong, recovery, changes: bool = False):
    """Shared bits of every letter, [letters in reading order, candidates]; with ``changes`` also the chances of a rescue and of a capture.

    ``right`` and ``wrong`` are positions in ``GRID``, ``recovery`` one in ``RECOVERY``: a number for all letters, or an array with one for
    every letter (the same within a message). One of the three may be None: all its values are then read side by side."""
    def at(table, x):
        return table if x is None else table[:, x:x + 1] if np.ndim(x) == 0 else np.take_along_axis(table, x[:, None], 1)
    wide = len(GRID) if right is None or wrong is None else len(RECOVERY) if recovery is None else 1
    back = np.broadcast_to(RECOVERY if recovery is None else RECOVERY[recovery][..., None], (len(t.mass), len(RECOVERY) if recovery is None else 1))
    (mass_1, out_1, own_1), (mass_2, out_2, own_2) = ([at(k, x) for k in t[:3]] for x in (right, wrong))
    mass, before = np.empty((len(t.mass), wide), np.float32), np.empty((len(t.mass), wide), np.float32)
    chance = np.ones((t.order.blocks[0][1], wide), np.float32)
    for start, stop in t.order.blocks:
        s = slice(start, stop)
        before[s] = c = chance[:stop - start]
        other = 1 - c
        mass[s] = whole = c * mass_1[s] + other * mass_2[s]
        chance = (c * out_1[s] + back[s] * other * out_2[s]) / whole
    bits = np.log2(t.symbols * mass)
    if not changes:
        return bits
    return (bits, *(t.changed[:, None] * (before * a + (1 - before) * b) / mass for a, b in ((out_1, out_2), (own_1, own_2))))


def alone(t: Tables, mean, owner, rounds: int = 8) -> tuple:
    """As ``fitted``, for people who are each read under trusts of their own: ``mean`` [people, letters in reading order] averages the
    letters of one person, ``owner`` is the person of every letter."""
    mean, x = csr_matrix(mean).astype(np.float32), np.tile(START, (mean.shape[0], 1))
    for _ in range(rounds):
        before = x.copy()
        for which in range(3):
            x[:, which] = (mean @ followed(t, *(None if k == which else x[owner, k] for k in range(3)))).argmax(1)
        if np.array_equal(before, x):
            break
    return x, (mean @ np.column_stack(followed(t, *x[owner].T, changes=True))).astype(float)


def fitted(t: Tables, mean, groups, rounds: int = 8) -> tuple:
    """The two trusts and the recovery for several groups that read the same letters: positions [groups, 3] and, under them, mean shared
    bits, rescues and captures [groups, 3].

    ``mean`` [rows, letters in reading order] averages the letters of, say, one person; ``groups`` [groups, rows] says how much each row
    counts in a group. Groups that come by the same trusts share the pass over the letters."""
    mean, groups, known = csr_matrix(mean).astype(np.float32), np.asarray(groups, float), {}
    x = np.tile(START, (len(groups), 1))

    def bits(which, given):
        if (which, *given) not in known:
            known[(which, *given)] = (mean @ followed(t, *given[:which], None, *given[which:])).astype(float)
        return known[(which, *given)]

    for _ in range(rounds):
        before = x.copy()
        for which in range(3):
            rest = np.delete(x, which, 1)
            for given in np.unique(rest, axis=0):
                of = (rest == given).all(1)
                x[of, which] = (groups[of] @ bits(which, given.tolist())).argmax(1)
        if np.array_equal(before, x):
            break
    found = np.empty((len(x), 3))
    for one in np.unique(x, axis=0):
        of = (x == one).all(1)
        found[of] = groups[of] @ (mean @ np.column_stack(followed(t, *one.tolist(), changes=True))).astype(float)
    return x, found / groups.sum(1, keepdims=True)


class Readers:
    """Who reads which letters. For every set of letters [sets, letters] the forecast is made for crowds of people [crowds, people], the
    first of which holds everybody, and for every person alone; for the set number ``draw_set`` also for drawn participants [draws, people].
    In a crowd every person counts by weight, whatever the number of letters; who has no letters in a set is left out."""

    def __init__(self, messages, sets, person, crowds=None, draws=None, draw_set: int = 0) -> None:
        self.order, sets, person = order_of(messages), np.asarray(sets, bool), np.asarray(person)
        self.sets, self.people, self.parts = len(sets), person.max() + 1, []
        rows = self.sets * self.people
        self.mean = self.averaging(sets, person, self.order.letters, rows)
        self.some = (np.diff(self.mean.indptr) > 0).reshape(self.sets, -1)
        self.crowds = np.ones((1, self.people)) if crowds is None else np.asarray(crowds, float)
        self.draws = np.zeros((0, self.people)) if draws is None else np.asarray(draws, float)

        def in_set(i, people):
            return (people * self.some[i]) @ np.eye(rows)[i * self.people:(i + 1) * self.people]
        self.groups = np.vstack([*(in_set(i, self.crowds) for i in range(self.sets)), in_set(draw_set, self.draws)])
        place = np.argsort(self.order.letters)  # where every letter stands in the reading order
        for one in sets:  # a person alone needs only the messages with letters of the set
            order = order_of([m for m in messages if one[m].any()])
            self.parts.append((place[order.letters], order, self.averaging(one[None], person, order.letters, self.people), person[order.letters]))

    @staticmethod
    def averaging(sets, person, letters, rows):
        """Means over the letters of every set and person, [set and person, letters in the given order]."""
        k, letter = np.nonzero(sets[:, letters])
        row = k * (rows // len(sets)) + person[letters][letter]
        return csr_matrix((1 / np.bincount(row, minlength=rows)[row], (row, letter)), shape=(rows, len(letters)))

    def read(self, t: Tables) -> dict:
        """Chances of rescues and captures: ``follows`` [set, crowd, 2]; ``follows_common`` [set, person, 2], every person under the trusts of
        everybody; ``follows_alone`` [set, person, 2], every person under trusts of their own; ``follows_fit`` [set, 3], the trusts and the
        recovery of everybody; ``follows_draws`` [draw, 2]."""
        x, found = fitted(t, self.mean, self.groups)
        crowds, own = self.sets * len(self.crowds), []
        fit = x[:crowds:len(self.crowds)]
        common = np.stack([(self.mean[i * self.people:(i + 1) * self.people] @ np.column_stack(followed(t, *one.tolist(), changes=True)))[:, 1:] for i, one in enumerate(fit)])
        for letters, order, mean, owner in self.parts:
            own.append(alone(Tables(*(k[letters] for k in t[:4]), t.symbols, order), mean, owner)[1][:, 1:])
        out = {"follows": found[:crowds, 1:].reshape(self.sets, -1, 2), "follows_common": common, "follows_alone": np.stack(own), "follows_fit": fit, "follows_draws": found[crowds:, 1:]}
        for k in ("follows_common", "follows_alone"):
            out[k][~self.some] = np.nan
        return out
