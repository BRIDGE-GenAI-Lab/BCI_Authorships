"""The forecast of ``audit`` in typed text, where a letter may follow an error.

After an error the language model reads a text that nobody meant, and deserves less trust than after right text. Where the errors are
is unknown, but the posterior of every letter gives the chance that it is right. Every letter is therefore read under two trusts, one in
case the text before it is right and one in case it is not. With c the chance that the text before a letter is right (1 at the start
of a message), r1 and r2 the prior under the two trusts, q the EEG posterior and n symbols:

    evidence of the letter                 S = c sum(q r1) + (1 - c) sum(q r2),   shared bits log2(n S)
    chance that symbol x is the target     g(x) = q(x) (c r1(x) + (1 - c) r2(x)) / S
    chance that the next text is right     (c q(o) r1(o) + recovery (1 - c) q(o) r2(o)) / S,   with o the output,

so the text stays right if it was and the letter is, and after an error a right letter puts it in order again with the chance
``recovery`` (a model that reads the last k letters has forgotten an error after k right ones). The chance that the next text is not right is
followed on its own, from the evidence for the other symbols: 1 minus the first would lose a small chance to rounding, and a letter that the first
trust all but rules out may hang on it. The two trusts and the recovery are those
with the most mean shared bits over the unlabelled letters among all combinations of the trusts in ``audit.GRID`` with the values in
``RECOVERY``. With equal trusts the recovery has no effect and is the first of these.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
from scipy.sparse import csc_matrix, csr_matrix

from authorship.audit import EXPONENTS, GRID, SHARES

RECOVERY = np.array([0.0, 0.1, 0.25, 0.5, 1.0], np.float32)
SETTINGS = (len(RECOVERY), len(GRID), len(GRID))  # a setting: recovery, trust after an error, trust after right text, counted in this order
SPARE = np.stack([np.eye(len(GRID), dtype=bool) & (back > 0) for back in range(len(RECOVERY))]).ravel()  # equal trusts once more with another recovery
AT_ONCE = 48  # messages followed side by side under every setting, so many that the arrays stay small
LEAST = np.finfo(np.float32).tiny  # what a letter without any evidence counts with; this rules the setting out
FACTORS = 8  # evidences multiplied before a logarithm, which takes most of the time; the product of so many single-precision numbers fits double precision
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
    """In reading order, for every letter and trust: sum(q r), q r at the output and at the EEG's own choice, and sum(q r) without the output."""
    mass: np.ndarray
    output: np.ndarray
    own: np.ndarray
    others: np.ndarray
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
    x = Letters(*(v[order.letters] for v in x))

    def under(eeg, both):
        """sum(q r) over some symbols from sum(q) and sum(q p^a) over them."""
        eeg, both = eeg[:, None].astype(np.float32) / np.float32(symbols), both[..., None].astype(np.float32)
        return np.hstack([eeg, (_M * both + (1 - _M) * eeg[..., None]).reshape(len(eeg), -1)])
    output, own = x.output[:, None] * x.prior_output, x.own[:, None] * x.prior_own
    others = np.maximum(1 - x.output, 0), np.maximum(x.met - output, 0)  # in the precision given: little is left beside a sure letter
    return Tables(under(np.ones(len(x.met)), x.met), under(x.output, output), under(x.own, own), under(*others), x.changed, symbols, order)


def followed(t: Tables, right, wrong, recovery, changes: bool = False):
    """Shared bits of every letter, [letters in reading order, candidates]; with ``changes`` also the chances of a rescue and of a capture.

    ``right`` and ``wrong`` are positions in ``GRID``, ``recovery`` one in ``RECOVERY``: a number for all letters, or an array with one for
    every letter (the same within a message). One of the three may be None: all its values are then read side by side."""
    def at(table, x):
        return table if x is None else table[:, x:x + 1] if np.ndim(x) == 0 else np.take_along_axis(table, x[:, None], 1)
    wide = len(GRID) if right is None or wrong is None else len(RECOVERY) if recovery is None else 1
    back = np.broadcast_to(RECOVERY if recovery is None else RECOVERY[recovery][..., None], (len(t.mass), len(RECOVERY) if recovery is None else 1))
    (mass_1, out_1, own_1, rest_1), (mass_2, out_2, own_2, rest_2) = ([at(k, x) for k in t[:4]] for x in (right, wrong))
    mass, before, astray = (np.empty((len(t.mass), wide), np.float32) for _ in range(3))
    c, w = np.ones((t.order.blocks[0][1], wide), np.float32), np.zeros((t.order.blocks[0][1], wide), np.float32)  # the text so far is right, or not
    for start, stop in t.order.blocks:
        s = slice(start, stop)
        before[s], astray[s] = c, w = c[:stop - start], w[:stop - start]
        mass[s] = whole = np.maximum(c * mass_1[s] + w * mass_2[s], LEAST)
        c, w = (c * out_1[s] + back[s] * w * out_2[s]) / whole, (c * rest_1[s] + w * (rest_2[s] + (1 - back[s]) * out_2[s])) / whole
    bits = np.log2(t.symbols * mass)
    if not changes:
        return bits
    return (bits, *(t.changed[:, None] * (before * a + astray * b) / mass for a, b in ((out_1, out_2), (own_1, own_2))))


def alike(mean) -> tuple:
    """Letters that count alike, as (number of the kind for every letter, -1 for a letter that never counts; [rows, kinds] weights)."""
    mean, kinds = csc_matrix(mean), {}
    mean.sort_indices()
    label = np.full(mean.shape[1], -1)
    for letter in np.flatnonzero(np.diff(mean.indptr)):
        of = slice(mean.indptr[letter], mean.indptr[letter + 1])
        label[letter] = kinds.setdefault((mean.indices[of].tobytes(), mean.data[of].tobytes()), (len(kinds), letter))[0]
    return label, csr_matrix(mean[:, [letter for _, letter in kinds.values()]])


def batches(order: Order, label) -> list:
    """The messages in parts of at most ``AT_ONCE``, those whose letters count alike together: [(messages by length, letters at every position)]."""
    first = np.full(order.blocks[0][1], np.iinfo(int).max)  # the smallest kind of every message
    for start, stop in order.blocks:
        of = label[start:stop]
        first[:stop - start] = np.minimum(first[:stop - start], np.where(of < 0, first[:stop - start], of))
    together = np.argsort(first, kind="stable")
    parts = [np.sort(together[i:i + AT_ONCE]) for i in range(0, len(together), AT_ONCE)]
    return [[start + part[:n] for start, stop in order.blocks if (n := np.searchsorted(part, stop - start))] for part in parts]


def every_setting(t: Tables, mean, kinds: tuple = None) -> np.ndarray:
    """Mean shared bits and mean chances of a rescue and of a capture for every row of ``mean`` [rows, letters in reading order], which averages
    letters, under every setting: [3, rows, settings]. ``kinds`` is ``alike(mean)`` if that is known already."""
    (label, weight), trusts = alike(mean) if kinds is None else kinds, len(GRID)
    out = np.zeros((3, weight.shape[0], int(np.prod(SETTINGS))))
    for steps in batches(t.order, label):
        here = np.unique(label[np.concatenate(steps)])
        here = here[here >= 0]
        if not len(here):
            continue
        bits, *events = sums = np.zeros((3, len(here), *SETTINGS))
        for r, back in enumerate(RECOVERY):
            before = np.ones((len(steps[0]), trusts, trusts), np.float32)  # the chance that the text before the letter is right
            astray = np.zeros_like(before)  # and that it is not
            evidence, factors = np.ones((len(here), trusts, trusts)), np.zeros(len(here), int)  # multiplied since the last logarithm
            for letters in steps:
                c, w = before[:len(letters)], astray[:len(letters)]
                mass, output, others = t.mass[letters], t.output[letters], t.others[letters]
                whole = c * mass[:, None]
                whole += w * mass[:, :, None]
                np.maximum(whole, LEAST, out=whole)
                share = 1 / whole
                for i, letter in enumerate(letters):
                    if label[letter] < 0:
                        continue
                    k = np.searchsorted(here, label[letter])
                    evidence[k] *= whole[i]
                    factors[k] += 1
                    if factors[k] == FACTORS:
                        bits[k, r] += np.log2(evidence[k])
                        evidence[k], factors[k] = 1, 0
                    if t.changed[letter]:
                        for of, at in zip(events, (t.output[letter], t.own[letter])):
                            of[k, r] += (c[i] * at + w[i] * at[:, None]) * share[i]
                before = c * output[:, None]
                before += w * (back * output)[:, :, None]
                before *= share
                astray = c * others[:, None]
                astray += w * (others + (1 - back) * output)[:, :, None]
                astray *= share
            bits[:, r] += np.log2(evidence)
        out += [weight[:, here] @ x.reshape(len(here), -1) for x in sums]
    out[0] += np.log2(t.symbols) * (weight @ np.bincount(label[label >= 0], minlength=weight.shape[1]))[:, None]
    if not np.isfinite(out).all():
        raise FloatingPointError("a letter cannot be read under every setting")
    return out


def place_of(bits) -> np.ndarray:
    """The number of the setting with the most shared bits for every row of ``bits`` [rows, settings]."""
    return np.where(SPARE, -np.inf, bits).argmax(-1)


def trusts_of(place) -> np.ndarray:
    """Settings as positions of (trust after right text, trust after an error, recovery), [..., 3]."""
    return np.stack(np.unravel_index(place, SETTINGS)[::-1], -1)


def best_setting(bits) -> np.ndarray:
    return trusts_of(place_of(bits))


def of_groups(means, groups, at_once: int = 256) -> tuple:
    """For groups that weigh the rows [groups, rows] of ``every_setting``: the number of each group's best setting, and its mean shared bits,
    rescues and captures there [groups, 3]."""
    groups = np.asarray(groups, float)
    place = np.concatenate([place_of(groups[i:i + at_once] @ means[0]) for i in range(0, len(groups), at_once)])
    found = np.stack([(groups * of[:, place].T).sum(1) for of in means], 1)
    return place, found / groups.sum(1, keepdims=True)


def fitted(t: Tables, mean, groups) -> tuple:
    """The two trusts and the recovery for several groups that read the same letters: positions [groups, 3] and, under them, mean shared
    bits, rescues and captures [groups, 3].

    ``mean`` [rows, letters in reading order] averages the letters of, say, one person; ``groups`` [groups, rows] says how much each row
    counts in a group."""
    place, found = of_groups(every_setting(t, mean), groups)
    return trusts_of(place), found


class Readers:
    """Who reads which letters. For every set of letters [sets, letters] the forecast is made for crowds of people [crowds, people], the
    first of which holds everybody, and for every person alone; for the set number ``draw_set`` also for drawn participants [draws, people].
    In a crowd every person counts by weight, whatever the number of letters; who has no letters in a set is left out."""

    def __init__(self, messages, sets, person, crowds=None, draws=None, draw_set: int = 0) -> None:
        self.order, sets, person = order_of(messages), np.asarray(sets, bool), np.asarray(person)
        self.sets, self.people = len(sets), person.max() + 1
        rows = self.sets * self.people
        self.mean = self.averaging(sets, person, self.order.letters, rows)
        self.kinds, self.some = alike(self.mean), (np.diff(self.mean.indptr) > 0).reshape(self.sets, -1)
        self.crowds = np.ones((1, self.people)) if crowds is None else np.asarray(crowds, float)
        self.draws = np.zeros((0, self.people)) if draws is None else np.asarray(draws, float)

        def in_set(i, people):
            return (people * self.some[i]) @ np.eye(rows)[i * self.people:(i + 1) * self.people]
        self.groups = np.vstack([*(in_set(i, self.crowds) for i in range(self.sets)), in_set(draw_set, self.draws)])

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
        means, crowds = every_setting(t, self.mean, self.kinds), self.sets * len(self.crowds)
        place, found = of_groups(means, self.groups)
        everybody, alone = place[:crowds:len(self.crowds)], place_of(means[0])
        events = np.moveaxis(means[1:], 0, -1).reshape(self.sets, self.people, -1, 2)  # chances of both events by set, person and setting
        out = {"follows": found[:crowds, 1:].reshape(self.sets, -1, 2), "follows_common": np.stack([of[:, k] for of, k in zip(events, everybody)]),
               "follows_alone": np.take_along_axis(events, alone.reshape(self.sets, -1, 1, 1), 2)[:, :, 0], "follows_fit": trusts_of(everybody), "follows_draws": found[crowds:, 1:]}
        for k in ("follows_common", "follows_alone"):
            out[k][~self.some] = np.nan
        return out
