"""Typing messages from recorded selections with the message hidden from the language model and no error corrected.

Each letter of a message has the neural posterior of one recorded selection (``message_cells`` assigns them). The
target letters are used only to score the result.

``type_messages`` is the ordinary speller: each letter is the symbol with the highest fused probability, and the text
typed so far, right or wrong, is the language model's context. Many spellers (first axis of ``neural``) and many
weights of the language model run side by side; sums per participant are returned.

``decode_messages`` reads a whole message at once: it keeps several possible texts open and returns the most probable
one, so that later letters can correct earlier ones (hidden-Markov and particle-filter spelling, Speier and
colleagues). It also returns the bits each source moved and supplied for the whole text. With F(text) = P(text) Q(text) / Z,
P the language model and Q the product of the neural posteriors, D(F || P) = E_F[log2 Q] - log2 Z and
D(F || Q) = E_F[log2 P] - log2 Z; the expectations are carried along with every text that is kept. The supplied bits
put the true text in place of the expectation.

A language model is any object with ``start(shape)``, ``advance(states, symbols)``, ``lookup(states)``,
``log_lookup(states)`` (base 2) and ``merge_key(states)``: ``NgramContexts`` (exact: only the last ``order - 1`` symbols matter) and ``TextContexts`` (a
neural model reading the whole text; two texts are merged when their last 12 symbols agree).
"""

from __future__ import annotations

from typing import Callable, Dict, List, Sequence

import numpy as np

from authorship.attribution import N_SYMBOLS
from authorship.grid import SYMBOLS, symbol_index
from authorship.information_share import FLOOR

BASE = N_SYMBOLS + 1
SPACE = symbol_index(" ")
MEASURES = (
    "prior_bits", "neural_bits", "changed", "fused_entropy", "neural_entropy", "prior_entropy", "neural_top",
    "harm", "rescue", "correct", "neural_correct", "prior_true_bits", "neural_true_bits", "shared_bits", "letters",
)


class NgramContexts:
    """Rows of an n-gram prior for integer context codes (the last ``order - 1`` symbols, base 37, 0 = none).

    Repeated spaces are collapsed, as ``normalize_corpus`` does before the n-gram reads a context."""

    def __init__(self, score: Callable[[str], np.ndarray], order: int) -> None:
        self.score, self.length, self.size = score, order - 1, BASE ** (order - 1)
        self._row: Dict[int, int] = {}
        self._table = self._log = np.empty((0, N_SYMBOLS))

    def start(self, shape):
        return np.zeros(shape, np.int64)

    def advance(self, states, symbols):
        moved = (states * BASE + symbols + 1) % self.size
        return np.where((symbols == SPACE) & (states % BASE == SPACE + 1), states, moved)

    def text(self, code: int) -> str:
        out = []
        while code:
            code, digit = divmod(code, BASE)
            out.append(SYMBOLS[digit - 1])
        return "".join(reversed(out))

    def merge_key(self, states):
        return states

    def _rows(self, states):
        codes, inverse = np.unique(states, return_inverse=True)
        missing = [int(c) for c in codes if int(c) not in self._row]
        if missing:
            rows = np.stack([self.score(self.text(c)) for c in missing])
            self._row.update({c: len(self._table) + i for i, c in enumerate(missing)})
            self._table = np.concatenate([self._table, rows])
            self._log = np.concatenate([self._log, np.log2(np.maximum(rows, FLOOR))])
        return np.array([self._row[int(c)] for c in codes])[inverse.reshape(np.shape(states))]

    def lookup(self, states):
        rows = self._rows(states)  # may extend the tables, so it comes first
        return self._table[rows]

    def log_lookup(self, states):
        rows = self._rows(states)
        return self._log[rows]

    prefetch = lookup


class TextContexts:
    """Rows of a neural language model for whole texts; ``score`` takes a list of texts and is asked once for each.

    A state is the number of a text in a tree in which every text hangs from the text one letter shorter."""

    def __init__(self, score: Callable[[Sequence[str]], np.ndarray], merge: int = 12) -> None:
        if not 1 <= merge <= 12:
            raise ValueError("at most 12 symbols fit in one merge key")
        self.score, self.merge, self.count = score, merge, 1  # text 0 is the empty text
        self._child = np.full((1024, N_SYMBOLS), -1, np.int32)
        self._parent, self._symbol = np.zeros(1024, np.int32), np.zeros(1024, np.int8)
        self._tail, self._scored = np.zeros(1024, np.int64), np.zeros(1024, bool)
        self._rows = np.zeros((1024, N_SYMBOLS), np.float32)

    def _grow(self, more: int) -> np.ndarray:
        need = self.count + more
        if need > len(self._parent):
            size = max(need, 2 * len(self._parent))
            for name in ("_child", "_parent", "_symbol", "_tail", "_scored", "_rows"):
                old = getattr(self, name)
                new = np.full((size, *old.shape[1:]), -1 if name == "_child" else 0, old.dtype)
                new[:len(old)] = old
                setattr(self, name, new)
        new = np.arange(self.count, need)
        self.count = need
        return new

    def start(self, shape):
        return np.zeros(shape, np.int64)

    def advance(self, states, symbols):
        states, symbols = np.broadcast_arrays(states, symbols)
        missing = self._child[states, symbols] < 0
        if missing.any():
            pairs = np.unique(states[missing].astype(np.int64) * N_SYMBOLS + symbols[missing])
            parent, symbol = np.divmod(pairs, N_SYMBOLS)
            new = self._grow(len(pairs))
            self._child[parent, symbol] = new
            self._parent[new], self._symbol[new] = parent, symbol
            self._tail[new] = self._tail[parent] % BASE ** (self.merge - 1) * BASE + symbol + 1
        return self._child[states, symbols].astype(np.int64)

    def merge_key(self, states):
        return self._tail[states]

    def text(self, state: int) -> str:
        out = []
        while state:
            out.append(SYMBOLS[self._symbol[state]])
            state = self._parent[state]
        return "".join(reversed(out))

    def prefetch(self, states):
        wanted = np.unique(states)
        missing = wanted[~self._scored[wanted]]
        if len(missing):
            self._rows[missing] = np.asarray(self.score([self.text(i) for i in missing]), np.float32)
            self._scored[missing] = True

    def lookup(self, states):
        self.prefetch(states)
        return self._rows[states].astype(float)

    def log_lookup(self, states):
        return np.log2(np.maximum(self.lookup(states), FLOOR))

    def scored(self):
        """(texts, rows) of everything asked so far."""
        states = np.flatnonzero(self._scored)
        return [self.text(i) for i in states], self._rows[states]

    def add(self, texts: Sequence[str], rows) -> None:
        """Rows that need not be asked again."""
        lengths = np.array([len(t) for t in texts])
        states = np.zeros(len(texts), np.int64)
        for position in range(lengths.max(initial=0)):
            live = np.flatnonzero(lengths > position)
            states[live] = self.advance(states[live], np.array([symbol_index(texts[i][position]) for i in live]))
        self._rows[states], self._scored[states] = rows, True


def weighted_prior(rows, exponents):
    """Prior rows raised to an exponent (weight / temperature) and normalised."""
    logs = np.log(np.maximum(rows, FLOOR)) * exponents
    logs -= logs.max(-1, keepdims=True)
    out = np.exp(logs)
    return out / out.sum(-1, keepdims=True)


def type_messages(neural, targets, messages: Sequence[np.ndarray], people, sets, language, exponents,
                  per_letter: Callable | None = None):
    """Type every message with every speller and weight; return sums [speller, weight, set, participant, measure].

    ``neural`` (spellers, letters, 36) are calibrated posteriors, ``messages`` lists each message's letters in order,
    ``people`` is the participant number of each letter, ``sets`` (sets, letters) marks the letters that count in each
    set, ``exponents`` (weights,) or (spellers, weights) are weight / temperature. ``per_letter(rows, values, emitted)``,
    if given, receives each step's measures and symbols."""
    neural, targets, people = np.asarray(neural, float), np.asarray(targets, int), np.asarray(people, int)
    sets = np.asarray(sets, bool)
    spellers, exponents = len(neural), np.asarray(exponents, float)
    exponents = np.broadcast_to(exponents, (spellers, exponents.shape[-1]))
    weights, n_people = exponents.shape[1], people.max() + 1
    log_neural = np.log2(np.maximum(neural, FLOOR))
    neural_entropy, neural_top, own = -(neural * log_neural).sum(-1), neural.max(-1), neural.argmax(-1)
    lengths = np.array([len(m) for m in messages])
    states = language.start((spellers, weights, len(messages)))
    sums = np.zeros((spellers, weights, len(sets), n_people, len(MEASURES)))
    for position in range(lengths.max()):
        live = np.flatnonzero(lengths > position)
        rows = np.array([messages[m][position] for m in live])
        shape = (spellers, weights, len(rows))
        # with z = sum of q p, log2 f = log2 q + log2 p - log2 z: every measure follows from three sums over the symbols
        log_prior = language.log_lookup(states[:, :, live]) * exponents[:, :, None, None]
        log_prior -= log_prior.max(-1, keepdims=True)
        prior = np.exp2(log_prior)
        size = prior.sum(-1, keepdims=True)
        prior /= size
        log_prior -= np.log2(size)
        q, log_q = neural[:, rows], log_neural[:, rows]
        fused = q[:, None] * prior
        z = fused.sum(-1, keepdims=True)
        fused /= z
        log_z = np.log2(np.maximum(z[..., 0], FLOOR))
        mean_q, mean_p = np.einsum("swnx,snx->swn", fused, log_q), np.einsum("swnx,swnx->swn", fused, log_prior)
        target, emitted = targets[rows], fused.argmax(-1)
        letter = np.arange(len(rows))
        mine = np.broadcast_to(own[:, None, rows], shape)
        right, own_right = emitted == target, mine == target
        values = np.stack([
            mean_p - log_z, mean_q - log_z, emitted != mine, log_z - mean_q - mean_p,
            np.broadcast_to(neural_entropy[:, None, rows], shape), -np.einsum("swnx,swnx->swn", prior, log_prior),
            np.broadcast_to(neural_top[:, None, rows], shape), own_right & ~right, right & ~own_right, right, own_right,
            log_prior[:, :, letter, target] - log_z, np.broadcast_to(log_q[:, letter, target][:, None], shape) - log_z,
            log_z + np.log2(N_SYMBOLS), np.ones(shape),
        ], -1)
        for k, member in enumerate(sets[:, rows]):
            hot = np.zeros((len(rows), n_people))
            hot[letter, people[rows]] = member
            sums[:, :, k] += np.einsum("swnm,np->swpm", values, hot, optimize=True)
        if per_letter is not None:
            per_letter(rows, dict(zip(MEASURES, np.moveaxis(values, -1, 0))), emitted)
        states[:, :, live] = language.advance(states[:, :, live], emitted)
    return sums


def _step(states, mass, logs, q, exponent, language, keep, cover):
    """One letter for all open texts of a message. ``logs`` rows: expected log2 Q, expected log2 P, best log2 (PQ), log2 P of that text."""
    prior = weighted_prior(language.lookup(states), exponent)
    log_prior, log_neural = np.log2(np.maximum(prior, FLOOR)), np.log2(np.maximum(q, FLOOR))
    joint = mass[:, None] * prior * q
    total = joint.sum()
    flat = joint.ravel() / total
    size = min(4 * keep, len(flat))
    top = np.argpartition(-flat, size - 1)[:size]
    parent, symbol = np.divmod(top, N_SYMBOLS)
    follow = language.advance(states[parent], symbol)
    share = flat[top]
    best = logs[2, parent] + log_prior[parent, symbol] + log_neural[symbol]
    order = np.argsort(-best, kind="stable")  # the first of each merged group is its most probable text
    _, first, group = np.unique(language.merge_key(follow)[order], return_index=True, return_inverse=True)
    index = np.empty(len(top), int)
    index[order] = group
    merged = np.bincount(index, share)
    expect_q = np.bincount(index, share * (logs[0, parent] + log_neural[symbol])) / np.maximum(merged, FLOOR)
    expect_p = np.bincount(index, share * (logs[1, parent] + log_prior[parent, symbol])) / np.maximum(merged, FLOOR)
    chosen = order[first]
    kept = np.argsort(-merged, kind="stable")[:keep]
    if cover < 1.0:
        kept = kept[:np.searchsorted(np.cumsum(merged[kept]) / merged.sum(), cover) + 1]
    chosen = chosen[kept]
    own_p = logs[3, parent] + log_prior[parent, symbol]
    new_logs = np.stack([expect_q[kept], expect_p[kept], best[chosen], own_p[chosen]])
    return follow[chosen], merged[kept] / merged[kept].sum(), new_logs, parent[chosen], symbol[chosen], np.log2(total)


def decode_messages(neural, targets, messages: Sequence[np.ndarray], language, exponent: float, keep: int = 40,
                    cover: float = 1.0) -> dict:
    """Most probable whole text of every message for one speller at one weight.

    At most ``keep`` texts stay open after each letter; with ``cover`` below 1, only the most probable ones that together
    hold that share of the probability (fewer questions to a slow language model).

    Returns ``text`` (symbol of every letter) and, per message, ``letters``, ``neural_bits``, ``prior_bits`` (moved, in
    total over the text), ``neural_true_bits``, ``prior_true_bits`` (supplied), ``shared_bits`` and ``probability`` of the
    final text. Shared bits, log2 Z + letters * log2 36, are those either source could have supplied: they are the same
    whatever the true text is, so they need no label, and they are the log-likelihood ratio by which the EEG favours the
    language model at this weight over a flat one. ``text_prior_bits`` is log2 P of the returned text: how probable the language
    model alone finds it."""
    neural, targets = np.asarray(neural, float), np.asarray(targets, int)
    log_neural = np.log2(np.maximum(neural, FLOOR))
    text = np.full(len(neural), -1)
    n = len(messages)
    open_ = [dict(states=language.start(1), mass=np.ones(1), logs=np.zeros((4, 1)), back=[], z=0.0) for _ in range(n)]
    true_states, true_p, true_q = language.start(n), np.zeros(n), np.zeros(n)
    lengths = np.array([len(m) for m in messages])
    for position in range(lengths.max()):
        live = np.flatnonzero(lengths > position)
        language.prefetch(np.concatenate([open_[m]["states"] for m in live] + [true_states[live]]))
        rows = np.array([messages[m][position] for m in live])
        right = weighted_prior(language.lookup(true_states[live]), exponent)[np.arange(len(live)), targets[rows]]
        true_p[live] += np.log2(np.maximum(right, FLOOR))
        true_q[live] += log_neural[rows, targets[rows]]
        true_states[live] = language.advance(true_states[live], targets[rows])
        for m, row in zip(live, rows):
            s = open_[m]
            s["states"], s["mass"], s["logs"], parent, symbol, z = _step(
                s["states"], s["mass"], s["logs"], neural[row], exponent, language, keep, cover)
            s["back"].append((parent, symbol))
            s["z"] += z
    out: Dict[str, List[float]] = {k: [] for k in ("letters", "neural_bits", "prior_bits", "neural_true_bits",
                                                   "prior_true_bits", "shared_bits", "probability", "text_prior_bits")}
    for m, s in enumerate(open_):
        at = int(s["logs"][2].argmax())
        out["letters"].append(len(messages[m]))
        out["neural_bits"].append(float((s["mass"] * s["logs"][0]).sum() - s["z"]))
        out["prior_bits"].append(float((s["mass"] * s["logs"][1]).sum() - s["z"]))
        out["neural_true_bits"].append(float(true_q[m] - s["z"]))
        out["prior_true_bits"].append(float(true_p[m] - s["z"]))
        out["shared_bits"].append(float(s["z"] + len(messages[m]) * np.log2(N_SYMBOLS)))
        out["probability"].append(float(2.0 ** min(s["logs"][2, at] - s["z"], 0.0)))
        out["text_prior_bits"].append(float(s["logs"][3, at]))
        for row, (parent, symbol) in zip(messages[m][::-1], s["back"][::-1]):
            text[row] = symbol[at]
            at = parent[at]
    return {"text": text, **{k: np.array(v) for k, v in out.items()}}
