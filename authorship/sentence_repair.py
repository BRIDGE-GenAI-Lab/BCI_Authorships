"""The sentence behind a message that was typed with errors, written by a small language model while the EEG weighs every letter.

A model that writes in pieces of words (``word_pieces``) proposes texts, and the EEG's probabilities of the 36 symbols at every
selection weigh each letter, so that a sentence always has one letter per selection:

    score(text) = weight x log2 P(pieces of the text and its line end) + sum over letters of log2 q'(letter)

``floored`` gives q': the EEG's probabilities with a small part spread over all keys, so that no letter is impossible.
``write_sentences`` keeps, for every number of letters, the best open texts and extends each by whole pieces; a text that can be cut
into pieces in several ways counts once, with its most probable pieces. ``respelled`` then compares these with the model's own pieces.

``ledger`` reads the same quantities as ``free_text.decode_messages`` from the sentences found, without the wanted text: the bits
each source moved, the shared bits, and how certain the first sentence is. Shared bits compare language models: a text without
any language model has 0 of them, so of several readings of the same EEG ``most_supported`` names the one to show.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from functools import lru_cache
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from authorship.attribution import N_SYMBOLS
from authorship.grid import SYMBOLS, symbol_index
from authorship.word_pieces import LONGEST

SPACE = symbol_index(" ")
FLOOR_ON_EEG = 0.05


@dataclass(frozen=True)
class Sentences:
    """Texts (symbols of every letter), the most probable first, with -log2 of their probability under each source."""

    texts: List[np.ndarray]
    model_bits: np.ndarray
    eeg_bits: np.ndarray


class Spelling:
    """Length and symbols of pieces, each looked up once; length 0 for a piece that cannot be typed. Several texts may use it at a time."""

    def __init__(self, letters) -> None:
        self.letters, self.lock = letters, threading.Lock()
        self.length, self.symbols = np.full(0, -1, np.int16), np.zeros((0, LONGEST), np.int8)

    def __call__(self, tokens: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        with self.lock:
            size = int(tokens.max(initial=-1)) + 1
            if size > len(self.length):
                more = max(size, 2 * len(self.length)) - len(self.length)
                self.length = np.concatenate([self.length, np.full(more, -1, np.int16)])
                self.symbols = np.concatenate([self.symbols, np.zeros((more, LONGEST), np.int8)])
            for token in tokens[self.length[tokens] < 0]:
                symbols = self.letters(int(token))
                self.length[token] = 0 if symbols is None else len(symbols)
                if symbols is not None:
                    self.symbols[token, :len(symbols)] = symbols
            return self.length[tokens], self.symbols[tokens]


@lru_cache(maxsize=4)
def _spelling(pieces) -> Spelling:
    return Spelling(pieces.letters)


def floored(neural, floor: float = FLOOR_ON_EEG, keys: Optional[Sequence[int]] = None) -> np.ndarray:
    """(1 - floor) x the EEG's probabilities + floor spread over the keys of the display (all 36, or ``keys``)."""
    neural = np.asarray(neural, float)
    even = np.zeros(N_SYMBOLS)
    even[np.arange(N_SYMBOLS) if keys is None else np.asarray(keys)] = 1.0
    return (1.0 - floor) * neural + floor * even / even.sum()


def typed_letters_only(neural, accuracy) -> np.ndarray:
    """What remains of the EEG when only the typed letter is known: it is right with this accuracy, the other 35 share the rest."""
    neural = np.asarray(neural, float)
    accuracy = np.broadcast_to(np.asarray(accuracy, float), len(neural))
    rows = np.repeat(((1.0 - accuracy) / (N_SYMBOLS - 1))[:, None], N_SYMBOLS, 1)
    rows[np.arange(len(neural)), neural.argmax(1)] = accuracy
    return rows


def _best(waiting, keep: int, spelled: Spelling) -> list:
    """The best different texts among those that reach one number of letters: (letters, log2 P, log2 q', pieces)."""
    if not waiting:
        return []
    score, model, eeg, tokens = (np.concatenate([w[k] for w in waiting]) for k in range(4))
    parent = np.repeat(np.arange(len(waiting)), [len(w[0]) for w in waiting])
    found: Dict[bytes, tuple] = {}
    for k in np.argsort(-score, kind="stable"):
        text, pieces = waiting[parent[k]][4]
        letters = text + spelled.symbols[tokens[k], :spelled.length[tokens[k]]].tobytes()
        if letters not in found:
            found[letters] = (letters, model[k], eeg[k], (*pieces, int(tokens[k])))
            if len(found) == keep:
                break
    return list(found.values())


def write_sentences(neural, pieces, weight: float = 1.0, keep: int = 8, branch: int = 200) -> Sentences:
    """The best sentences with one letter for every row of ``neural`` (``floored`` probabilities, letters x 36).

    ``pieces`` has ``ask(contexts)`` (numbers and log2 probabilities of the likeliest next pieces), ``exactly(context, piece)`` (of
    one piece), ``letters(piece)`` and ``line_end``. At most ``keep`` texts stay open at every number of letters, and each is extended by at most ``branch`` pieces of
    every length. No text starts with a space or holds two in a row. There is no other cut, so a sentence always comes back."""
    n, spelled, reach = len(neural), _spelling(pieces), np.arange(LONGEST)
    with np.errstate(divide="ignore"):
        log_q = np.concatenate([np.log2(np.asarray(neural, float)), np.zeros((LONGEST, N_SYMBOLS))])
    waiting: List[list] = [[] for _ in range(n + 1)]
    open_ = [(b"", 0.0, 0.0, ())]
    for i in range(n):
        if i:
            open_, waiting[i] = _best(waiting[i], keep, spelled), []
        for (text, model, eeg, before), (tokens, bits) in zip(open_, pieces.ask([o[3] for o in open_])):
            length, symbols = spelled(tokens)
            use = (length > 0) & (i + length <= n)
            if not text or text[-1] == SPACE:
                use &= symbols[:, 0] != SPACE
            tokens, length, symbols, own = tokens[use], length[use], symbols[use], model + bits[use]
            weighed = eeg + np.where(reach < length[:, None], log_q[i + reach, symbols], 0.0).sum(1)
            score = weight * own + weighed
            for m in np.unique(length):
                at = np.flatnonzero((length == m) & np.isfinite(score))
                if len(at) > branch:
                    at = np.sort(at[np.argpartition(-score[at], branch - 1)[:branch]])
                if len(at):
                    waiting[i + m].append((score[at], own[at], weighed[at], tokens[at], (text, before)))
    open_ = _best(waiting[n], keep, spelled) if n else open_
    model, eeg = np.array([o[1] for o in open_]), np.array([o[2] for o in open_])
    for k, (tokens, bits) in enumerate(pieces.ask([o[3] for o in open_])):
        end = np.flatnonzero(tokens == pieces.line_end)
        model[k] += bits[end[0]] if len(end) else pieces.exactly(open_[k][3], pieces.line_end)
    order = np.argsort(-(weight * model + eeg), kind="stable")
    return Sentences([np.frombuffer(open_[k][0], np.int8).astype(int) for k in order], -model[order], -eeg[order])


def with_typed(found: Sentences, neural) -> Sentences:
    """The same sentences and, last, the letters that the EEG alone finds likeliest, unless they are there or no sentence can be written
    so. The search can lose them where the language model finds every beginning unlikely, as in digits. ``respelled`` finds their bits."""
    neural = np.asarray(neural)
    typed = neural.argmax(1)
    spaces = typed == SPACE
    if spaces[0] or (spaces[1:] & spaces[:-1]).any() or any(np.array_equal(typed, t) for t in found.texts):
        return found
    return Sentences([*found.texts, typed], np.append(found.model_bits, np.inf), np.append(found.eeg_bits, -np.log2(neural.max(1)).sum()))


def respelled(found: Sentences, bits: Callable[[str], float], weight: float = 1.0) -> Sentences:
    """The same sentences, each with the more probable of two ways to write it: the search's pieces, or the model's own (``bits(text)``).
    The search puts a word that is not among the likeliest pieces together from smaller ones."""
    model = np.minimum(found.model_bits, [bits("".join(SYMBOLS[i] for i in t)) for t in found.texts])
    order = np.argsort(weight * model + found.eeg_bits, kind="stable")
    return Sentences([found.texts[k] for k in order], model[order], found.eeg_bits[order])


def ledger(found: Sentences, letters: int) -> dict:
    """What ``decode_messages`` reports for a whole text, from the sentences found at weight 1."""
    model, eeg = -found.model_bits, -found.eeg_bits
    together = model + eeg
    z = together.max() + np.log2(np.exp2(together - together.max()).sum())
    share = np.exp2(together - z)
    return {"neural_bits": float((share * eeg).sum() - z), "prior_bits": float((share * model).sum() - z),
            "shared_bits": float(z + letters * np.log2(N_SYMBOLS)), "probability": float(share[0]), "text_prior_bits": float(model[0])}


def no_language_model_bits(letters: int, keys: int = N_SYMBOLS) -> float:
    """Shared bits of the plain letters: a flat language model over the keys of the display."""
    return float(letters * np.log2(N_SYMBOLS / keys))


def most_supported(shared_bits: Sequence[float]) -> int:
    """Which reading of the same EEG to show: the one with the most shared bits, the earlier one when two are equal."""
    return int(np.argmax(shared_bits))
