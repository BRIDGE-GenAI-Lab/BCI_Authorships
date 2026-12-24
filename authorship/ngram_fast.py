"""The study's Kneser-Ney character n-gram counted and read with array operations.

``CharNgramKNPrior`` trains and reads nltk's interpolated Kneser-Ney model one symbol at a time. ``KneserNeyTable``
counts the same padded text with numpy and evaluates the same formula for all 36 symbols at once (nltk's discount;
continuation counts below the highest order). ``tests/test_free_text.py`` checks the values against ``CharNgramKNPrior``.
"""

from __future__ import annotations

import numpy as np

from authorship.grid import SYMBOLS
from authorship.priors import normalize_corpus

DISCOUNT = 0.1  # default of nltk.lm.KneserNeyInterpolated
START, END, BASE = len(SYMBOLS), len(SYMBOLS) + 1, len(SYMBOLS) + 2  # padding marks before and after the text
_INDEX = {symbol: i for i, symbol in enumerate(SYMBOLS)}


class KneserNeyTable:
    def __init__(self, text: str, order: int = 5) -> None:
        if order < 2:
            raise ValueError("a Kneser-Ney table needs an order of at least 2")
        self.order, self.name = order, f"ngram{order}_kn"
        letters = np.array([_INDEX[c] for c in normalize_corpus(text)])
        padded = np.concatenate([np.full(order - 1, START), letters, np.full(order - 1, END)]).astype(np.int64)
        self._raw, self._continuation, self._memo = {}, {}, {}
        for length in range(2, order + 1):
            codes = np.zeros(len(padded) - length + 1, np.int64)
            for j in range(length):
                codes = codes * BASE + padded[j:len(padded) - length + 1 + j]
            codes, counts = np.unique(codes, return_counts=True)
            context, symbol = np.divmod(codes, BASE)
            first = np.flatnonzero(np.r_[True, context[1:] != context[:-1]])
            for a, b in zip(first, np.r_[first[1:], len(codes)]):
                values, grid = np.zeros(len(SYMBOLS)), symbol[a:b] < len(SYMBOLS)
                values[symbol[a:b][grid]] = counts[a:b][grid]
                key = self._digits(int(context[a]), length - 1)
                self._raw[key] = (values, float(counts[a:b].sum()), int(b - a))
                entry = self._continuation.setdefault(key[1:], [np.zeros(len(SYMBOLS)), 0])
                entry[0] += values > 0
                entry[1] += int(b - a)

    @staticmethod
    def _digits(code: int, length: int) -> tuple:
        out = []
        for _ in range(length):
            code, digit = divmod(code, BASE)
            out.append(digit)
        return tuple(reversed(out))

    def _scores(self, context: tuple) -> np.ndarray:
        found = self._memo.get(context)
        if found is not None:
            return found
        if not context:
            counts, total = self._continuation[()]
            scores = counts / total
        elif context not in self._raw:
            scores = self._scores(context[1:])
        else:
            values, total, kinds = self._raw[context]
            if len(context) + 1 < self.order:
                values, total = self._continuation.get(context, (np.zeros(len(SYMBOLS)), 0))
            lower = self._scores(context[1:])
            scores = (np.maximum(values - DISCOUNT, 0.0) + DISCOUNT * kinds * lower) / total if total else lower
        self._memo[context] = scores
        return scores

    def prior(self, context: str) -> np.ndarray:
        window = normalize_corpus(context)[-(self.order - 1):]
        scores = self._scores(tuple(_INDEX[c] for c in window))
        return scores / scores.sum()
