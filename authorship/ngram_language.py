"""The study's Brown-corpus n-grams as languages for ``free_text``: an interpolated Kneser-Ney model trained at each order,
and the letter frequencies of the corpus at order 1."""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from authorship.attribution import N_SYMBOLS
from authorship.calibration import fit_temperature
from authorship.free_text import NgramContexts
from authorship.grid import symbol_index
from authorship.ngram_fast import KneserNeyTable
from authorship.priors import load_brown_corpus, normalize_corpus
from authorship.speller_systems import target_indices

ORDERS = (3, 4, 5)


class LetterFrequencies:
    """How often each symbol occurs in a text, whatever was written before it."""

    def __init__(self, text: str) -> None:
        count = np.bincount([symbol_index(c) for c in normalize_corpus(text)], minlength=N_SYMBOLS)
        self._row = count / count.sum()

    def prior(self, context: str) -> np.ndarray:
        return self._row


@lru_cache(maxsize=None)
def brown_model(order: int):
    return KneserNeyTable(load_brown_corpus(), order) if order > 1 else LetterFrequencies(load_brown_corpus())


class NgramLanguage:
    """``contexts(order)`` is a language for ``free_text``; ``restrict`` changes every row, for a speller with fewer keys."""

    def __init__(self, restrict=lambda row: row, models=ORDERS) -> None:
        self.restrict, self.models = restrict, tuple(models)

    def prior(self, context: str, order: int) -> np.ndarray:
        return self.restrict(brown_model(order).prior(context))

    def contexts(self, order):
        return NgramContexts(lambda text: self.prior(text, order), order)

    def temperature(self, order, table, rows):
        """Fitted on the archived contexts of some selections, as for the study's other priors."""
        contexts = table["context_prefix"].iloc[rows]
        prior = {c: brown_model(order).prior(c) for c in contexts.unique()}
        return fit_temperature(np.stack([prior[c] for c in contexts]), target_indices(table)[rows])
