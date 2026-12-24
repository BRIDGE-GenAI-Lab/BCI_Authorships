"""Outcomes of one typed message: words, word errors, and whether a wrong message still reads as real words."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Iterable, Set

from authorship.replay_text import fold_to_grid, load_comm2, load_messages

CORPORA = Path(__file__).resolve().parents[1] / "data" / "replay_corpora"


def word_errors(target: str, output: str) -> int:
    """Insertions, deletions and substitutions of whole words between the output and the target."""
    a, b = target.split(), output.split()
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        previous, row = row, [i]
        for j, y in enumerate(b, 1):
            row.append(min(previous[j] + 1, row[-1] + 1, previous[j - 1] + (x != y)))
    return row[-1]


def words_right(target: str, output: str) -> int:
    """Words whose letters and whose spaces on both sides are right (output and target have the same length)."""
    right, start = 0, 0
    for word in target.split(" "):
        end = start + len(word)
        right += (output[start:end] == word and (start == 0 or output[start - 1] == " ")
                  and (end >= len(output) or output[end] == " "))
        start = end + 1
    return right


def only_real_words(output: str, words: Set[str]) -> bool:
    parts = output.split()
    return bool(parts) and all(w in words for w in parts)


def real_words(more: Iterable[str] = (), least: int = 3) -> Set[str]:
    """Words of the Brown corpus seen at least ``least`` times, every word of the message corpora and of ``more``, and
    the digits. One-letter words other than A and I do not count."""
    from nltk.corpus import brown

    count = Counter(w for token in brown.words() for w in fold_to_grid(token).split())
    words = {w for w, n in count.items() if n >= least and any(c.isalpha() for c in w)}
    test = next(p for p in sorted((CORPORA / "imagine").rglob("*test*")) if p.is_file() and not p.name.startswith("._"))
    for message in (*load_comm2(CORPORA / "comm2" / "comm2.txt"), *load_messages(test), *more):
        words.update(message.split())
    return {w for w in words if len(w) > 1 or w in ("A", "I")} | set("123456789")
