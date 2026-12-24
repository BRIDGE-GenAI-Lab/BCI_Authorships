"""Text targets for the closed-loop replay.

Three kinds of target are folded onto the speller grid (A-Z, space, digits 1-9):

* conversational AAC messages from openly licensed corpora (``load_messages``),
* rare personal names drawn from the national names file (``rare_names``),
* uniformly random letter strings (``random_strings``), which a language model cannot
  predict.

Every target string returned here contains grid symbols only, with no leading, trailing
or doubled spaces.
"""

from __future__ import annotations

import csv
import io
import unicodedata
import zipfile
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from authorship.grid import SYMBOLS

GRID_CHARACTERS = frozenset(SYMBOLS) - {" "}
MIN_MESSAGE_CHARACTERS = 2
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def fold_to_grid(text: str) -> str:
    """Fold arbitrary text onto the 36-symbol grid.

    Accented letters are reduced to their base letter (NFKD, combining marks removed),
    letters are upper-cased, and only A-Z and the digits 1-9 are kept. Any run of
    whitespace becomes one space. Every other character, including ``0``, punctuation and
    apostrophes, is dropped without leaving a space behind. Leading and trailing spaces
    are removed.
    """
    decomposed = unicodedata.normalize("NFKD", text)
    stripped = "".join(
        character for character in decomposed if not unicodedata.combining(character)
    )
    kept = []
    for character in stripped.upper():
        if character.isspace():
            kept.append(" ")
        elif character in GRID_CHARACTERS:
            kept.append(character)
    return " ".join("".join(kept).split())


def load_messages_with_counts(
    path: Path, text_column: Optional[int] = None
) -> Tuple[List[str], int]:
    """Read one message per line, fold each onto the grid and return ``(messages, n_dropped)``.

    A message with fewer than two grid characters after folding is dropped and counted.
    A blank line is not a message: it is skipped and not counted. For a tab-separated file
    that carries an identifier before the text (COMM2), ``text_column`` is the zero-based
    column where the text starts; a non-blank line without that column is an error.
    """
    messages: List[str] = []
    n_dropped = 0
    with open(Path(path), encoding="utf-8", errors="strict", newline=None) as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            if text_column is not None:
                parts = line.rstrip("\n").split("\t")
                if len(parts) <= text_column:
                    raise ValueError(f"{path}:{number}: no column {text_column} on this line")
                line = "\t".join(parts[text_column:])
            folded = fold_to_grid(line)
            if len(folded) < MIN_MESSAGE_CHARACTERS:
                n_dropped += 1
                continue
            messages.append(folded)
    return messages, n_dropped


def load_messages(path: Path, text_column: Optional[int] = None) -> List[str]:
    """The folded messages of ``path`` that have at least two grid characters."""
    return load_messages_with_counts(path, text_column)[0]


def load_comm2(path: Path) -> List[str]:
    """The folded COMM2 messages: column 1 of the tab-separated file, the identifier
    in column 0 is not part of the message."""
    return load_messages(path, text_column=1)


def _name_totals(names_zip: Path) -> dict:
    """Total count per name, summed over every ``yobYYYY.txt`` member and both sexes."""
    totals: dict = {}
    with zipfile.ZipFile(Path(names_zip)) as archive:
        for member in sorted(archive.namelist()):
            base = member.rsplit("/", 1)[-1]
            if not (base.startswith("yob") and base.endswith(".txt")):
                continue
            with archive.open(member) as raw:
                reader = csv.reader(io.TextIOWrapper(raw, encoding="utf-8", newline=""))
                for row in reader:
                    if len(row) != 3:
                        continue
                    name, _sex, count = row
                    totals[name] = totals.get(name, 0) + int(count)
    return totals


def rare_names(
    names_zip: Path, min_rank: int = 20000, n: int = 1000, seed: int = 0
) -> List[str]:
    """Upper-case names of 4-8 letters ranked beyond ``min_rank`` in the national file.

    Counts are summed over all years and both sexes and names are ranked by that total
    (rank 1 is the most frequent; ties are ordered alphabetically). Names ranked
    ``min_rank`` or better are excluded before the length filter, so the rank cut-off is
    set by the whole file, not by the 4-8 letter names. ``n`` names are drawn without
    replacement with a generator seeded by ``seed``.
    """
    totals = _name_totals(names_zip)
    ranked = sorted(totals, key=lambda name: (-totals[name], name))
    candidates = [
        name.upper()
        for rank, name in enumerate(ranked, start=1)
        if rank > min_rank and 4 <= len(name) <= 8 and name.isascii() and name.isalpha()
    ]
    if len(candidates) < n:
        raise ValueError(
            f"only {len(candidates)} names of 4-8 letters beyond rank {min_rank}; "
            f"{n} requested"
        )
    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(candidates), size=n, replace=False)
    return [candidates[int(index)] for index in chosen]


def random_strings(n: int = 1000, length: int = 6, seed: int = 0) -> List[str]:
    """``n`` distinct strings of ``length`` letters A-Z, each letter uniform and independent."""
    if n < 0 or length < 1:
        raise ValueError("n must be non-negative and length at least 1")
    if n > len(LETTERS) ** length:
        raise ValueError("more strings requested than exist")
    rng = np.random.default_rng(seed)
    strings: List[str] = []
    seen = set()
    while len(strings) < n:
        letters = rng.integers(0, len(LETTERS), size=length)
        string = "".join(LETTERS[int(i)] for i in letters)
        if string not in seen:
            seen.add(string)
            strings.append(string)
    return strings
