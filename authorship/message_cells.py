"""Messages typed with recorded selections: which selection stands for each letter, in three ALS cohorts.

``Cells`` holds the letters of many messages: who types them, the wanted symbols, the messages as arrays of letter
positions, and the recorded selection behind each letter. A selection recorded for another symbol is relabelled by
exchanging the evidence of the two symbols (first cohort), of the two rows and the two columns (second cohort, whose
flashes light rows and columns) or of the two keys (third cohort). The language model never sees the wanted symbols.
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence

import numpy as np
import pandas as pd

from authorship.calibration import fit_temperature
from authorship.grid import SYMBOLS, symbol_index
from authorship.speller_systems import KEYS, normalised, scaled

PROJECT = Path(__file__).resolve().parents[1]
STORED = PROJECT / "output" / "free_composition" / "cells"
COHORTS = PROJECT / "output" / "als_cohorts"
ANSWERS = PROJECT / "results" / "inputs" / "als_typed_answers.tsv"
KINDS = {"everyday": "conversational", "names": "rare_names", "random": "random_strings", "digits": "digit_strings"}
SECOND_GRID = ("ABCDEF", "GHIJKL", "MNOPQR", "STUVWX", "YZ1234", "56789 ")
THIRD_KEYS = [symbol_index(c) for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ "]  # the 28 keys without the delete key


@dataclass
class Cells:
    people: np.ndarray  # participant of every letter
    targets: np.ndarray
    messages: List[np.ndarray]
    rows: np.ndarray  # recorded selection of every letter
    row_targets: np.ndarray  # symbol that selection was recorded for

    @property
    def person_code(self):
        return np.unique(self.people, return_inverse=True)[1]

    @property
    def message_code(self):
        code = np.zeros(len(self.targets), int)
        for i, m in enumerate(self.messages):
            code[m] = i
        return code

    def of(self, people) -> "Cells":
        """The letters of some participants."""
        keep = np.isin(self.people, list(people))
        place = np.cumsum(keep) - 1
        return Cells(self.people[keep], self.targets[keep], [place[m] for m in self.messages if keep[m[0]]],
                     self.rows[keep], self.row_targets[keep])


def exchange(values, a, b):
    """Values (..., letters, symbols) with symbols ``a`` and ``b`` of every letter exchanged."""
    out, i = np.array(values), np.arange(len(a))
    out[..., i, a], out[..., i, b] = values[..., i, b], values[..., i, a]
    return out


def stored_cells(kind: str, passes: Sequence[int], selections: pd.DataFrame) -> Cells:
    """The assignment of selections to letters of the study's simulated conversational spelling."""
    columns = ["participant", "pass_index", "message_id", "position", "target", "source_relative_path",
               "source_trial_number", "source_target"]
    table = pd.concat([pd.read_parquet(
        STORED / f"rows__{KINDS[kind]}__ngram5_kn__swlda8__fixed__none__pass{p:02d}.parquet", columns=columns) for p in passes])
    table = table.sort_values(["participant", "pass_index", "message_id", "position"], kind="stable").reset_index(drop=True)
    row = {key: i for i, key in enumerate(map(tuple, selections[KEYS].to_numpy()))}
    messages = [np.asarray(i) for _, i in table.groupby(["participant", "pass_index", "message_id"], sort=False).indices.items()]
    return Cells(table["participant"].to_numpy(), table["target"].map(symbol_index).to_numpy(int), messages,
                 np.array([row[k] for k in zip(table["source_relative_path"], table["source_trial_number"])]),
                 table["source_target"].map(symbol_index).to_numpy(int))


def texts_of(cells: Cells) -> List[str]:
    """Different messages, sorted."""
    letters = np.array(SYMBOLS, dtype=object)[cells.targets]
    return sorted({"".join(letters[m]) for m in cells.messages})


def typed_answers(only_letters: bool = False) -> List[str]:
    """Sentences typed by a woman with ALS, in the symbols of the grid (letters, 1-9 and space)."""
    with ANSWERS.open() as handle:
        rows = list(csv.DictReader((line for line in handle if not line.startswith("#")), delimiter="\t"))
    parts = [s for r in rows for s in re.split(r"(?<=[.!?])\s+", r["text"])]
    out = [re.sub(r"\s+", " ", re.sub(r"[^A-Z1-9 ]", "", s.upper())).strip() for s in parts]
    return [s for s in out if len(s) >= 3 and not (only_letters and re.search(r"\d", s))]


def new_cells(people: Sequence[str], texts: Sequence[str], per_person: int, owner, row_targets, rng, same_symbol=True,
              least: int = 1) -> Cells:
    """Give every person ``per_person`` of the texts (all, in order, when there are not more) and draw a recorded
    selection for each letter from the person's own: one recorded for the same symbol when at least ``least`` exist."""
    who, targets, messages, rows, at = [], [], [], [], 0
    for person in people:
        own = np.flatnonzero(owner == person)
        by_symbol = {s: own[row_targets[own] == s] for s in np.unique(row_targets[own])}
        chosen = range(len(texts)) if per_person >= len(texts) else rng.choice(len(texts), per_person, replace=False)
        for k in chosen:
            symbols = [symbol_index(c) for c in texts[k]]
            messages.append(np.arange(at, at + len(symbols)))
            at += len(symbols)
            targets += symbols
            who += [person] * len(symbols)
            for s in symbols:
                same = by_symbol.get(s, ()) if same_symbol else ()
                rows.append(rng.choice(same if len(same) >= least else own))
    rows = np.array(rows)
    return Cells(np.array(who), np.array(targets), messages, rows, np.asarray(row_targets)[rows])


def halved(owner, rng) -> np.ndarray:
    """Every person's recorded selections in two halves drawn at random: True for ``n // 2`` of a person's ``n``."""
    owner, out = np.asarray(owner), np.zeros(len(owner), bool)
    for person in sorted(set(owner)):
        own = np.flatnonzero(owner == person)
        if len(own) < 2:
            raise ValueError(f"{person} has one recorded selection, which cannot be divided")
        out[rng.permutation(own)[:len(own) // 2]] = True
    return out


def drawn_from(cells: Cells, letter_side, recording_side, owner, row_targets, movable, rng) -> Cells:
    """The same letters of the same people with new recorded selections: a letter with ``letter_side`` True gets one of the person's selections
    with ``recording_side`` True, every other letter one of the rest. Where that side has a selection of the wanted symbol it is taken from
    those, otherwise from the ``movable`` ones, which may stand for another symbol. A selection returns only after all others of its kind."""
    letter_side, recording_side, owner, row_targets, movable = (np.asarray(x) for x in (letter_side, recording_side, owner, row_targets, movable))
    rows = np.full(len(cells.targets), -1)

    def deal(letters, pool):
        rows[letters] = np.concatenate([rng.permutation(pool) for _ in range(-(-len(letters) // len(pool)))])[:len(letters)]
    for person in sorted(set(cells.people)):
        for side in (True, False):
            letters = np.flatnonzero((cells.people == person) & (letter_side == side))
            own = np.flatnonzero((owner == person) & (recording_side == side))
            there = np.isin(cells.targets[letters], row_targets[own])
            for symbol in np.unique(cells.targets[letters[there]]):
                deal(letters[cells.targets[letters] == symbol], own[row_targets[own] == symbol])
            if not there.all():
                if not movable[own].any():
                    raise ValueError(f"{person}: no recorded selection on this side may stand for another symbol")
                deal(letters[~there], own[movable[own]])
    return Cells(cells.people, cells.targets, cells.messages, rows, row_targets[rows])


class SecondCohort:
    """Eight people with ALS, row and column flashes, ten repetitions."""

    amounts = (1, 2, 3, 5, 10)

    def __init__(self) -> None:
        data = np.load(COHORTS / "second.npz")
        place = {symbol_index(c): (r, k) for r, line in enumerate(SECOND_GRID) for k, c in enumerate(line)}
        self.row_of, self.column_of = (np.array([place[s][i] for s in range(36)]) for i in (0, 1))
        self.person, self.row, self.column, self.evidence = (data[k] for k in ("person", "row", "column", "evidence"))
        lookup = {v: k for k, v in place.items()}
        self.targets = np.array([lookup[r, c] for r, c in zip(self.row, self.column)])
        self.people = sorted(set(self.person))

    def posteriors(self, cells: Cells, repetitions: int) -> np.ndarray:
        evidence = self.evidence[:, repetitions - 1]
        rows, columns = evidence[:, :6], evidence[:, 6:]
        recorded = normalised(rows[:, self.row_of] + columns[:, self.column_of])
        temperature = np.ones(len(cells.targets))
        for person in self.people:
            others = self.person != person
            temperature[cells.people == person] = fit_temperature(recorded[others], self.targets[others])
        moved = (exchange(rows[cells.rows], self.row[cells.rows], self.row_of[cells.targets])[:, self.row_of]
                 + exchange(columns[cells.rows], self.column[cells.rows], self.column_of[cells.targets])[:, self.column_of])
        return scaled(normalised(moved), temperature)


class ThirdCohort:
    """Five people with ALS, single characters, dry electrodes, several visits. Every person's temperature comes from
    the same person's other visits."""

    def __init__(self) -> None:
        data = np.load(COHORTS / "third.npz")
        keys = [i for i in range(28) if i != 26]  # 26 is the delete key
        self.person, self.visit = data["person"], data["visit"]
        place = np.full(28, -1)
        place[keys] = THIRD_KEYS
        self.targets = place[data["target"]]
        self.people = sorted(set(self.person))
        self.recorded = np.zeros((len(self.person), 36))
        temperature = np.ones(len(self.person))
        rows = normalised(data["evidence"][:, keys])
        within = np.array([THIRD_KEYS.index(t) for t in self.targets])
        for person in self.people:
            for visit in np.unique(self.visit[self.person == person]):
                now = (self.person == person) & (self.visit == visit)
                temperature[now] = fit_temperature(rows[(self.person == person) & ~now], within[(self.person == person) & ~now])
        self.recorded[:, THIRD_KEYS] = scaled(rows, temperature)

    def posteriors(self, cells: Cells) -> np.ndarray:
        return exchange(self.recorded[cells.rows], cells.row_targets, cells.targets)

    @staticmethod
    def restricted(row):
        """A prior over the 27 keys."""
        out = np.zeros(36)
        out[THIRD_KEYS] = row[THIRD_KEYS]
        return out / out.sum()
