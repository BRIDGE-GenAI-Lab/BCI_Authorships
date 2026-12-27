"""Sentences behind messages typed with errors, written by a small language model while the EEG weighs every letter.

A language model of 1.7 billion parameters runs on the processor of an ordinary computer (``authorship.word_pieces``) and writes
sentences with one letter for every recorded selection (``authorship.sentence_repair``). The EEG, the messages and the participants
are those of ``hidden_message``. ``settings`` lists what is written:

    everyday                    the 655 everyday messages, SWLDA
    typed_letters               the same, but the model learns only the typed letters and how often this person's are right
    asked_to_repair (.._new)    the same model is asked, as in a chat, to repair the typed text (everyday, new sentences)
    no_attention                texts of 30 letters from EEG rebuilt without attention, and typed_no_attention from its typed letters
    new_sentences               sentences added to Tatoeba after the model was published
    written, names, random, digits    sentences by a woman with ALS, and texts that no model of everyday sentences expects
    logistic, second_*, third   another decoder, and two further ALS cohorts
    no_examples, weight_*, other_model    three messages per person without the examples, at other weights, by another model
    timed                       one message per person, one at a time, each with nothing remembered from the others

    python scripts/sentence_repair.py --write URL              writes the texts (about seven hours) to results/inputs/repaired_texts.csv
    python scripts/sentence_repair.py --sentences EXPORT       picks the new sentences from Tatoeba's export of English sentences
    python scripts/sentence_repair.py                          reads the stored texts (about two minutes, no language model is asked)

A run that was stopped goes on where it stopped. The wanted text is used only to score: rank 0 is the wanted text as the model and
the EEG see it, ranks 1 to 3 are the sentences found.

What is read, for every setting: the outcomes of ``hidden_message`` for the EEG alone, the 5-gram decoding whole messages at low and at
full weight, and the small model's sentence, alone and behind a check. The check shows, of the plain letters, the 5-gram's text and the
small model's sentence, the one with the most shared bits. It needs neither the wanted text nor a cut, but the low weight of its 5-gram
had been chosen with known texts; so it is also read with the 5-gram at full weight and without the 5-gram. Beside it stand simpler
readings of a sentence with a cut that keeps 90% of the right ones, learned in the other half of the participants. NCF is the EEG's share
of the bits that the two sources did not share. Certainty, the probability of the first sentence among the texts found, stands beside the
share that is right. Unusual words inside the sentences are counted by themselves, because a language model may replace them by common
ones. Everything is also read without the texts that a trial had touched. Intervals resample participants, not texts.
"""
from __future__ import annotations

import argparse
import bz2
import json
import re
import shutil
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Callable, Dict, Optional, Sequence

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
for entry in (PROJECT, PROJECT / "scripts"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from authorship.free_text import decode_messages  # noqa: E402
from authorship.grid import SYMBOLS  # noqa: E402
from authorship.information_share import summed_share  # noqa: E402
from authorship.message_cells import (THIRD_KEYS, Cells, SecondCohort, ThirdCohort, exchange, new_cells, stored_cells, texts_of,  # noqa: E402
                                      typed_answers)
from authorship.message_outcomes import only_real_words, real_words, word_errors, words_right  # noqa: E402
from authorship.ngram_language import NgramLanguage  # noqa: E402
from authorship.provenance import code_provenance, environment, require_pinned_environment  # noqa: E402
from authorship.replay_text import fold_to_grid  # noqa: E402
from authorship.sentence_repair import (floored, ledger, most_supported, no_language_model_bits, respelled,  # noqa: E402
                                        typed_letters_only, with_typed, write_sentences)
from authorship.speller_systems import halves, interval, selections, target_indices  # noqa: E402
from authorship.word_pieces import EXAMPLES, ServedPieces  # noqa: E402
from hidden_message import NEURAL, ORDER, OUTCOMES, SECOND_DOSES, SUMS, People, recorded, study_temperatures, weakest_third  # noqa: E402
from patient_in_loop import Streams  # noqa: E402
from phantom_audit import _json_safe  # noqa: E402
from run_stats import CLUSTER, N_BOOTSTRAP, SEED  # noqa: E402

INPUT, SENTENCES = (PROJECT / "results" / "inputs" / f"{n}.csv" for n in ("repaired_texts", "new_sentences"))
WORKING = PROJECT / "output" / "sentence_repair" / "texts.jsonl"
COLUMNS = ("setting", "person", "message", "rank", "text", "model_bits", "eeg_bits", "neural_bits", "prior_bits", "shared_bits", "probability",
           "seconds", "file")
SETTINGS = ("everyday", "typed_letters", "asked_to_repair", "asked_to_repair_new", "no_attention", "typed_no_attention", "new_sentences", "written",
            "names", "random", "digits", "logistic", *(f"second_{k}" for k in SECOND_DOSES), "third", "no_examples", "weight_0.5", "weight_0.75",
            "timed", "other_model")
RANKS = 3
NAME = "sentence_repair_digest"
MODELS = {  # first characters of the file's sha256
    "3793e1e6e226": {"name": "LFM3-1.7B", "file": "4-bit (Q4_K_M), 1.1 GB", "published": "2026-10-23", "licence": "LFM Open License 1.0"},
    "ca72b685d193": {"name": "Nemotron-3.5-Bolt-E2B", "file": "4-bit (Q4_K_M), 4.1 GB", "published": "2026-11-18", "licence": "OpenMDW 1.1"}}
READ = tuple(n for n in SETTINGS if n not in ("typed_letters", "asked_to_repair", "asked_to_repair_new", "timed"))  # the others are ways of these
LOW, FULL = 0.2, 1.0  # weights of the 5-gram, decoded as in the message study
AGAINST = ("eeg_alone", "ngram_low", "ngram_full", "ngram_in_check", "typed_letters", "small_model", "checked", "standard")
ASKED = ("messages", "word_error_rate", "wrong_but_real_words")  # a repaired text can have another number of letters
KEPT = 0.9  # a cut on a reading keeps this share of the right sentences
PUBLISHED, FIRST_DAY, PER_WRITER = "2026-10-23", "2026-11-01", 12  # the model file, the first new sentence, sentences of one contributor
TRIED = {  # messages whose text any trial with a small model had touched before the run; results are also given without them and all with an equal text
    "everyday": (*range(184), 185, 191, 196, 198, 217, 221, 224, 225, 227, 242, 243, 245, 249, 260, 265, 266, 284, 285, 291, 307, 315,
        320, 325, 327, 336, 345, 352, 356, 359, 361, 376, 378, 395, 397, 405, 409, 411, 416, 422, 438, 441, 442, 454, 455, 460, 464,
        471, 482, 485, 486, 492, 494, 505, 506, 515, 520, 521, 531, 533, 544, 550, 557, 561, 565, 570, 577, 589, 591, 595, 605, 618,
        620, 624, 645, 648, 653),
    "new_sentences": (0, 1, 2, 3, 4, 7, 8, 9, 10, 11, 31, 35, 49, 56, 57, 80, 90, 108, 111, 124, 153, 166, 199, 203, 218, 248, 287,
        290),
    "written": (0, 1, 2, 3, 4, 8, 9, 10),
    "names": (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 24, 39, 54, 72, 92, 107, 112, 123, 146, 165, 198, 223, 233, 252, 264, 273, 309,
        328, 367, 382, 390, 403, 425, 439, 440),
    "random": (0, 1, 2, 3, 4, 5, 6, 7, 9, 24, 39, 54, 72, 92, 107, 112, 123, 146, 165, 198, 223, 233, 252, 264, 273, 309, 328, 367,
        382, 390, 403, 425, 439, 440),
    "digits": tuple(range(10))}  # all ten strings
MESSAGE_LIKE = re.compile(r"\b(I|IM|ILL|IVE|ID|YOU|YOUR|MY|WE|ME|PLEASE|US|OUR)\b")
_LETTERS = np.array(list(SYMBOLS), dtype=object)


@dataclass
class Setting:
    """Texts, the EEG's probabilities for every letter (before the floor), and how the model writes them."""

    cells: Cells
    neural: np.ndarray
    wanted: bool = True  # False: nobody attended, so no text is the right one
    weight: float = 1.0
    examples: bool = True
    keys: Optional[Sequence[int]] = None  # the keys of a display with fewer than 36


def pick_new_sentences(export, target=SENTENCES) -> None:
    """English sentences of 12 to 50 letters that somebody says to somebody, added to Tatoeba since FIRST_DAY and not there before;
    at most PER_WRITER of one contributor, drawn at random."""
    old, new = set(), []
    with bz2.open(export, "rt", encoding="utf-8") as lines:
        for line in lines:
            number, _, text, writer, added, *_ = line.rstrip("\n").split("\t")
            typed = fold_to_grid(text)
            if added[:4].isdigit() and added[:10] >= FIRST_DAY:
                new.append((int(number), writer, added[:10], text, typed))
            else:
                old.add(typed)
    good = [n for n in new if re.fullmatch(r"[A-Za-z',.?! ]+", n[3]) and 12 <= len(n[4]) <= 50 and len(n[4].split()) >= 3
            and n[4] not in old and MESSAGE_LIKE.search(n[4])]
    table = pd.DataFrame(good, columns=["id", "contributor", "added", "text", "typed"]).sort_values("id").drop_duplicates("typed")
    rng = np.random.default_rng(SEED)
    some = [g.iloc[np.sort(rng.permutation(len(g))[:PER_WRITER])] for _, g in table.groupby("contributor", sort=True)]
    with open(target, "w", encoding="utf-8") as out:
        out.write(f"# English sentences added to Tatoeba (https://tatoeba.org) from {FIRST_DAY} on, by their contributors; licence CC BY 2.0 FR. "
                  "typed: capital letters without punctuation. Written by scripts/sentence_repair.py.\n")
        pd.concat(some).sort_values("id").to_csv(out, index=False)


def new_sentences(path=SENTENCES) -> pd.DataFrame:
    return pd.read_csv(path, comment="#", keep_default_na=False)


def accuracy_elsewhere(right, message, people) -> np.ndarray:
    """For every letter, how often the person's typed letters are right in the person's other messages: (right + 1) / (letters + 2)."""
    right = np.asarray(right, float)
    _, person = np.unique(people, return_inverse=True)
    of_person = lambda x: np.bincount(person, x)[person]  # noqa: E731
    of_message = lambda x: np.bincount(message, x)[message]  # noqa: E731
    ones = np.ones(len(right))
    return (of_person(right) - of_message(right) + 1.0) / (of_person(ones) - of_message(ones) + 2.0)


def some_messages(cells: Cells, count: int) -> np.ndarray:
    """Numbers of the first ``count`` messages of every participant."""
    owner = pd.Series([cells.people[m[0]] for m in cells.messages])
    return np.flatnonzero((owner.groupby(owner).cumcount() < count).to_numpy())


def only(setting: Setting, numbers, **changed) -> Setting:
    """Some messages of a setting, perhaps written in another way."""
    cells = setting.cells
    letters = np.concatenate([cells.messages[i] for i in numbers])
    ends = np.cumsum([0] + [len(cells.messages[i]) for i in numbers])
    part = Cells(cells.people[letters], cells.targets[letters], [np.arange(a, b) for a, b in zip(ends[:-1], ends[1:])],
                 cells.rows[letters], cells.row_targets[letters])
    return Setting(**{**setting.__dict__, "cells": part, "neural": setting.neural[letters], **changed})


@lru_cache(maxsize=1)
def settings() -> Dict[str, Setting]:
    """Everything that is written, in the order of SETTINGS."""
    table, q = recorded("swlda8")
    owner, targets = table[CLUSTER].to_numpy(), target_indices(table)
    people, pool = sorted(set(owner)), np.flatnonzero((table["condition"] != "RC").to_numpy())
    draw = lambda k: np.random.default_rng([SEED, k])  # noqa: E731

    def of(cells, posteriors=q, **more):
        return Setting(cells, exchange(posteriors[cells.rows], cells.row_targets, cells.targets), **more)

    def drawn(texts, count, k):
        cells = new_cells(people, texts, count, owner[pool], targets[pool], draw(k))
        return Setting(cells, exchange(q[pool][cells.rows], cells.row_targets, cells.targets))

    cells = stored_cells("everyday", (0,), table)
    out = {"everyday": of(cells)}
    everyday = out["everyday"]
    right = everyday.neural.argmax(1) == cells.targets
    out["typed_letters"] = Setting(cells, typed_letters_only(everyday.neural, accuracy_elsewhere(right, cells.message_code, cells.people)))
    out["asked_to_repair"] = everyday

    streams = Streams(table, "swlda8", 2)
    idle = streams.idle["nontarget"][-1][:, :150].reshape(-1, 36).astype(float)
    who = np.repeat(np.array(streams.people, dtype=object)[streams.person], 150)
    nobody = Cells(who, streams.wanted[:, :150].reshape(-1), [np.arange(i, i + 30) for i in range(0, len(who), 30)],
                   np.full(len(who), -1), np.full(len(who), -1))
    out["no_attention"] = Setting(nobody, idle, wanted=False)
    three = only(out["no_attention"], some_messages(nobody, 3))
    accuracy = pd.Series(right).groupby(cells.people).agg(lambda x: (x.sum() + 1) / (len(x) + 2))
    three.neural = typed_letters_only(three.neural, accuracy.reindex(three.cells.people).to_numpy())
    out["typed_no_attention"] = three

    out["new_sentences"] = out["asked_to_repair_new"] = drawn(new_sentences()["typed"].tolist(), 7, 1)
    out["written"] = drawn(typed_answers(), 7, 2)
    for kind in ("names", "random", "digits"):
        whole = of(stored_cells(kind, (0,), table))
        out[kind] = only(whole, some_messages(whole.cells, 10))
    other, z = recorded("logistic")
    out["logistic"] = of(stored_cells("everyday", (0,), other), z)

    texts = texts_of(stored_cells("everyday", (0, 1), table))
    second, third = SecondCohort(), ThirdCohort()
    cells = new_cells(second.people, texts, 20, second.person, second.targets, draw(3), same_symbol=False)
    for k in SECOND_DOSES:
        out[f"second_{k}"] = Setting(cells, second.posteriors(cells, k))
    cells = new_cells(third.people, [t for t in texts if not any(c.isdigit() for c in t)], 40, third.person, third.targets, draw(4), least=3)
    out["third"] = Setting(cells, third.posteriors(cells), keys=THIRD_KEYS)

    first = only(everyday, some_messages(everyday.cells, 3))
    out["no_examples"] = Setting(first.cells, first.neural, examples=False)
    for w in (0.5, 0.75):
        out[f"weight_{w}"] = Setting(first.cells, first.neural, weight=w)
    out["other_model"] = first
    out["timed"] = only(everyday, some_messages(everyday.cells, 1))
    return {name: out[name] for name in SETTINGS}


def text_of(symbols) -> str:
    return "".join(_LETTERS[symbols])


def written(name: str, setting: Setting, number: int, pieces) -> list:
    """The rows of one text: the wanted text as both sources see it, then the sentences found with their ledger."""
    m, started = setting.cells.messages[number], time.time()
    key = {"setting": name, "person": str(setting.cells.people[m[0]]), "message": int(number)}
    if name.startswith("asked"):
        text = fold_to_grid(pieces.repaired(text_of(setting.neural[m].argmax(1))))
        return [{**key, "rank": 1, "text": text, "seconds": round(time.time() - started, 2), "file": pieces.file[:12]}]
    rows = floored(setting.neural[m], keys=setting.keys)
    found = respelled(with_typed(write_sentences(rows, pieces, weight=setting.weight), rows), pieces.bits, setting.weight)
    seconds, texts, out = time.time() - started, [text_of(t) for t in found.texts], []
    if setting.wanted:
        wanted = text_of(setting.cells.targets[m])
        model = min([pieces.bits(wanted), *(b for t, b in zip(texts, found.model_bits) if t == wanted)])
        out.append({**key, "rank": 0, "text": wanted, "model_bits": model, "eeg_bits": float(-np.log2(rows[np.arange(len(m)), setting.cells.targets[m]]).sum())})
    for rank, (text, model, eeg) in enumerate(zip(texts[:RANKS], found.model_bits, found.eeg_bits), 1):
        out.append({**key, "rank": rank, "text": text, "model_bits": float(model), "eeg_bits": float(eeg)})
        if rank == 1:
            read = ledger(found, len(m)) if setting.weight == 1 else {}  # at other weights the sentences' probabilities do not add up to 1
            out[-1].update({k: v for k, v in read.items() if k in COLUMNS}, seconds=round(seconds, 2), file=pieces.file[:12])
    return [{k: round(v, 6) if isinstance(v, float) else v for k, v in row.items()} for row in out]


def stored_texts(path=INPUT) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"person": str, "text": str, "file": str}, keep_default_na=False, na_values={c: [""] for c in COLUMNS[5:]})


def _finished(target: Path, working: Path) -> pd.DataFrame:
    """Rows of all texts written so far; a line that was cut off when a run stopped is left out."""
    parts = [stored_texts(target)] if target.exists() else []
    lines = working.read_text().splitlines() if working.exists() else []
    rows = []
    for line in lines:
        try:
            rows += json.loads(line)
        except json.JSONDecodeError:
            continue
    if rows:
        parts.append(pd.DataFrame(rows).reindex(columns=COLUMNS))
    if not parts:
        return pd.DataFrame(columns=COLUMNS)
    return pd.concat(parts, ignore_index=True).drop_duplicates(["setting", "person", "message", "rank"], keep="last")


def write(url: str, names: Sequence[str] = SETTINGS[:-1], first: Optional[int] = None, workers: int = 2, target: Path = INPUT, working: Path = WORKING) -> None:
    """Write the texts of some settings that are not written yet. ``working`` grows by one line per text; ``target`` is written when
    every text of these settings is there."""
    everything, done = settings(), _finished(target, working)
    pieces = {True: ServedPieces(url, EXAMPLES), False: ServedPieces(url, ())}
    alone = ServedPieces(url, EXAMPLES)
    for other in (True, False):  # one model file for all settings, another one for the setting ``other_model``
        files = done.loc[(done["setting"] == "other_model") == other, "file"].dropna().unique()
        asked = [n for n in names if (n == "other_model") == other]
        if asked and len(files):
            pieces[True].must_be(files[0])
        if asked and pieces[True].file[:12] in set(done.loc[(done["setting"] == "other_model") != other, "file"].dropna()):
            raise ValueError("the setting other_model needs another model than the one that writes the other texts")
    pieces[True].must_be_exact()
    have = set(zip(done["setting"], done["message"].astype(int))) if len(done) else set()
    jobs = [(n, i) for n in names for i in range(len(everything[n].cells.messages)) if (n, i) not in have and (first is None or i < first)]
    letters = lambda job: len(everything[job[0]].cells.messages[job[1]])  # noqa: E731
    wanted = lambda job: text_of(everything[job[0]].cells.targets[everything[job[0]].cells.messages[job[1]]])  # noqa: E731
    jobs.sort(key=lambda job: (job[0] == "timed", wanted(job), SETTINGS.index(job[0]), job[1]))  # equal texts one after the other: more is remembered
    working.parent.mkdir(parents=True, exist_ok=True)
    if working.exists() and not working.read_text().endswith("\n"):
        whole = [line for line in working.read_text().splitlines() if line.endswith("]")]
        working.write_text("".join(line + "\n" for line in whole))
    total, ready, started = sum(map(letters, jobs)), 0, time.time()

    def do(job):
        name, number = job
        setting = everything[name]
        if name == "timed":
            alone.forget()
        return written(name, setting, number, alone if name == "timed" else pieces[setting.examples])

    with working.open("a") as out:
        for part, count in (([j for j in jobs if j[0] != "timed"], workers), ([j for j in jobs if j[0] == "timed"], 1)):
            with ThreadPoolExecutor(count) as pool:
                try:
                    for k, (job, rows) in enumerate(zip(part, pool.map(do, part)), 1):
                        out.write(json.dumps(rows) + "\n")
                        out.flush()
                        ready += letters(job)
                        if k % 100 == 0:
                            left = (time.time() - started) * (total - ready) / ready / 3600
                            print(f"  {k} of {len(part)} texts, {100 * ready / total:.0f}% of the letters, about {left:.1f} h left", flush=True)
                except BaseException:
                    pool.shutdown(wait=False, cancel_futures=True)
                    raise
    if first is None:
        table = _finished(target, working)
        table["order"] = table["setting"].map(SETTINGS.index)
        table = table.sort_values(["order", "message", "rank"], kind="stable").drop(columns="order")
        table["message"], table["rank"] = table["message"].astype(int), table["rank"].astype(int)
        table.to_csv(target, index=False)
        print(f"{target.name}: {table.drop_duplicates(['setting', 'message']).shape[0]} texts; the server was asked {sum(p.questions for p in (*pieces.values(), alone))} questions")


# Reading the stored texts ------------------------------------------------------------------------------------------------

def texts_by(cells: Cells, symbols) -> list:
    return [text_of(symbols[m]) for m in cells.messages]


@lru_cache(maxsize=2)
def words_of(name: str) -> frozenset:
    """The real words of the message study; for the new sentences also their own words."""
    more = new_sentences()["typed"].tolist() if name == "new_sentences" else []
    return frozenset(real_words([*typed_answers(), *more]))


def typed_rows(cells: Cells, typed, texts, words, wanted: bool = True) -> pd.DataFrame:
    """One row per message with its text and the counts behind the outcomes of ``hidden_message``. Letters are compared place by place."""
    target = texts_by(cells, cells.targets)
    count = lambda test: [sum(map(test, *letters)) for letters in zip(texts, target, typed)]  # noqa: E731
    exact = [int(wanted and a == b) for a, b in zip(texts, target)]
    out = pd.DataFrame({
        "weight": 0.0, "person": [str(cells.people[m[0]]) for m in cells.messages], "message": range(len(target)), "text": list(texts), "messages": 1,
        "letters": [len(t) for t in target], "words": [len(t.split(" ")) for t in target], "exact": exact,
        "right": count(lambda a, b, c: a == b), "harm": count(lambda a, b, c: c == b != a), "changed": count(lambda a, b, c: a != c),
        "words_right": [words_right(b, a) if len(a) == len(b) else 0 for a, b in zip(texts, target)],
        "word_errors": [word_errors(b, a) for a, b in zip(texts, target)],
        "wrong_real_words": [int(not e and only_real_words(a, words)) for e, a in zip(exact, texts)],
        "other_length": [int(len(a) != len(b)) for a, b in zip(texts, target)]})
    return out.reindex(columns=[*out.columns, *(k for k in SUMS if k not in out)], fill_value=0)


def compared(ways: Dict[str, pd.DataFrame], replicates: int) -> dict:
    """Every outcome (%) of every way of typing, with the differences between ways on the same messages."""
    p, out = People(pd.concat([rows.assign(way=way) for way, rows in ways.items()]), replicates, np.random.default_rng(SEED)), {}
    measured = {way: ASKED if way == "asked_to_repair" else tuple(OUTCOMES) for way in ways}
    for way in ways:
        out[way] = {}
        for k in measured[way]:
            v = p.rates(way, 0.0, k)
            out[way][k] = p.summary(v)
            for other in AGAINST:
                if other in ways and other != way and k in measured[other]:
                    d = v - p.rates(other, 0.0, k)
                    out[way][k][f"minus_{other}"] = {**p.summary(d), **({"people_better": int((d > 0).sum()), "people_worse": int((d < 0).sum())} if k == "messages" else {})}
    return out


def tried(name: str, target: Sequence[str]) -> np.ndarray:
    """For every message of a setting, whether a trial had touched its text, typed by anybody."""
    touched = {target[i] for i in TRIED[name]}
    return np.array([text in touched for text in target])


def fully_correct(ways: Dict[str, pd.DataFrame], among: Callable, replicates: int) -> dict:
    """Fully correct messages, and wrong ones made only of real words, by every way, counted only in the rows that ``among`` picks."""
    part = {way: rows[among(rows)] for way, rows in ways.items()}
    first = next(iter(part.values()))
    if first.empty:
        return {"messages": 0, "people": 0}
    found = compared(part, replicates)
    return {"messages": len(first), "people": first["person"].nunique(), "ways": {way: of["messages"] for way, of in found.items()},
            "wrong_but_real_words": {way: of["wrong_but_real_words"] for way, of in found.items()}}


@lru_cache(maxsize=1)
def usual_words() -> frozenset:
    """Words that the Brown corpus, from which the 5-gram learned, has at least three times."""
    from nltk.corpus import brown

    count = Counter(w for token in brown.words() for w in fold_to_grid(token).split())
    return frozenset(w for w, n in count.items() if n >= 3)


def each_word(target: str, output: str) -> list:
    """For every word of the target, whether it came out right with the spaces on both sides, as ``words_right`` counts them."""
    out, start = [], 0
    for word in target.split(" "):
        end = start + len(word)
        out.append(output[start:end] == word and (start == 0 or output[start - 1] == " ") and (end >= len(output) or output[end] == " "))
        start = end + 1
    return out


def unusual_words(cells: Cells, texts: Dict[str, Sequence[str]], replicates: int) -> dict:
    """Words inside the messages that are not among the usual ones: how often every way has them right, and how often it loses one that
    the EEG alone had right; beside them all other words. Percentages of words; intervals resample participants."""
    target = texts_by(cells, cells.targets)
    person = np.concatenate([[str(cells.people[m[0]])] * len(t.split(" ")) for m, t in zip(cells.messages, target)])
    word = np.array([w for t in target for w in t.split(" ")])
    unusual = np.array([w not in usual_words() for w in word])
    right = {way: np.concatenate([each_word(*pair) for pair in zip(target, found)]).astype(float) for way, found in texts.items()}

    def of(flag, among):
        found = share(flag, person, replicates, among=among)
        return {**{k: v for k, v in found.items() if k != "messages"}, "words": found["messages"]}
    ways = {}
    for way, r in right.items():
        ways[way] = {"right": of(r, unusual), "other_words_right": of(r, ~unusual)}
        ways[way]["right"].update({f"minus_{other}": of(r - right[other], unusual) for other in ("eeg_alone", "ngram_low") if other in right and other != way})
        if way != "eeg_alone":
            at_risk = unusual & (right["eeg_alone"] == 1.0)
            gone = word[at_risk & (r == 0.0)]
            ways[way]["lost"] = {**of(1.0 - r, at_risk), "times": len(gone), "different_words": len(set(gone))}
    inside = [t for t in target if any(w not in usual_words() for w in t.split(" "))]
    return {"words": int(unusual.sum()), "different_words": len(set(word[unusual])), "messages": len(inside), "different_messages": len(set(inside)),
            "people": len(set(person[unusual])), "ways": ways}


@lru_cache(maxsize=2)
def _five_gram(all_keys: bool):
    return (NgramLanguage() if all_keys else NgramLanguage(restrict=ThirdCohort.restricted)).contexts(ORDER)


def by_5_gram(setting: Setting, neural, weight: float):
    """Whole messages decoded with the 5-gram as in ``hidden_message``: texts and shared bits."""
    found = decode_messages(neural, setting.cells.targets, setting.cells.messages, _five_gram(setting.keys is None), weight / study_temperatures()[1],
                            cover=NEURAL["cover"])
    return texts_by(setting.cells, found["text"]), found["shared_bits"]


def known_ways(name: str, setting: Setting, words) -> Dict[str, pd.DataFrame]:
    """What the paper has without the small model: the EEG alone and the 5-gram."""
    typed = texts_by(setting.cells, setting.neural.argmax(1))
    texts = {"eeg_alone": typed, "ngram_low": by_5_gram(setting, setting.neural, LOW)[0], "ngram_full": by_5_gram(setting, setting.neural, FULL)[0]}
    return {way: typed_rows(setting.cells, typed, t, words, setting.wanted) for way, t in texts.items()}


def checked(typed, ngram_bits, ngram_texts, small_bits, small_texts, none=None):
    """The check: which text is shown for every message (0 the plain letters, 1 the 5-gram's, 2 the small model's), and the texts shown.
    Without ``ngram_bits`` the choice is between the plain letters and the small model's sentence."""
    none = np.zeros(len(typed)) if none is None else none
    if ngram_bits is None:
        ngram_bits, ngram_texts = np.full(len(typed), -np.inf), typed
    pick = np.array([most_supported(bits) for bits in zip(none, ngram_bits, small_bits)])
    return pick, [texts[k] for k, texts in zip(pick, zip(typed, ngram_texts, small_texts))]


def sentence_bits(stored: pd.DataFrame) -> pd.DataFrame:
    """The ledger of every first sentence of a setting; with a wanted text also what each source supplied for that text."""
    first, wanted = (stored[stored["rank"] == k].set_index("message") for k in (1, 0))
    first = first.assign(letters=first["text"].str.len())
    if len(wanted):
        z = first["shared_bits"] - first["letters"] * np.log2(len(SYMBOLS))
        first = first.assign(neural_true_bits=-wanted["eeg_bits"] - z, prior_true_bits=-wanted["model_bits"] - z)
    return first


def lost_by_the_search(stored: pd.DataFrame, weight: float) -> np.ndarray:
    """For every message, whether the wanted text scores better than the first sentence found."""
    score = lambda rows: weight * rows["model_bits"] + rows["eeg_bits"]  # noqa: E731
    first, wanted = (score(stored[stored["rank"] == k].set_index("message")).sort_index() for k in (1, 0))
    return (wanted < first - 1e-3).to_numpy()


def small_ways(setting: Setting, stored: pd.DataFrame, words, weights=(("checked", LOW), ("checked_full_weight", FULL))):
    """The small model's sentences, alone and behind the check with the 5-gram at these weights and without it; and which text the check
    shows. The 5-gram of the check reads the EEG with the even part, as the small model does (``ngram_in_check``)."""
    cells, first = setting.cells, sentence_bits(stored).loc[range(len(setting.cells.messages))]
    typed, texts, picks = texts_by(cells, setting.neural.argmax(1)), {"small_model": first["text"].tolist()}, {}
    if setting.weight == 1:
        none = [no_language_model_bits(len(m), len(SYMBOLS if setting.keys is None else setting.keys)) for m in cells.messages]
        for way, weight in weights:
            ngram, bits = by_5_gram(setting, floored(setting.neural, keys=setting.keys), weight)
            picks[way], texts[way] = checked(typed, bits, ngram, first["shared_bits"], first["text"], none)
            if way == "checked":
                texts["ngram_in_check"] = ngram
        picks["checked_without_ngram"], texts["checked_without_ngram"] = checked(typed, None, None, first["shared_bits"], first["text"], none)
    return {way: typed_rows(cells, typed, t, words, setting.wanted) for way, t in texts.items()}, picks


def share(flag, person, replicates: int, among=None) -> dict:
    """How often something holds (%): averaged over participants, or, for some messages only, over those messages."""
    rows = pd.DataFrame({"flag": np.asarray(flag, float), "person": np.asarray(person), "n": 1.0 if among is None else np.asarray(among, float)})
    rows["flag"] *= rows["n"]
    sums = rows.groupby("person")[["flag", "n"]].sum().to_numpy()
    draws = np.random.default_rng(SEED).integers(0, len(sums), (replicates, len(sums)))
    if among is None:
        each = 100.0 * sums[:, 0] / sums[:, 1]
        return interval(each.mean(), each[draws].mean(1))
    if not sums[:, 1].sum():
        return {"messages": 0}
    top, bottom = sums[draws].sum(1).T
    return {**interval(100.0 * sums[:, 0].sum() / sums[:, 1].sum(), 100.0 * top / np.where(bottom, bottom, np.nan)), "messages": int(sums[:, 1].sum())}


def shown(pick, small: pd.DataFrame, wanted: bool, replicates: int) -> dict:
    """How often the check shows each text, and how often it shows the small model's sentence when that is right and when it is wrong."""
    out = {name: share(pick == k, small["person"], replicates) for k, name in enumerate(("none", "ngram", "small_model"))}
    if wanted:
        right = small["exact"].to_numpy(bool)
        out["small_model_if_right"], out["small_model_if_wrong"] = (share(pick == 2, small["person"], replicates, among=a) for a in (right, ~right))
    return out


def ncf_of(rows: pd.DataFrame, replicates: int) -> dict:
    """NCF (%): the EEG's share of the bits that the two sources did not share, read from the ledger and by ablation with the wanted text."""
    kinds = {"read": "", "by_ablation": "_true"}
    sums = rows.groupby("person")[["letters", *(f"{source}{k}_bits" for source in ("neural", "prior") for k in kinds.values())]].sum()
    per_letter = {k: (sums[k] / sums["letters"]).to_numpy() for k in sums}
    draws = np.random.default_rng(SEED).integers(0, len(sums), (replicates, len(sums)))
    values = {name: [100.0 * summed_share(per_letter[f"neural{k}_bits"][pick].mean(-1), per_letter[f"prior{k}_bits"][pick].mean(-1))
                     for pick in (np.arange(len(sums)), draws)] for name, k in kinds.items()}
    return {**{name: interval(*v) for name, v in values.items()}, "difference": interval(*(a - b for a, b in zip(values["read"], values["by_ablation"])))}


def reading(value, good, person, half: Dict[str, str], replicates: int) -> dict:
    """How well one reading tells good sentences from others: the chance that a good one has the higher value, and how many of each
    pass a cut that keeps 90% of the good ones in the other half of the participants."""
    value, good, side = np.asarray(value, float), np.asarray(good, bool), np.array([half[p] for p in person])
    cut = {h: np.quantile(value[good & (side != h)], round(1.0 - KEPT, 9), method="lower") for h in "AB"}
    passed = value >= np.array([cut[h] for h in side])
    people, code = np.unique(person, return_inverse=True)
    n = len(people)
    draws = np.random.default_rng(SEED).integers(0, n, (replicates, n))
    times = np.stack([np.ones(n, int), *(np.bincount(d, minlength=n) for d in draws)])  # how often each participant counts, first line: once
    count = lambda rows: (times * np.bincount(code[rows], minlength=n)).sum(1)  # noqa: E731
    higher = (value[good][:, None] > value[~good]) + 0.5 * (value[good][:, None] == value[~good])
    wins = np.bincount((code[good][:, None] * n + code[~good]).ravel(), higher.ravel(), n * n).reshape(n, n)  # good ones of one participant against others of another
    found = np.stack([np.einsum("dp,pq,dq->d", times, wins, times, optimize=True) / (count(good) * count(~good)), 100.0 * count(passed & ~good) / count(~good),
                      100.0 * count(passed & good) / count(good)], 1)
    return {name: interval(column[0], column[1:]) for name, column in zip(("auroc", "let_through", "kept"), found.T)}


def readings(bits: Dict[str, pd.DataFrame], rows: Dict[str, pd.DataFrame], everything: Dict[str, Setting], half: Dict[str, str], replicates: int) -> dict:
    """Readings of the small model's sentences that need no wanted text; every one is turned so that a high value speaks for the sentence."""
    parts = []
    for name in ("everyday", "new_sentences", "no_attention"):
        b, r, setting = bits[name], rows[name], everything[name]
        parts.append(pd.DataFrame({
            "person": r["person"].to_numpy(), "right": r["exact"].to_numpy(bool), "attended": setting.wanted, "shared_bits": (b["shared_bits"] / b["letters"]).to_numpy(),
            "certainty": b["probability"].to_numpy(), "ncf": summed_share(b["neural_bits"], b["prior_bits"]), "letters_changed": -r["changed"].to_numpy(float),
            "share_of_letters_changed": -(r["changed"] / r["letters"]).to_numpy(), "neural_confidence": [setting.neural[m].max(1).mean() for m in setting.cells.messages],
            "model_probability": -(b["model_bits"] / b["letters"]).to_numpy()}))
    table = pd.concat(parts, ignore_index=True)
    names = [k for k in table if k not in ("person", "right", "attended")]
    attended = table[table["attended"]]
    return {"right_or_wrong": {k: reading(attended[k], attended["right"], attended["person"], half, replicates) for k in names},
            "attended_or_not": {k: reading(table[k], table["attended"], table["person"], half, replicates) for k in names},
            "sentences": {"right": int(attended["right"].sum()), "wrong": int((~attended["right"]).sum()), "without_attention": int((~table["attended"]).sum())},
            "median": {k: {group: float(rows_[k].median()) for group, rows_ in (("right", attended[attended["right"]]), ("wrong", attended[~attended["right"]]),
                                                                              ("without_attention", table[~table["attended"]]))} for k in ("shared_bits", "certainty", "ncf")}}


def read_setting(name: str, replicates: int, path: Path = INPUT):
    """One setting of the digest, its first sentences with their bits, and the counts of the small model's way."""
    everything, stored, words = settings(), stored_texts(path), words_of(name)
    setting, of = everything[name], {n: rows for n, rows in stored.groupby("setting")}
    cells, typed = setting.cells, texts_by(setting.cells, setting.neural.argmax(1))
    ways = known_ways(name, setting, words)
    small, picks = small_ways(setting, of[name], words)
    ways.update(small)
    if name == "everyday":
        other, other_picks = small_ways(everything["typed_letters"], of["typed_letters"], words, (("checked", LOW),))
        ways["typed_letters"], ways["typed_letters_checked"] = other["small_model"], other["checked"]
        picks["typed_letters_checked"] = other_picks["checked"]
    asked = {"everyday": "asked_to_repair", "new_sentences": "asked_to_repair_new"}.get(name)
    if asked:
        ways["asked_to_repair"] = typed_rows(cells, typed, of[asked].sort_values("message")["text"].tolist(), words)
    if name in ("no_examples", "weight_0.5", "weight_0.75", "other_model"):
        usual = of["everyday"][of["everyday"]["rank"] == 1].set_index("message").loc[some_messages(everything["everyday"].cells, 3), "text"]
        ways["standard"] = typed_rows(cells, typed, usual.tolist(), words)
    bits, first = sentence_bits(of[name]), small["small_model"]
    out = {"people": len(set(first["person"])), "messages": len(first), "letters": int(first["letters"].sum())}
    if setting.wanted:
        out["different_texts"] = len(set(texts_by(cells, cells.targets)))
        three = of[name][of[name]["rank"] > 0].groupby("message")["text"].agg(set)
        out["ways"] = compared(ways, replicates)
        out["first_three"] = share([t in found for t, found in zip(texts_by(cells, cells.targets), three.loc[range(len(first))])], first["person"], replicates)
        out["lost_by_the_search"] = share(lost_by_the_search(of[name], setting.weight), first["person"], replicates)
    else:
        kept = {"changed_letters": "changed_letters", "only_real_words": "wrong_but_real_words"}
        out["ways"] = {way: {k: {x: v for x, v in found[old].items()} for k, old in kept.items()} for way, found in compared(ways, replicates).items()}
    if name in TRIED:
        touched = tried(name, texts_by(cells, cells.targets))
        out["untried"] = fully_correct(ways, lambda rows: ~touched[rows["message"].to_numpy()], replicates)
    if name == "everyday":
        weak = weakest_third("swlda8")
        out["weakest_third"] = fully_correct(ways, lambda rows: rows["person"].isin(weak), replicates)
    if name in ("everyday", "new_sentences", "written"):
        out["unusual_words"] = unusual_words(cells, {way: ways[way]["text"] for way in ("eeg_alone", "ngram_low", "small_model", "checked")}, replicates)
    if asked:
        out["asked_to_repair_other_length"] = share(ways["asked_to_repair"]["other_length"], first["person"], replicates)
    out["accepted"] = {way: shown(pick, ways["typed_letters" if way == "typed_letters_checked" else "small_model"], setting.wanted, replicates) for way, pick in picks.items()}
    if setting.wanted and setting.weight == 1:
        out["ncf"] = ncf_of(bits, replicates)
        sure = bits["probability"].loc[range(len(first))].to_numpy(float)
        out["certainty"] = {**share(sure, first["person"], replicates), "minus_right": share(sure - first["exact"].to_numpy(float), first["person"], replicates)}
    return out, bits, first


def speed(stored: pd.DataFrame, replicates: int) -> dict:
    """Seconds for one message per participant, one at a time with nothing remembered from the others; and whether the same sentences came back."""
    first = stored[stored["rank"] == 1]
    timed, usual = (first[first["setting"] == n].set_index("message") for n in ("timed", "everyday"))
    wanted = stored[(stored["rank"] == 0) & (stored["setting"] == "timed")].set_index("message")["text"]
    letters, seconds = wanted.str.len().to_numpy(float), timed.loc[wanted.index, "seconds"].to_numpy(float)
    draws = np.random.default_rng(SEED).integers(0, len(letters), (replicates, len(letters)))
    before = usual.loc[some_messages(settings()["everyday"].cells, 1), "text"].tolist()
    return {"seconds_per_letter": interval(seconds.sum() / letters.sum(), seconds[draws].sum(1) / letters[draws].sum(1)), "messages": len(letters), "letters": int(letters.sum()),
            "slowest_seconds_per_letter": float((seconds / letters).max()), "written_again_alike": int(sum(a == b for a, b in zip(before, timed.loc[wanted.index, "text"])))}


def read(replicates: int = N_BOOTSTRAP, path: Path = INPUT) -> dict:
    """The digest: every setting, the readings of a sentence, the speed and the model."""
    stored = stored_texts(path)
    missing = [n for n in SETTINGS if n not in set(stored["setting"])]
    if missing:
        raise ValueError(f"{path.name} has no texts for {', '.join(missing)}")
    with ProcessPoolExecutor(max_workers=2) as pool:
        found = dict(zip(READ, pool.map(read_setting, READ, [replicates] * len(READ), [path] * len(READ))))
    table = selections("swlda8")
    half = dict(zip(table[CLUSTER].astype(str), halves(table)))
    files = {kind: stored.loc[(stored["setting"] == "other_model") == other, "file"].dropna().unique().tolist() for kind, other in (("model", False), ("other_model", True))}
    return {"description": __doc__, "settings": {name: out for name, (out, _, _) in found.items()},
            "readings": readings({n: f[1] for n, f in found.items()}, {n: f[2] for n, f in found.items()}, settings(), half, replicates), "speed": speed(stored, replicates),
            **{kind: {**MODELS.get(names[0], {}), "sha256_starts_with": names[0]} for kind, names in files.items()},
            "search": {"weight": 1.0, "even_part_of_the_eeg": 0.05, "open_texts": 8, "continuations_of_each_length": 200, "likeliest_pieces": 2500, "example_lines": len(EXAMPLES)}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--write", metavar="URL", help="write the texts with the language model that is served there")
    parser.add_argument("--settings", type=lambda s: s.split(","), default=SETTINGS[:-1], help="only these settings (default: all but other_model)")
    parser.add_argument("--first", type=int, help="only the first texts of every setting, for a trial; the rest can follow later")
    parser.add_argument("--sentences", type=Path, metavar="EXPORT", help="pick the new sentences from Tatoeba's export (eng_sentences_detailed.tsv.bz2)")
    parser.add_argument("--replicates", type=int, default=N_BOOTSTRAP)
    parser.add_argument("--output", type=Path, default=PROJECT / "output" / f"{NAME}.json")
    parser.add_argument("--allow-unpinned", action="store_true")
    args = parser.parse_args(argv)
    if args.sentences:
        pick_new_sentences(args.sentences)
    if args.write:
        write(args.write, args.settings, args.first)
    if args.sentences or args.write:
        return 0
    started, pinned = time.time(), require_pinned_environment(allow=args.allow_unpinned)
    digest = {**read(args.replicates), "replicates": args.replicates, "seed": SEED, "pinned_environment": pinned, **code_provenance(), "environment": environment()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(_json_safe(digest), indent=1, sort_keys=True) + "\n")
    if args.output == PROJECT / "output" / f"{NAME}.json":
        shutil.copyfile(args.output, PROJECT / "results" / "digests" / f"{NAME}.json")
    print(f"wrote {args.output} in {time.time() - started:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
