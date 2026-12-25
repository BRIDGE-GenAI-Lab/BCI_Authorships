"""Temperatures without a labelled letter beyond the routine setup.

The fraction and the forecast ask for calibrated probabilities, and the main analysis fits its temperatures on known test letters of other
participants. Here the EEG's temperatures come from the calibration phase that opens every session, whose words the user is told to
spell (``calibration_phase.py`` scores each of its letters with a decoder that never saw the word), and the language model's from text
whose letters are known anyway (``ordinary_text.py``).

EEG temperatures, one for every number of stimulation sequences behind a letter, from
  the calibration phases of all participants;
  the participant's own, together with the average letter of the other participants counted 20 times;
  the session's own, likewise;
  known test letters of the other participants, as in the main analysis (five folds).
Language-model temperatures from
  ordinary text, for the six models that could be asked for it;
  the letters of the participants themselves without their targets: the exponent that gives the two sources the most shared bits;
  nothing, the model as it is;
  known test letters of the other participants, as in the main analysis (five folds).

With every pair of the two are read again
1. the unique-model fraction without the targets against the fraction with them (Table 2a), beside curves from other measures that are
   fitted to known letters of the other half with the same temperatures;
2. the forecast of corrected and overturned choices in the archived contexts at full weight (``audit_archive.py``), beside the simplest
   rival: corrections and overturned choices counted on the calibration letters themselves, whose targets are known (EEG of the session's
   own calibration phase; language models calibrated on ordinary text or as they are).
3. One run in typed text needs no labelled letter beyond the setup at all: everyday messages, three n-gram orders, the EEG calibrated by
   each session's calibration phase, the language model by the other half of the messages, and the weight set by the forecast from the
   user's own unlabelled letters. The calibration letters are counted in two ways beside it: with the correct text before each letter, and
   made to type the other half of the messages with every error left in (``replayed_in_the_setup``), which has to know what kind of text
   the user will write.

Intervals are jackknives over the participants of both halves.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

PROJECT = Path(__file__).resolve().parents[1]
for entry in (PROJECT, PROJECT / "scripts"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from authorship.audit import counted  # noqa: E402
from authorship.calibration import fit_temperature  # noqa: E402
from authorship.eeg_confidence import confident, fit_confidence  # noqa: E402
from authorship.flashes import unpack_membership  # noqa: E402
from authorship.free_text import MEASURES as RATES  # noqa: E402
from authorship.grid import SYMBOLS  # noqa: E402
from authorship.information_share import FLOOR, bits_moved, bits_supplied, entropy_bits, fuse, summed_share  # noqa: E402
from authorship.message_cells import Cells, exchange, new_cells, stored_cells, texts_of  # noqa: E402
from authorship.ngram_language import ORDERS, NgramLanguage, brown_model  # noqa: E402
from authorship.provenance import code_provenance, environment, require_pinned_environment  # noqa: E402
from authorship.speller_systems import (AMOUNTS, DECODERS, INTERMEDIATE, halves, held_out_temperature, neural_posteriors,  # noqa: E402
                                        normalised, person_means, product, scaled, selections, target_indices)
from audit_archive import (FORECASTS, KINDS, Eeg, accuracy, averages, compared, jackknife, read_spellers, recorded_sequences, recordings,  # noqa: E402
                           truth, with_intervals)
from audit_typed import as_spellers, audited, crowds_of, one_weight  # noqa: E402
from audit_weight import AUDITS, MOST, chosen, of_each_person, read_rules, told  # noqa: E402
from information_account import MEASURES, NAMED, monotone_error, squares  # noqa: E402
from ordinary_text import TABLE as ORDINARY, kept, letters_of, path_of  # noqa: E402
from phantom_audit import _json_safe  # noqa: E402
from run_stats import CLUSTER, SEED  # noqa: E402
from share_level import AIMS, PASSES, WEIGHTS, letter_sets, typed as typed_rates  # noqa: E402

NAME = "calibration_sources_digest.json"
OTHERS = "test_letters_of_others"
SETUP = ("calibration_phase_all", "calibration_phase_participant", "calibration_phase_session")
EEG_FROM = (OTHERS, *SETUP)
MODEL_FROM = (OTHERS, "ordinary_text", "most_shared_bits", "as_given")
COUNTED_THERE = {(SETUP[2], "ordinary_text"), (SETUP[2], "as_given")}  # pairs for which the calibration letters are counted too
EVERYBODY, SEQUENCES, EXTRA = "everybody", 10, 20  # most sequences of a calibration letter; how often the others' average letter counts
HEAT = np.exp(np.linspace(np.log(0.05), np.log(20.0), 241))  # temperatures tried, the range of ``fit_temperature``
COARSE = HEAT[::4]
LEDGER = ("neural_bits", "prior_bits", "neural_true", "prior_true", "changed", "neural_top", "fused_entropy")
LIMIT, REPLAYED = 0.05, 40  # messages that every participant's calibration letters type


# ---- temperatures

def losses(rows, targets) -> np.ndarray:
    """-log p(target) of every letter at every temperature of ``HEAT``, [letters, temperatures]."""
    logs, i = np.log(np.maximum(rows, FLOOR)), np.arange(len(rows))
    out = np.empty((len(rows), len(HEAT)))
    for k, t in enumerate(HEAT):
        x = logs / t
        top = x.max(1)
        out[:, k] = top + np.log(np.exp(x - top[:, None]).sum(1)) - x[i, targets]
    return out


def lowest(total, heat=HEAT) -> np.ndarray:
    """The temperature where the values [..., temperatures] are lowest, between two of ``heat`` by a parabola through the lowest three."""
    k = np.clip(np.asarray(total).argmin(-1), 1, len(heat) - 2)[..., None]
    a, b, c = (np.take_along_axis(total, k + d, -1)[..., 0] for d in (-1, 0, 1))
    bend = a - 2 * b + c
    shift = np.clip(np.divide(0.5 * (a - c), bend, out=np.zeros_like(bend), where=bend > 0), -1, 1)
    return np.exp(np.log(heat)[k[..., 0]] + shift * np.log(heat[1] / heat[0]))


def warmest(total) -> float:
    """The temperature with the smallest total loss [temperatures]."""
    return float(lowest(np.asarray(total, float)))


def smoothed_temperature(own, others, extra: float = EXTRA) -> float:
    """Temperature from somebody's own letters and, counted ``extra`` times, the average letter of the others; both as ``losses``."""
    return warmest(own.sum(0) + extra * others.mean(0))


def evidence(flash, decoder: str) -> np.ndarray:
    """Summed evidence after every stimulation sequence, [letters, sequences, 36], as in ``speller_systems.neural_posteriors``; a letter with
    fewer sequences keeps its last sum."""
    found = []
    for row in flash.itertuples(index=False):
        member = unpack_membership(np.asarray(row.flash_masks, np.int64)).astype(float)
        scores = np.asarray(row.flash_scores, float)
        if not decoder.startswith("swlda"):
            scores = np.where(np.asarray(row.artifact_free, bool), scores, 0.0)
        _, sequence = np.unique(np.asarray(row.sequence_index), return_inverse=True)
        sums = np.zeros((sequence.max() + 1, member.shape[1]))
        np.add.at(sums, sequence, member * scores[:, None])
        found.append(sums.cumsum(0))
    most = max(map(len, found))
    return np.stack([x[np.minimum(np.arange(most), len(x) - 1)] for x in found])


def session_of(table) -> np.ndarray:
    return (table[CLUSTER].astype(str) + "|" + table["session_id"].astype(str)).to_numpy()


@lru_cache(maxsize=None)
def phase_letters(decoder: str) -> tuple:
    """The letters of all calibration phases: (table, posteriors after 1 to 10 sequences [sequences, letters, 36], targets)."""
    table = pd.read_parquet(INTERMEDIATE / f"calibration_{decoder}.parquet")
    summed = evidence(table, decoder)
    rows = normalised(summed[:, np.minimum(np.arange(SEQUENCES), summed.shape[1] - 1)]).swapaxes(0, 1)
    return table, rows, target_indices(table)


@lru_cache(maxsize=None)
def phase_temperatures(decoder: str) -> dict:
    """{source: {participant, session or "everybody": temperature after 1 to 10 sequences}} from the calibration letters, and under "finer"
    the calibration that the forecast uses (``eeg_confidence``), fitted to the letters after 1 to 10 sequences."""
    table, rows, targets = phase_letters(decoder)
    loss = np.stack([losses(r, targets) for r in rows])
    everybody, person = lowest(loss.sum(1)), table[CLUSTER].to_numpy()
    out = {SETUP[0]: {EVERYBODY: everybody}}
    for source, groups in ((SETUP[1], person), (SETUP[2], session_of(table))):
        out[source] = {EVERYBODY: everybody}
        for g in np.unique(groups):
            own = groups == g
            others = person != person[own][0]
            out[source][g] = np.array([smoothed_temperature(x[own], x[others]) for x in loss])
    out["finer"] = fit_confidence(rows.reshape(-1, rows.shape[-1]), np.repeat(np.arange(1, SEQUENCES + 1), len(targets)), np.tile(targets, SEQUENCES))
    return out


def per_letter(of: dict, groups, recorded, amount: int) -> np.ndarray:
    """Temperature of every letter: that of its group (or of everybody) for the number of sequences used, at most ten."""
    k = np.minimum(np.minimum(recorded, amount), len(of[EVERYBODY])) - 1
    return np.array([of.get(g, of[EVERYBODY])[i] for g, i in zip(groups, k)])


def from_setup(raw, table, phase: dict, source: str, rows) -> tuple:
    """(EEG posteriors for the speller, those of the forecast) [amounts, letters, 36] for the selections ``rows``, whose uncalibrated posteriors
    and table rows are given. No target of the test phase is used."""
    recorded, groups = recorded_sequences()[rows], session_of(table) if source == SETUP[2] else table[CLUSTER].to_numpy()
    q, finer = [], []
    for amount, r in zip(AMOUNTS, raw):
        t, everybody = (per_letter(phase[s], groups, recorded, amount) for s in (source, SETUP[0]))
        q.append(scaled(r, t))
        finer.append(confident(scaled(r, t / everybody), np.minimum(np.minimum(recorded, amount), SEQUENCES), phase["finer"]))
    return np.stack(q), np.stack(finer)


def from_others(raw, table, rows) -> tuple:
    """The same from known test letters of the other participants, in five folds as in Table 2(a)."""
    targets, groups, recorded = target_indices(table), table[CLUSTER].to_numpy(), recorded_sequences()[rows]
    q, finer = np.stack([scaled(r, held_out_temperature(r, targets, groups)) for r in raw]), np.empty(np.shape(raw))
    for i, (amount, r) in enumerate(zip(AMOUNTS, raw)):
        n = np.minimum(recorded, amount)
        for train, test in GroupKFold(5).split(r, groups=groups):
            finer[i, test] = confident(r[test], n[test], fit_confidence(r[train], n[train], targets[train]))
    return q, finer


def calibrated_eeg(source: str, half: str, decoders=DECODERS) -> Eeg:
    """The letters of one half of the participants with the EEG of every decoder and amount calibrated from ``source``."""
    table, raw, _, _ = recordings()
    rows = np.flatnonzero(halves(table) == half)
    part, groups = table.iloc[rows], table[CLUSTER].to_numpy()[rows]
    people, mean = person_means(groups)
    pairs = []
    for d in decoders:
        own = np.stack([raw[d, a][rows] for a in AMOUNTS])
        pairs.append(from_others(own, part, rows) if source == OTHERS else from_setup(own, part, phase_temperatures(d), source, rows))
    return Eeg([(d, a) for d in decoders for a in AMOUNTS], rows, people, np.searchsorted(people, groups), mean, target_indices(part),
               np.concatenate([q for q, _ in pairs]), np.concatenate([f for _, f in pairs]))


@lru_cache(maxsize=1)
def ordinary_temperatures() -> dict:
    table = pd.read_csv(ORDINARY)
    return dict(zip(table["model"], table["temperature"]))


def most_shared(q, p, mean) -> np.ndarray:
    """Temperature of the language model ``p`` [letters, 36] with the most mean shared bits, for every row of ``q`` [EEG settings, letters, 36].
    No target is used; an EEG that says nothing leaves the model as it is."""
    share, total = mean.mean(0), np.empty((len(q), len(COARSE)))
    for k, t in enumerate(COARSE):
        met = np.einsum("qlx,lx->ql", q, scaled(p, t))
        total[:, k] = np.log2(np.maximum(p.shape[1] * met, FLOOR)) @ share
    return np.where(np.ptp(total, axis=1) < 1e-9, 1.0, lowest(-total, COARSE))


def calibrated_prior(source: str, name: str, raw_rows, eeg: Eeg, people):
    """Prior of one language model for the letters of a half: [letters, 36], or [EEG settings, letters, 36] where each has its own temperature;
    None if the source does not cover the model."""
    if source == OTHERS:
        return scaled(raw_rows, held_out_temperature(raw_rows, eeg.targets, people))
    if source == "ordinary_text":
        return scaled(raw_rows, ordinary_temperatures()[name]) if name in ordinary_temperatures() else None
    if source == "most_shared_bits":
        return np.stack([scaled(raw_rows, t) for t in most_shared(eeg.q, raw_rows, eeg.mean)])
    return scaled(raw_rows, 1.0)


# ---- the fraction, read without and with the targets

def ledger_values(q, p, targets) -> np.ndarray:
    """The columns ``LEDGER`` of every letter, [columns, EEG settings, letters]."""
    f = fuse(q, p)
    return np.stack([*bits_moved(f, q, p), *bits_supplied(f, q, p, targets), f.argmax(-1) != q.argmax(-1), q.max(-1), entropy_bits(f)]).astype(float)


def read_ledgers(half: str, eeg_from=EEG_FROM, model_from=MODEL_FROM, decoders=DECODERS) -> dict:
    """{(EEG source, model source): {"values" [speller, participant, LEDGER], "names"}} for one half of the participants."""
    table, _, priors, index = recordings()
    out = {}
    for e in eeg_from:
        eeg = calibrated_eeg(e, half, decoders)
        context, people = table["context_prefix"].map(index).to_numpy(int)[eeg.rows], eeg.people[eeg.person]
        for m in model_from:
            found = {n: calibrated_prior(m, n, rows[context], eeg, people) for n, rows in priors.items()}
            found = {n: ledger_values(eeg.q, p, eeg.targets) for n, p in found.items() if p is not None}
            means = np.stack([product(v.reshape(-1, len(context)), eeg.mean.T).reshape(len(LEDGER), len(eeg.q), -1) for v in found.values()], 2)
            out[e, m] = {"values": np.moveaxis(means, 0, -1).reshape(-1, means.shape[-1], len(LEDGER)), "names": [(*s, n) for s in eeg.spellers for n in found]}
    return out


def fractions(ledger, people=None, keep=slice(None)) -> dict:
    """Averages over the participants, {column: [spellers]}."""
    w = np.ones(ledger["values"].shape[1]) if people is None else people
    return dict(zip(LEDGER, (np.einsum("spc,p->sc", ledger["values"][keep], w) / w.sum()).T))


def fraction_errors(a, b) -> dict:
    """|reading - fraction with the targets| of every speller of ``b``; curves and regression are fitted to ``a``."""
    ya, yb = (summed_share(m["prior_true"], m["neural_true"]) for m in (a, b))
    named = lambda m: np.column_stack([MEASURES[k](m) for k in NAMED])  # noqa: E731
    return {"ncf": np.abs(MEASURES["ncf_share"](b) - yb), **{k: monotone_error(MEASURES[k](a), ya, MEASURES[k](b), yb) for k in NAMED},
            "three_measures": np.abs(squares(named(a), ya, named(b)) - yb), "same_speller_elsewhere": np.abs(ya - yb)}


def share_errors(ledgers: dict, keep=slice(None)) -> dict:
    """Table 2(a) for one pair of sources; ``ledgers`` {half: one entry of ``read_ledgers``}."""
    size, out = {h: x["values"].shape[1] for h, x in ledgers.items()}, {}
    for fit, read in ("BA", "AB"):
        def errors(left=None, fit=fit, read=read):
            w = {h: np.ones(n) for h, n in size.items()}
            if left is not None:
                w[left[0]][left[1]] = 0
            return fraction_errors(*(fractions(ledgers[h], w[h], keep) for h in (fit, read)))
        found = errors()
        without = {h: [{k: v.mean() for k, v in errors((h, i)).items()} for i in range(size[h])] for h in "AB"}
        out[f"read_in_{read}"] = {k: {"mean_error": float(v.mean()), "largest_error": float(v.max()), "mean_error_interval": jackknife(v.mean(), {h: [d[k] for d in x] for h, x in without.items()}, least=0.0),
                                      **({} if k == "ncf" else {"error_minus_ncf": jackknife(v.mean() - found["ncf"].mean(), {h: [d[k] - d["ncf"] for d in x] for h, x in without.items()})})}
                                  for k, v in found.items()}
    return out


# ---- the forecast in the archived contexts

def counted_letters(q, p, targets) -> np.ndarray:
    """Whether the language model corrected or overturned the EEG's choice, [EEG settings, letters, 2]."""
    return counted(q, fuse(q, p).argmax(-1), targets).astype(float)


def setup_letters(decoder: str) -> tuple:
    """The calibration letters with the temperatures of their own session: (table, EEG posteriors [amounts, letters, 36], targets)."""
    table, rows, targets = phase_letters(decoder)
    recorded = table["sequence_index"].map(lambda s: len(np.unique(s))).to_numpy()
    warm = phase_temperatures(decoder)[SETUP[2]]
    return table, np.stack([scaled(rows[min(a, SEQUENCES) - 1], per_letter(warm, session_of(table), recorded, a)) for a in AMOUNTS]), targets


def counts_in_the_setup(priors: dict, temperatures: dict, decoders=DECODERS) -> dict:
    """Corrected and overturned choices among the calibration letters, had the language model been switched on there: "values" [speller,
    participant, 2], "names" and "people". ``priors`` {model: function from the correct letters so far to a row}."""
    values, names = [], []
    for d in decoders:
        table, q, targets = setup_letters(d)
        context = [w[:i] for w, i in zip(table["word"], table["position"])]
        people, mean = person_means(table[CLUSTER].to_numpy())
        for name, prior in priors.items():
            p = scaled(np.stack([prior(c) for c in context]).astype(float), temperatures[name])
            values.append(np.einsum("pl,qlc->qpc", mean, counted_letters(q, p, targets)))
            names += [(d, a, name) for a in AMOUNTS]
    return {"values": np.concatenate(values), "names": names, "people": list(people)}


def replayed(decoder: str, texts, temperatures: dict, people, messages: int, rng) -> np.ndarray:
    """Corrected and overturned letters when every participant's calibration letters type ``messages`` of the ``texts`` at full weight,
    every error left in, [speller, participant, 2]; the spellers go order by order, within it amount by amount."""
    table, q, targets = setup_letters(decoder)
    k = new_cells(people, texts, messages, table[CLUSTER].to_numpy(), targets, rng)
    found = typed_rates(exchange(q[:, k.rows], k.row_targets, k.targets), k, np.ones((1, len(k.targets)), bool), NgramLanguage(), temperatures, WEIGHTS[-1:])
    return found[:, 0, 0][..., [RATES.index("rescue"), RATES.index("harm")]]


def of_the_setup(rival: dict, names, people) -> np.ndarray:
    """The counts of the setup for these spellers and participants, [speller, participant, 2]."""
    at, who = {n: i for i, n in enumerate(rival["names"])}, {p: i for i, p in enumerate(rival["people"])}
    return rival["values"][[at[tuple(n)] for n in names]][:, [who[p] for p in people]]


def read_forecasts(job) -> dict:
    """The forecast's terms and the counts of one half with one pair of sources, at full weight."""
    e, m, half, decoders = job
    table, _, priors, index = recordings()
    eeg = calibrated_eeg(e, half, decoders)
    context, people = table["context_prefix"].map(index).to_numpy(int)[eeg.rows], eeg.people[eeg.person]
    if m == "most_shared_bits":  # a temperature for every decoder and amount of EEG
        warm = {n: most_shared(eeg.q, p[context], eeg.mean) for n, p in priors.items()}
        parts = [read_spellers(replace(eeg, spellers=[s], q=eeg.q[i:i + 1], finer=eeg.finer[i:i + 1]), context[:, None], priors, {"model": {n: t[i] for n, t in warm.items()}}, WEIGHTS[-1:])
                 for i, s in enumerate(eeg.spellers)]
        return {**parts[0], **{k: np.concatenate([x[k] for x in parts], 1) for k in ("measures", "terms", "finer")}, "names": [n for x in parts for n in x["names"]]}
    if m == "ordinary_text":
        warm = ordinary_temperatures()
    else:
        warm = {n: held_out_temperature(p[context], eeg.targets, people) if m == OTHERS else 1.0 for n, p in priors.items()}
    return read_spellers(eeg, context[:, None], {n: p for n, p in priors.items() if n in warm}, {"model": warm}, WEIGHTS[-1:])


def forecast_errors(data: dict, keep, rival=None) -> dict:
    """The comparison of ``audit_archive`` for one pair of sources; ``data`` {half: ``read_forecasts``}, ``rival`` the counts of the setup."""
    slim = {h: {k: d[k][:, keep] for k in ("measures", "terms", "finer")} for h, d in data.items()}
    people = {h: np.ones(len(d["people"])) for h, d in data.items()}

    def build(w):
        of = {h: averages(d, 0, w[h]) for h, d in slim.items()}
        return [((of[fit], None), of[read]) for fit, read in ("AB", "BA")]
    out = with_intervals(build, people)
    if rival is None:
        return out
    setup = {h: of_the_setup(rival, [n for n, k in zip(d["names"], keep) if k], d["people"]) for h, d in data.items()}

    def errors(w):
        found = {}
        for kind in KINDS:
            parts = []
            for h in "AB":
                x = np.einsum("spc,p->sc", setup[h], w[h]) / w[h].sum()
                parts.append((truth({"rescue": x[:, 0], "capture": x[:, 1]}, kind), truth(averages(slim[h], 0, w[h]), kind)))
            found[kind] = tuple(np.concatenate(x) for x in zip(*parts))
        return found
    mean = lambda w: {kind: float(np.abs(a - b).mean()) for kind, (a, b) in errors(w).items()}  # noqa: E731
    left = {h: [mean({**people, h: np.where(np.arange(len(people[h])) == i, 0.0, 1.0)}) for i in range(len(people[h]))] for h in "AB"}
    for kind, (a, b) in errors(people).items():
        out[kind]["readings"]["counted_in_the_setup"] = {**accuracy(a, b), "mean_error_interval": jackknife(np.abs(a - b).mean(), {h: [d[kind] for d in v] for h, v in left.items()}, least=0.0)}
    return out


# ---- typed text with nothing but the setup

def of_texts(cells: Cells, texts) -> Cells:
    """The letters of some messages, by their text."""
    letters = np.array(SYMBOLS, dtype=object)[cells.targets]
    chosen = [m for m in cells.messages if "".join(letters[m]) in texts]
    keep = np.zeros(len(cells.targets), bool)
    keep[np.concatenate(chosen)] = True
    place = np.cumsum(keep) - 1
    return Cells(cells.people[keep], cells.targets[keep], [place[m] for m in chosen], cells.rows[keep], cells.row_targets[keep])


def typed_part(job) -> dict:
    """One decoder and one half of the messages, typed by every participant; the language models are calibrated on the other messages."""
    decoder, part = job
    table, cells = selections("swlda8"), stored_cells("everyday", PASSES, selections("swlda8"))
    texts = texts_of(cells)
    here, elsewhere = set(texts[part::2]), texts[1 - part::2]
    contexts, targets = letters_of(elsewhere)
    temperatures = {n: fit_temperature(np.stack([brown_model(n).prior(c) for c in contexts]), targets) for n in ORDERS}
    q, finer = from_setup(neural_posteriors(decoder), table, phase_temperatures(decoder), SETUP[2], np.arange(len(table)))
    c = of_texts(cells, here)
    sets = np.vstack([np.ones(len(c.targets), bool), letter_sets(c, np.random.default_rng([SEED, part]))[:2]])
    on = lambda x: exchange(x[:, c.rows], c.row_targets, c.targets)  # noqa: E731
    found = audited(on(q), c, sets, NgramLanguage(), temperatures, finer=on(finer), read_sets=(0, 1), crowds=crowds_of(np.unique(c.people)))
    people = list(np.unique(c.people))
    return {**found, "names": [(decoder, a, n) for n in ORDERS for a in AMOUNTS], "temperatures": temperatures, "people": people, "texts": len(here),
            "replayed": replayed(decoder, elsewhere, temperatures, people, REPLAYED, np.random.default_rng([SEED, part, 1]))}


def together(several) -> dict:
    """The spellers of several decoders, one after the other."""
    every = [k for k in several[0] if k in ("rates", "stated", "terms", "finer", "replayed") or k.startswith("follows")]
    return {**several[0], **{k: np.concatenate([x[k] for x in several]) for k in every}, "names": [n for x in several for n in x["names"]]}


def typed_errors(parts, rival) -> dict:
    """Forecast against count over the spellers of both halves of the messages, averaged over the participants and one person at a time;
    beside it the counts on the calibration letters, after correct text (``rival``) and with the errors left in."""
    n, last = len(parts[0]["people"]), len(WEIGHTS) - 1
    spellers = [one_weight(as_spellers(p, 0), last) for p in parts]
    setup = {"counted_in_the_setup": [of_the_setup(rival, p["names"], p["people"]) for p in parts], "replayed_in_the_setup": [p["replayed"] for p in parts]}

    def errors(w):
        read_, out = [averages(s, 0, w) for s in spellers], {}
        for label, several in setup.items():
            for m, x in zip(read_, several):
                x = np.einsum("spc,p->sc", x, w) / w.sum()
                m[label] = {"rescue": x[:, 0], "capture": x[:, 1]}
        for kind in KINDS:
            count = np.concatenate([truth(m, kind) for m in read_])
            out[kind] = {r: (np.concatenate([truth(m[r], kind) for m in read_]), count) for r in (*FORECASTS, *setup) if r in read_[0]}
        return out
    left = [errors(np.where(np.arange(n) == i, 0.0, 1.0)) for i in range(n)]
    averaged = {kind: {"counted": float(of["audit"][1].mean()), "readings": {r: {**accuracy(a, b), "mean_error_interval": jackknife(
        np.abs(a - b).mean(), {"everybody": [np.abs(np.subtract(*d[kind][r])).mean() for d in left]}, least=0.0)} for r, (a, b) in of.items()}} for kind, of in errors(np.ones(n)).items()}
    single = {"audit": [p["follows_alone"][:, last, 0] for p in parts], **setup}
    count = [p["rates"][:, last, 0][..., [RATES.index("rescue"), RATES.index("harm")]] for p in parts]
    of = lambda x, kind: truth({"rescue": x[..., 0], "capture": x[..., 1]}, kind)  # noqa: E731
    alone = {r: {kind: float(np.nanmean(np.concatenate([np.abs(of(x, kind) - of(c, kind)) for x, c in zip(said, count)]))) for kind in KINDS} for r, said in single.items()}
    return {"averages": averaged, "one_person_at_a_time": alone}


def typed_weights(parts) -> dict:
    """The weight that the forecast sets from unlabelled letters, and what it does to the letters that count: for all participants together and for
    one at a time."""
    names, everybody, alone = (*AUDITS, MOST), {}, {}
    rules = [read_rules(p["rates"], told(p, 1), None, WEIGHTS, (1, 2)) for p in parts]
    each = [of_each_person(p["rates"], told(p, 1, alone=True), {}, 1, 2, AIMS, WEIGHTS, names) for p in parts]
    usual = int(np.abs(np.log(rules[0]["weight"])).argmin())
    for rule in names:
        at = [chosen(c, rule, {}, AIMS) for c in rules]
        lost, won = (np.concatenate([np.take_along_axis(c[k], j, 1) for c, j in zip(rules, at)]) for k in ("harm", "gain"))
        everybody[rule] = {"gain": won.mean(0).tolist(), "loss": lost.mean(0).tolist(), "worst_loss": lost.max(0).tolist(),
                          "median_weight": np.median(np.concatenate([c["weight"][j] for c, j in zip(rules, at)]), 0).tolist()}
        lost, won = np.concatenate([x[rule] for x in each], 1)
        alone[rule] = {"gain": np.nanmean(won, (0, 1)).tolist(), "loss": np.nanmean(lost, (0, 1)).tolist(), "above_5_percent": (lost[np.isfinite(lost[..., 0])] > LIMIT).mean(0).tolist()}
    everybody["full_weight"] = {"gain": float(np.concatenate([c["gain"][:, usual] for c in rules]).mean()), "loss": float(np.concatenate([c["harm"][:, usual] for c in rules]).mean())}
    return {"accepted_losses": list(AIMS), "everybody": everybody, "one_person_at_a_time": alone}


# ---- what the temperatures are

def eeg_fit(half: str, decoders) -> dict:
    """How well every source calibrates the EEG on the test letters of one half: bits needed for the target, and stated confidence minus accuracy."""
    out = {}
    for source in EEG_FROM:
        eeg = calibrated_eeg(source, half, decoders)
        at = np.take_along_axis(eeg.q, np.broadcast_to(eeg.targets[None, :, None], (*eeg.q.shape[:2], 1)), -1)[..., 0]
        bits, off = -np.log2(np.maximum(at, FLOOR)) @ eeg.mean.T, (eeg.q.max(-1) - (eeg.q.argmax(-1) == eeg.targets)) @ eeg.mean.T
        out[source] = {"|".join(map(str, s)): {"bits": float(b.mean()), "confidence_minus_accuracy": float(o.mean())} for s, b, o in zip(eeg.spellers, bits, off)}
    return out


def listed_temperatures(decoders) -> dict:
    table, raw, priors, index = recordings()
    targets, context = target_indices(table), table["context_prefix"].map(index).to_numpy(int)
    phase = {d: phase_temperatures(d) for d in decoders}
    spread = lambda of: np.quantile([v for k, v in of.items() if k != EVERYBODY], (0.05, 0.5, 0.95), 0).tolist()  # noqa: E731
    return {"eeg": {d: {"calibration_phase_by_sequences": phase[d][SETUP[0]][EVERYBODY].tolist(), "participants_5_50_95_percent": spread(phase[d][SETUP[1]]),
                        "sessions_5_50_95_percent": spread(phase[d][SETUP[2]]), "finer": list(phase[d]["finer"]),
                        "test_letters_by_amount": {str(a): fit_temperature(raw[d, a], targets) for a in AMOUNTS}} for d in decoders},
            "model": {n: {"test_letters": fit_temperature(p[context], targets), "ordinary_text": ordinary_temperatures().get(n)} for n, p in priors.items()}}


# ---- the work

def ledgers_of(job):
    half, eeg_source, decoders = job
    return half, read_ledgers(half, (eeg_source,), decoders=decoders), eeg_fit(half, decoders) if eeg_source == OTHERS else None


def one_comparison(job):
    kind, key, *rest = job
    return kind, key, share_errors(*rest) if kind == "fraction" else forecast_errors(*rest)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--output", type=Path, default=PROJECT / "output" / NAME)
    parser.add_argument("--decoders", nargs="+", default=list(DECODERS), choices=DECODERS)
    parser.add_argument("--allow-unpinned", action="store_true")
    args = parser.parse_args(argv)
    started, pinned, decoders = time.time(), require_pinned_environment(allow=args.allow_unpinned), tuple(args.decoders)
    if args.output == PROJECT / "output" / NAME and decoders != DECODERS:
        raise SystemExit("the stored digest holds all decoders; give another --output for some of them")
    ordinary = ordinary_temperatures()
    with ProcessPoolExecutor(2) as pool:
        ledgers, fit = {}, {}
        for half, found, quality in pool.map(ledgers_of, [(h, e, decoders) for e in EEG_FROM for h in "AB"]):
            for pair, x in found.items():
                ledgers.setdefault(pair, {})[half] = x
            if quality is not None:
                fit[half] = quality
        print(f"fractions read, {time.time() - started:.0f} s", flush=True)
        pairs = [(e, m) for e in EEG_FROM for m in MODEL_FROM]
        jobs = [(e, m, h, decoders) for e, m in pairs for h in "AB"]
        data = {}
        for (e, m, h, _), x in zip(jobs, pool.map(read_forecasts, jobs)):
            data.setdefault((e, m), {})[h] = x
        print(f"forecasts read, {time.time() - started:.0f} s", flush=True)
        rows = {n: kept(path_of(n)) for n in ordinary}
        rivals = {pair: counts_in_the_setup({n: r.__getitem__ for n, r in rows.items()}, ordinary if pair[1] == "ordinary_text" else dict.fromkeys(ordinary, 1.0), decoders)
                  for pair in COUNTED_THERE}
        jobs = []
        for part, inside in (("all_models", lambda n: True), ("models_with_ordinary_text", lambda n: n in ordinary)):
            for pair, x in ledgers.items():
                if part == "all_models" and pair[1] == "ordinary_text":
                    continue
                jobs.append(("fraction", (part, "|".join(pair)), x, np.array([inside(n[2]) for n in x["A"]["names"]])))
            for pair, x in data.items():
                if part == "all_models" and pair[1] == "ordinary_text":
                    continue
                names = x["A"]["names"]
                jobs.append(("forecast", (part, "|".join(pair)), x, np.array([inside(n[2]) for n in names]), rivals.get(pair) if part != "all_models" else None))
        found = {"fraction": {}, "forecast": {}}
        for kind, (part, pair), x in pool.map(one_comparison, jobs):
            found[kind].setdefault(part, {})[pair] = x
        print(f"compared, {time.time() - started:.0f} s", flush=True)
        jobs = [(d, part) for d in decoders for part in (0, 1)]
        typed = dict(zip(jobs, pool.map(typed_part, jobs)))
    parts = [together([typed[d, part] for d in decoders]) for part in (0, 1)]
    warm = [p["temperatures"] for p in parts]
    setup = counts_in_the_setup({n: brown_model(n).prior for n in ORDERS}, {n: float(np.mean([w[n] for w in warm])) for n in ORDERS}, decoders)
    digest = {"description": __doc__, "decoders": decoders, "eeg_sources": EEG_FROM, "model_sources": MODEL_FROM,
              "calibration_letters": {d: len(phase_letters(d)[2]) for d in decoders}, "models_with_ordinary_text": list(ordinary),
              "spellers_per_half": {"all_models": len(ledgers[OTHERS, OTHERS]["A"]["names"]), "models_with_ordinary_text": len(ledgers[SETUP[2], "ordinary_text"]["A"]["names"])},
              "temperatures": listed_temperatures(decoders), "eeg_fit": fit, "fraction": found["fraction"], "forecast": found["forecast"],
              "typed": {"spellers": [len(p["rates"]) for p in parts], "participants": len(parts[0]["people"]), "messages": [p["texts"] for p in parts], "letters": [float(p["letters"][0].sum()) for p in parts],
                        "temperatures": [{str(n): t for n, t in w.items()} for w in warm], "forecast": typed_errors(parts, setup), "weight": typed_weights(parts)},
              "seed": SEED, "pinned_environment": pinned, **code_provenance(), "environment": environment()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(_json_safe(digest), indent=1, sort_keys=True) + "\n")
    if args.output == PROJECT / "output" / NAME:
        shutil.copyfile(args.output, PROJECT / "results" / "digests" / NAME)
    print(f"wrote {args.output} in {time.time() - started:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
