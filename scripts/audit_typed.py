"""Forecast against count in typed text, with the speller's own errors left in.

``audit_archive.py`` reads every letter after the correct text so far. Here the spellers of ``share_level.py`` type messages
themselves, so the language model reads its own earlier errors, as in use. Letters, messages, temperatures and weights are
those of ``share_level.first_cohort``. Everything is calibrated in one half of the participants and read in the other.

The forecast (``audit``) follows the text (``authorship.audit_text``): one trust in the language model after right text, another after an
error, both found without targets. It reads the EEG with the finer calibration of ``authorship.eeg_confidence``. Three simpler forms
stand beside it: with the one temperature that the speller itself uses (``audit_speller_eeg``), with one trust for all letters
(``audit_one_trust``), and with both (``audit_one_trust_speller_eeg``). In the two further cohorts the EEG has one calibration only.

Settings
  n-gram orders 3 to 5 with six decoders and five amounts of EEG (90 spellers);
  the same without Study B, most of whose participants copied the same four words, and separately for letters whose recording was made
  with the same symbol as target and letters whose recording had its symbols exchanged;
  language models that had no part in fitting the curves: letter frequencies, a bigram model, GPT-2 and Qwen2.5-14B;
  first names, random strings and digit strings, for which the models were not made;
  the study's reference model (Qwen2.5-32B), read from its stored outputs;
  two further ALS cohorts, with curves from the whole first cohort; the third once more with EEG temperatures from other people.
Each is read twice: averaged over the participants, and one person at a time, where forecast and count come from the letters of that
person alone. Because a person's recordings return in several messages, forecast and count of one person share their EEG; in
``own_recordings_apart`` they come from different recordings of the same person.

Forecasts, curves, regressions and errors are those of ``audit_archive.py``. Curves are fitted to everyday text, and once more to
everyday text together with the other kinds of text except the one that is read. The count of the same speller in the fitting
participants comes from everyday text (``same_speller_elsewhere``) and from the kind of text that is read (``same_text_elsewhere``; for
the reference model from its stored outputs, for the two neural models with everyday text only). Where a language model was typed at a weight that
the n-gram orders were not typed at, the measures of the fitting spellers are interpolated between their weights. Intervals of
averages come from a jackknife over participants with every curve fitted again. For one person at a time, intervals resample
participants and keep the curves as fitted; ``harm_found`` is the share of person-speller pairs with fewer letters right than the EEG
alone for which the forecast says so, ``false_alarms`` the share of the other pairs for which it says so.

The typed letters are kept in output/intermediate/audit_typed_<group>_<half>.npz for ``audit_weight.py``.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.sparse import csr_matrix

PROJECT = Path(__file__).resolve().parents[1]
for entry in (PROJECT, PROJECT / "scripts"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from audit_archive import (COLUMNS, FORECASTS, KINDS, READINGS, SAME_WORDS, OtherPeoplesTemperature, averages, by_eeg_accuracy, compared, forecasts, letters_read,  # noqa: E402
                           net_losses, points_of, pooled, recorded_sequences, setting, trust_given, truth, versions_of)
from authorship.audit import FACE_VALUE, GRID, Listener, letter_terms, powered, read  # noqa: E402
from authorship.audit_text import Letters, Readers, followed, letters_of, tables  # noqa: E402
from authorship.calibration import fit_temperature  # noqa: E402
from authorship.eeg_confidence import confident, fit_confidence  # noqa: E402
from authorship.free_text import MEASURES, type_messages  # noqa: E402
from authorship.grid import symbol_index  # noqa: E402
from authorship.information_share import fuse  # noqa: E402
from authorship.level_control import rates  # noqa: E402
from authorship.message_cells import (KINDS as FILES, STORED, THIRD_KEYS, SecondCohort, ThirdCohort, exchange, new_cells,  # noqa: E402
                                      stored_cells, texts_of)
from authorship.neural_language import NeuralLanguage  # noqa: E402
from authorship.ngram_language import ORDERS, NgramLanguage  # noqa: E402
from authorship.provenance import code_provenance, environment, require_pinned_environment  # noqa: E402
from authorship.speller_systems import (AMOUNTS, DECODERS, halves, interval, neural_posteriors, person_means, product, scaled,  # noqa: E402
                                        selections, target_indices)
from phantom_audit import _json_safe  # noqa: E402
from run_stats import CLUSTER, INTERMEDIATE, N_BOOTSTRAP, SEED  # noqa: E402
from share_level import (NEW_ORDERS, OTHER_TEXTS, PASSES, PASSES_NEURAL, WEIGHTS, WEIGHTS_NEURAL, letter_sets, resampled, typed)  # noqa: E402

NAME = "audit_typed_digest.json"
MODELS = ("gpt2", "Qwen/Qwen2.5-14B")
REFERENCE = "Qwen/Qwen2.5-32B"
FROM_RATES = {"rescue": "rescue", "capture": "harm", "changed": "changed", "neural_top": "neural_top", "fused_entropy": "fused_entropy",
              "prior_bits": "prior_bits", "neural_bits": "neural_bits", "eeg_right": "neural_correct", "shared_bits": "shared_bits", "neural_entropy": "neural_entropy",
              "prior_entropy": "prior_entropy"}
TEXTS = ("everyday", *OTHER_TEXTS)
GROUPS = {"ngram": (ORDERS, DECODERS, WEIGHTS, PASSES, TEXTS), "low": (NEW_ORDERS, DECODERS[:2], WEIGHTS_NEURAL, PASSES_NEURAL, TEXTS[:1]),
          **{m: ((m,), DECODERS[:2], WEIGHTS_NEURAL, PASSES_NEURAL, TEXTS) for m in MODELS}}
FULL = {"ngram": len(WEIGHTS) - 1, **{g: int(np.abs(np.log(WEIGHTS_NEURAL)).argmin()) for g in ("low", *MODELS)}}
# Sets of everyday letters. The first six are those of ``share_level.letter_sets``: letters that set a weight, letters that count, and the
# first 25, 50, 100 and 200 letters of each person; the last four are the counted letters whose recordings are not among those.
SETTING, COUNTING, FIRST, ALL, SAME_SYMBOL, EXCHANGED, READ_HERE, COUNT_THERE, APART = 0, 1, (2, 3, 4, 5), 6, 7, 8, 9, 10, (11, 12, 13, 14)
EVERY = {"everyday": ALL, **{k: 0 for k in OTHER_TEXTS}}  # the set that holds all letters; the other texts have three sets: all, setting, counting
READ = {"everyday": (ALL, SETTING, *FIRST, SAME_SYMBOL, EXCHANGED, READ_HERE), **{k: (0, 1) for k in OTHER_TEXTS}}
LIGHT = 2 + len(FIRST)  # so many of these are also followed at the other weights than 1
VERSIONS = ("terms", "finer")
FOLLOWS = tuple(k + label for label in ("", "_speller_eeg") for k in ("follows", "follows_common", "follows_alone", "follows_fit"))
OF_SPELLERS = ("measures", *VERSIONS, *FOLLOWS)  # [weight, speller, ...]


def misfit_for(kind: str) -> tuple:
    """The texts that curves see beside everyday text when ``kind`` is read."""
    return tuple(k for k in OTHER_TEXTS if k != kind)


def crowds_of(names) -> np.ndarray:
    """Participants whose letters are read together, [crowds, participants]: everybody, everybody without Study B, and both but one."""
    out = []
    for one in (np.ones(len(names)), np.array([0.0 if n.startswith(SAME_WORDS) else 1.0 for n in names])):
        out += [one, *(np.where(np.arange(len(one)) == i, 0.0, one) for i in np.flatnonzero(one))]
    return np.stack(out)


def participants_drawn(use: str, half: str, n: int, replicates: int = N_BOOTSTRAP) -> np.ndarray:
    """How often every participant is drawn, [draws, participants], the same in every script. ``half`` is the one that calibrates,
    ``use`` says whether its own participants are drawn ("learn") or those it is applied to ("apply")."""
    rng = np.random.default_rng([SEED, 5, ("learn", "apply").index(use), "AB".index(half)])
    return np.stack([resampled(n, rng) for _ in range(replicates)])


def audited(neural, cells, sets, language, temperatures, weights=WEIGHTS, keys=None, finer=None, read_sets=None, crowds=None, draws=None, light=None, draw_set: int = 1,
            full: int = None) -> dict:
    """Type every message as ``share_level.typed`` does and read every letter on the way.

    ``rates`` [speller, weight, set, participant, measure] are those of ``typed``. For the sets in ``read_sets`` (default: all, in order)
    ``stated`` [speller, weight, read set, participant, 2], the chance of a rescue and of a capture under the posterior that the speller
    acts on, ``terms`` [..., GRID, 3] and, with the EEG posteriors ``finer``, the same read with those are means per letter, NaN for a
    participant without letters in the set. ``letters`` [set, participant] counts them. ``keys``: the symbols a speller offers; shared bits
    in ``rates`` count from their flat prior.

    ``follows...`` [speller, weight, read set, ...] are the readings of ``audit_text.Readers`` with the finer EEG posteriors, or with the
    speller's own if there are no finer ones; ``..._speller_eeg`` are those with the speller's own beside the finer, at the weight number ``full`` only
    (default: the last). That weight is read for all ``read_sets`` and ``crowds`` [crowds, participants], the others for the first ``light`` sets
    (default: all) and everybody together; ``draws`` [draws, participants] belong to the read set number ``draw_set``. What is not read is NaN."""
    neural, sets, code = np.asarray(neural, float), np.asarray(sets, bool), cells.person_code
    read_sets = tuple(range(len(sets))) if read_sets is None else tuple(read_sets)
    keys = np.arange(neural.shape[-1]) if keys is None else np.asarray(keys)
    place = np.zeros(neural.shape[-1], int)
    place[keys] = np.arange(len(keys))
    versions = {"terms": neural, **({} if finer is None else {"finer": np.asarray(finer, float)})}
    own, people, every, chosen = neural.argmax(-1), code.max() + 1, {k: [] for k in ("rates", "stated", *versions)}, sets[list(read_sets)]
    main = "terms" if finer is None else "finer"
    draw_set, full = min(draw_set, len(read_sets) - 1), len(weights) - 1 if full is None else full
    some = Readers(cells.messages, chosen[:light], code, None, draws, draw_set)
    readers = {**dict.fromkeys(range(len(weights)), some), full: Readers(cells.messages, chosen, code, crowds, draws, draw_set)}
    numbers = {v: tuple(range(len(weights))) if v == main else (full,) for v in versions}
    for name, t in temperatures.items():
        heard, exponents = Listener(language.contexts(name)), np.asarray(weights) / t
        shape = (len(chosen), people, len(neural), len(weights))
        sums = {"stated": np.zeros((*shape, 2)), **{v: np.zeros((*shape, len(GRID), 3)) for v in versions}}
        kept = {v: [] for v in versions}  # what ``audit_text`` needs of every letter, step by step

        def hear(rows, values, emitted, heard=heard, exponents=exponents, t=t, sums=sums, kept=kept):
            q, mine = neural[:, None, rows], np.broadcast_to(own[:, None, rows], emitted.shape)
            raised = powered(heard.rows[..., keys] / t)
            for v, rows_of in versions.items():
                some_ = list(numbers[v])
                kept[v].append((rows, letters_of(rows_of[:, None, rows][..., keys], raised[:, some_], place[emitted][:, some_], place[mine][:, some_])))
            k, letter = np.nonzero(chosen[:, rows])
            if not len(k):
                return
            logs = heard.rows * exponents[:, None, None]
            fused = q * np.exp2(logs - logs.max(-1, keepdims=True))
            fused /= fused.sum(-1, keepdims=True)
            found = {v: letter_terms(rows_of[:, None, rows][..., keys], raised, place[emitted], place[mine]) for v, rows_of in versions.items()}
            found["stated"] = np.concatenate([np.take_along_axis(fused, x[..., None], -1) for x in (emitted, mine)], -1) * (emitted != mine)[..., None]
            add = csr_matrix((np.ones(len(k)), (k * people + code[rows][letter], letter)), shape=(len(chosen) * people, len(rows)))
            for v, x in found.items():
                sums[v] += (add @ np.moveaxis(x, 2, 0).reshape(len(rows), -1)).reshape(sums[v].shape)

        counts = type_messages(neural, cells.targets, cells.messages, code, sets, heard, exponents, per_letter=hear)
        letters = counts[0, 0, :, :, MEASURES.index("letters")]
        every["rates"].append(rates(counts))
        every["rates"][-1][..., MEASURES.index("shared_bits")] -= np.log2(neural.shape[-1] / len(keys))
        for v, x in sums.items():
            n = letters[list(read_sets)].reshape(*shape[:2], *(1,) * (x.ndim - 2))
            mean = np.divide(x, n, out=np.full_like(x, np.nan), where=n > 0)
            every[v].append(np.moveaxis(mean, (0, 1), (2, 3)).astype(float if v == "stated" else np.float32))
        for v, steps in kept.items():
            back = np.argsort(np.concatenate([rows for rows, _ in steps]))  # the steps go position by position
            whole = Letters(*(np.concatenate(x, 2)[:, :, back] for x in zip(*(x for _, x in steps))))
            found = followed_texts(whole, len(keys), readers, numbers[v], len(weights), full)
            for k, x in found.items():
                every.setdefault(k + ("" if v == main else "_speller_eeg"), []).append(x)
    return {**{k: np.concatenate(v) for k, v in every.items()}, "letters": letters, "read_sets": np.array(read_sets), "crowds": readers[full].crowds}


def followed_texts(whole, symbols: int, readers: dict, numbers, weights: int, full: int) -> dict:
    """``Readers.read`` for every speller and the weights with these ``numbers``, {reading: [speller, weight, ...]}; ``whole`` holds the letters
    of these weights only. The weight number ``full`` sets the shape, and what others do not read is NaN."""
    out = {}
    for s in range(len(whole.met)):
        for i, w in sorted(enumerate(numbers), key=lambda x: x[1] != full):
            found = readers[w].read(tables(Letters(*(x[s, i] for x in whole)), symbols, readers[w].order))
            for k, x in found.items():
                if k not in out:
                    out[k] = np.full((len(whole.met), weights, *x.shape), np.nan, np.float32)
                out[k][(s, w, *map(slice, x.shape))] = x
    return out


def as_spellers(found, k: int) -> dict:
    """One set of letters in the form that ``audit_archive.averages`` reads: [weight, speller, person, ...]."""
    m, read_sets = found["rates"][:, :, k], list(found.get("read_sets", ()))
    of = {c: m[..., MEASURES.index(name)] for c, name in FROM_RATES.items()}
    of.update(dict.fromkeys(("stated_rescue", "stated_capture"), np.full(m.shape[:-1], np.nan)))
    out = {"letters": float(np.nansum(found["letters"][k])), "letters_of": found["letters"][k]}
    if k in read_sets:
        i = read_sets.index(k)
        of["stated_rescue"], of["stated_capture"] = np.moveaxis(found["stated"][:, :, i], -1, 0)
        out.update({v: found[v][:, :, i].swapaxes(0, 1) for v in (*VERSIONS, *FOLLOWS) if v in found}, crowds=found["crowds"])
    return {**out, "measures": np.stack([of[c] for c in COLUMNS], -1).swapaxes(0, 1)}


def one_weight(data, w: int) -> dict:
    """One weight of the data; a reading that was not made there is left out."""
    of = {k: data[k][w:w + 1] for k in OF_SPELLERS if k in data}
    return {**{k: x for k, x in data.items() if k not in of}, **{k: x for k, x in of.items() if k == "measures" or np.isfinite(x).any()}}


def joined(several) -> dict:
    """The spellers of several data sets with the same participants, one set after the other."""
    return {**several[0], **{k: np.concatenate([d[k] for d in several], 1) for k in OF_SPELLERS if all(k in d for d in several)}}


def everyone(several) -> dict:
    """The same spellers with the participants of several data sets."""
    return {"measures": np.concatenate([d["measures"] for d in several], 2), "letters": sum(d["letters"] for d in several),
            "letters_of": np.concatenate([d["letters_of"] for d in several])}


def between(data, weights, weight: float):
    """The fitting spellers' measures at a weight between two typed ones (linear in its logarithm); None beyond them."""
    x = np.log(weights)
    if not x[0] - 1e-9 <= np.log(weight) <= x[-1] + 1e-9:
        return None
    share = np.array([np.interp(np.log(weight), x, e) for e in np.eye(len(x))])
    return {"measures": np.einsum("w,w...->...", share, data["measures"])[None], "letters": data["letters"], "letters_of": data.get("letters_of")}


def counted_elsewhere(data, other) -> dict:
    """``data`` with the count taken from other letters of the same participants."""
    return {**data, "count": other["measures"][..., :2]}


def each_person(data, w: int) -> dict:
    """The averages of ``audit_archive.averages`` for every pair of speller and person, speller by speller; ``person`` says whose.
    ``count`` holds the counts from other letters, if there are any."""
    values = data["measures"][w]
    spellers, people = values.shape[:2]
    kept = np.isfinite(values[..., 0]).ravel()
    if "count" in data:
        kept &= np.isfinite(data["count"][w][..., 0]).ravel()
    out = {c: values[..., i].ravel()[kept] for i, c in enumerate(COLUMNS)}
    out["person"], out["letters"] = np.tile(np.arange(people), spellers)[kept], np.tile(data["letters_of"], spellers)[kept]
    if "count" in data:
        out["count"] = {k: data["count"][w][..., i].ravel()[kept] for i, k in enumerate(KINDS[:2])}
    terms = {v: data[v][w].reshape(-1, len(GRID), 3)[kept].astype(float) for v in VERSIONS if v in data}
    out.update({name: read(terms[v]) for name, v in versions_of(data).items()})
    if "terms" in terms:
        out["calibrated_sources"] = {k: terms["terms"][:, FACE_VALUE, 1 + i] for i, k in enumerate(KINDS[:2])}
    for label in ("", "_speller_eeg"):  # every person under trusts of their own
        if f"follows_alone{label}" in data:
            out[f"audit{label}"] = dict(zip(KINDS[:2], data[f"follows_alone{label}"][w].reshape(-1, 2)[kept].astype(float).T))
    return out


@lru_cache(maxsize=2)
def language_of(group: str):
    models = GROUPS[group][0]
    return NeuralLanguage(models) if group in MODELS else NgramLanguage(models=models)  # every neural text is stored


def without_shared_recordings(cells, rng) -> np.ndarray:
    """Two sets of letters: every person's recorded selections are divided at random, and a letter follows its recording."""
    out = np.zeros((2, len(cells.rows)), bool)
    for person in sorted(set(cells.people)):
        mine = cells.people == person
        recorded = rng.permutation(np.unique(cells.rows[mine]))
        first = np.isin(cells.rows, recorded[:len(recorded) // 2])
        out[0], out[1] = out[0] | (mine & first), out[1] | (mine & ~first)
    return out


def more_sets(cells, six, rng) -> np.ndarray:
    """The sets of everyday letters named above; a recorded selection belongs to one person."""
    same = np.asarray(cells.row_targets) == cells.targets
    apart = [six[COUNTING] & ~np.isin(cells.rows, cells.rows[six[k]]) for k in FIRST]
    return np.vstack([six, np.ones(six.shape[1], bool), same, ~same, without_shared_recordings(cells, rng), *apart])


def finer_eeg(rows, amount: int, fitted_on, targets):
    """(EEG posteriors with the finer calibration, what was fitted) of one decoder and amount of EEG for all selections."""
    sequences = np.minimum(recorded_sequences(), amount)
    fitted = fit_confidence(rows[fitted_on], sequences[fitted_on], targets[fitted_on])
    return confident(rows, sequences, fitted), fitted


def typed_half(job) -> dict:
    """One decoder and the language models of one group, calibrated in half ``h``: {("learn", text): measures of the same participants,
    ("apply", text): everything of the other participants}. Runs in a process of its own."""
    group, decoder, h = job
    _, _, weights, passes, kinds = GROUPS[group]
    table, language = selections("swlda8"), language_of(group)
    member, people, targets = halves(table), table[CLUSTER].to_numpy(), target_indices(table)
    cells, rng = {k: stored_cells(k, passes, table) for k in kinds}, np.random.default_rng(SEED)
    sets = {"everyday": letter_sets(cells["everyday"], rng)}  # the same random division as in the main analysis
    sets.update({k: np.vstack([np.ones(len(c.targets), bool), letter_sets(c, rng)[:2]]) for k, c in cells.items() if k != "everyday"})
    sets["everyday"] = more_sets(cells["everyday"], sets["everyday"], np.random.default_rng(SEED))
    own, raw = member == h, neural_posteriors(decoder)
    temperatures = {n: language.temperature(n, table, np.flatnonzero(own)) for n in language.models}
    q = np.stack([scaled(rows, fit_temperature(rows[own], targets[own])) for rows in raw])
    fine, out = np.stack([finer_eeg(rows, a, own, targets)[0] for rows, a in zip(raw, AMOUNTS)]), {}
    for use, kind in (*(("learn", k) for k in (kinds if group == "ngram" else kinds[:1])), *(("apply", k) for k in kinds)):
        names = set(people[own if use == "learn" else ~own])
        c, keep = cells[kind].of(names), np.isin(cells[kind].people, list(names))
        neural, of = exchange(q[:, c.rows], c.row_targets, c.targets), sets[kind][:, keep]
        if use == "learn":
            found = typed(neural, c, of, language, temperatures, weights)
            out[use, kind] = {"rates": found, "letters": np.stack([np.bincount(c.person_code[s], minlength=found.shape[3]) for s in of]).astype(float)}
        else:
            draws = participants_drawn("apply", h, len(names)) if kind == "everyday" or group == "ngram" else None
            out[use, kind] = audited(neural, c, of, language, temperatures, weights, finer=exchange(fine[:, c.rows], c.row_targets, c.targets), read_sets=READ[kind],
                                     crowds=crowds_of(sorted(names)), draws=draws, light=LIGHT, full=FULL[group])
        if out[use, kind]["rates"].shape[3] != len(names):
            raise ValueError(f"{kind}: a participant has no letters")
    return out


def further() -> dict:
    """The two further cohorts with the text as typed; cells as in ``audit_archive.further_cohorts``."""
    from information_account import SECOND_MESSAGES, THIRD_MESSAGES
    table, language, rng = selections("swlda8"), NgramLanguage(), np.random.default_rng(SEED)
    temperatures = {n: language.temperature(n, table, np.arange(len(table))) for n in ORDERS}
    texts, second, third = texts_of(stored_cells("everyday", PASSES, table)), SecondCohort(), ThirdCohort()
    cells = new_cells(second.people, texts, SECOND_MESSAGES, second.person, second.targets, rng, same_symbol=False)
    q = np.stack([second.posteriors(cells, k) for k in second.amounts])
    out = {"second_cohort": audited(q, cells, np.ones((1, len(cells.targets)), bool), language, temperatures, crowds=crowds_of(np.unique(cells.people)))}
    cells = new_cells(third.people, [t for t in texts if not any(ch.isdigit() for ch in t)], THIRD_MESSAGES, third.person, third.targets, rng, least=3)
    for name, cohort in (("third_cohort", third), ("third_cohort_others", OtherPeoplesTemperature())):
        out[name] = audited(cohort.posteriors(cells)[None], cells, np.ones((1, len(cells.targets)), bool), NgramLanguage(third.restricted), temperatures,
                            keys=np.array(sorted(THIRD_KEYS)), crowds=crowds_of(np.unique(cells.people)))
    return {k: as_spellers(v, 0) for k, v in out.items()}


def stored_files(kind: str, p: int) -> Path:
    """Stored outputs of the reference model; everyday text as in the paper, with priors that respect word boundaries."""
    folder = PROJECT / "output" / "g2" if kind == "everyday" else STORED
    return folder / f"rows__{FILES[kind]}__{REFERENCE.replace('/', '_')}__swlda8__fixed__none__pass{p:02d}.parquet"


def stored_outputs(kind: str, half=None):
    """The letters that the reference model typed in the study's stored runs, read as above (one speller, full weight).

    Both sources are rebuilt with the temperatures kept in the files. ``half`` keeps the participants of one half; the finer
    calibration of the EEG is then fitted in the other."""
    files = [stored_files(kind, p) for p in PASSES]
    settings = [json.loads(pq.read_schema(f).metadata[b"free_composition"]) for f in files]
    table = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    recorded, raw = selections("swlda8"), neural_posteriors("swlda8", (AMOUNTS[-1],))[0]
    member = halves(recorded)
    if half is not None:
        table = table[table["participant"].isin(set(recorded[CLUSTER][member == half]))]
    table = table.sort_values(["participant", "pass_index", "message_id", "position"], kind="stable").reset_index(drop=True)
    cache = pd.read_parquet(files[0].parent / f"prior_cache__{REFERENCE.replace('/', '_')}.parquet")
    place = dict(zip(cache["context"], range(len(cache))))
    given = np.stack(cache["p_lm"].iloc[table["context"].map(place)].map(np.asarray).to_numpy())
    row = {key: i for i, key in enumerate(zip(recorded["relative_path"], recorded["trial_number"]))}
    source = np.array([row[k] for k in zip(table["source_relative_path"], table["source_trial_number"])])
    warmth = [settings[0][f"{s}_temperature"] for s in ("neural", "prior")]
    t_q, t_p = (table["participant"].map(t).to_numpy(float) if isinstance(t, dict) else np.full(len(table), float(t)) for t in warmth)
    targets, meant = (table[c].map(symbol_index).to_numpy(int) for c in ("target", "source_target"))
    q, p = exchange(scaled(raw[source], t_q), meant, targets), scaled(given, t_p)
    fused, raised = fuse(q, p), powered(np.log2(np.maximum(p, 1e-300)))
    values, terms = letters_read(q, p, fused, targets)
    of, eeg, choices = {"measures": values, "terms": terms}, {"terms": q}, (fused.argmax(1), q.argmax(1))
    if half is not None:
        eeg["finer"] = exchange(finer_eeg(raw, AMOUNTS[-1], member != half, target_indices(recorded))[0][source], meant, targets)
        of["finer"] = letter_terms(eeg["finer"], raised, *choices)
    people, owner = np.unique(table["participant"].to_numpy(), return_inverse=True)
    message = table.groupby(["participant", "pass_index", "message_id"], sort=False).ngroup().to_numpy()
    first, rng = np.zeros(len(table), bool), np.random.default_rng(SEED)  # half of every person's recorded selections
    for person in range(len(people)):
        mine = rng.permutation(np.unique(source[owner == person]))
        first |= (owner == person) & np.isin(source, mine[:len(mine) // 2])
    readers = Readers(np.split(np.arange(len(table)), np.flatnonzero(np.diff(message)) + 1), np.stack([np.ones(len(table), bool), first]), owner, crowds_of(people))
    letters = {v: tables(letters_of(e, raised, *choices), q.shape[1], readers.order) for v, e in eeg.items()}
    main, follows = "terms" if half is None else "finer", {}
    for v, t in letters.items():
        follows.update({k + ("" if v == main else "_speller_eeg"): x for k, x in readers.read(t).items() if k in FOLLOWS})

    def of_letters(chosen, number=None) -> dict:
        """Means of every participant over the chosen letters, in the form that ``audit_archive.averages`` reads; ``number`` of the set
        that the text was followed for."""
        n = np.bincount(owner[chosen], minlength=len(people)).astype(float)
        mean = np.zeros((len(people), chosen.sum()))
        mean[owner[chosen], np.arange(chosen.sum())] = 1 / n[owner[chosen]]
        out = {k: product(mean, x[chosen].reshape(chosen.sum(), -1)).reshape(1, 1, len(people), *x.shape[1:]) for k, x in of.items()}
        for x in out.values():
            x[:, :, n == 0] = np.nan
        if number is not None:
            out.update({k: x[None, None, number] for k, x in follows.items()}, crowds=readers.crowds)
        return {**out, "letters": float(chosen.sum()), "letters_of": n}

    data = of_letters(np.ones(len(table), bool), 0)
    overturned = np.empty(len(table))
    overturned[readers.order.letters] = followed(letters[main], *follows["follows_fit"][0].tolist(), changes=True)[2][:, 0]
    spared = np.exp(np.bincount(message, np.log1p(-np.minimum(overturned, 1 - 1e-12))))  # no overturned letter in the message
    hit = np.bincount(message, values[:, COLUMNS.index("capture")]) > 0
    messages = pd.DataFrame({"person": owner[np.unique(message, return_index=True)[1]], "forecast": 1 - spared, "counted": hit.astype(float)}).groupby("person").mean()
    data.update(people=list(people), apart=counted_elsewhere(of_letters(first, 1), of_letters(~first)), messages={k: messages[k].tolist() for k in messages},
                output=choices[0], stored_output=table["emitted"].map(symbol_index).to_numpy(int))
    return data, table


def one_person_at_a_time(fit, wrong, use, replicates: int, same=None) -> dict:
    """Forecast and count for every pair of speller and person; curves are fitted to the persons of ``fit`` and, a second time, to these and
    ``wrong``. ``same`` holds the spellers of ``use`` in the fitting participants, with the same kind of text. Where the count comes from other letters than the forecast, the person's own count in the forecast's letters
    stands beside it (``own_count_elsewhere``)."""
    rng, parts = np.random.default_rng(SEED), []
    for i, (a, b) in enumerate(zip(fit, use)):
        x, y = each_person(a, 0), each_person(b, 0)
        seen = None if wrong is None else pooled([x, each_person(wrong[i], 0)])
        count = {kind: truth(y.get("count", y), kind) for kind in KINDS}
        found = {kind: forecasts((x, seen), y, kind) for kind in KINDS}
        kept = np.isfinite(b["measures"][0, :, :, 0]) & (np.isfinite(b["count"][0, :, :, 0]) if "count" in b else True)
        for kind in KINDS:
            found[kind].pop("same_speller_elsewhere", None)
            if a["measures"].shape[1] == b["measures"].shape[1]:
                found[kind]["same_speller_elsewhere"] = np.repeat(truth(averages(a, 0), kind), b["measures"].shape[2])[kept.ravel()]
            if same is not None:
                found[kind]["same_text_elsewhere"] = np.repeat(truth(averages(same[i], 0), kind), b["measures"].shape[2])[kept.ravel()]
            if "count" in y:
                found[kind]["own_count_elsewhere"] = truth(y, kind)
        parts.append((y["person"], count, found))
    out = {"pairs": int(sum(len(p[0]) for p in parts)), "participants": int(sum(len(np.unique(p[0])) for p in parts))}
    people = [b["measures"].shape[2] for b in use]

    def of_people(value, chosen):
        """Sum and number of a value over the pairs of every person, the persons of both parts one after the other."""
        return np.concatenate([np.stack([np.bincount(p[0], np.where(c, v, 0.0), n), np.bincount(p[0], c.astype(float), n)], 1) for p, n, v, c in zip(parts, people, value, chosen)])

    draws = np.concatenate([rng.integers(0, n, (replicates, n)) + s for n, s in zip(people, np.r_[0, np.cumsum(people)[:-1]])], 1)

    def share(value, chosen=None):
        s = of_people(value, [np.ones(len(p[0]), bool) for p in parts] if chosen is None else chosen)
        if s[:, 1].sum() == 0:
            return None
        again = s[draws].sum(1)
        return interval(s[:, 0].sum() / s[:, 1].sum(), (again[:, 0] / np.maximum(again[:, 1], 1e-12))[again[:, 1] > 0])

    for kind in KINDS:
        readings = {r: {"mean_error": share([np.abs(f[kind][r] - c[kind]) for _, c, f in parts])} for r in parts[0][2][kind]}
        for r in readings:
            if r != "audit":
                readings[r]["error_minus_audit"] = share([np.abs(f[kind][r] - c[kind]) - np.abs(f[kind]["audit"] - c[kind]) for _, c, f in parts])
        out[kind] = {"counted": share([c[kind] for _, c, _ in parts]), "readings": readings}
    harmed = [c["net"] < 0 for _, c, _ in parts]
    said = {r: [(f["net"][r] < 0).astype(float) for _, _, f in parts] for r in parts[0][2]["net"]}
    out["net_harm"] = {"counted": share([h.astype(float) for h in harmed]),
                       "readings": {r: {"harm_found": share(s, harmed), "false_alarms": share(s, [~h for h in harmed])} for r, s in said.items()}}
    return out


def both_views(job):
    """One setting at full weight, averaged over the participants and one person at a time; runs in a process of its own."""
    name, learn, wrong, same, use, people, replicates = job
    out = {"averages": setting((name, learn, wrong, same, use, people, None))[1]} if people is not None else {}
    fit, seen = (learn, wrong) if len(use) == 2 else ([everyone(learn)], [everyone(wrong)])
    if people is None or all(w.all() for w in people.values()):
        out["one_person_at_a_time"] = one_person_at_a_time(fit, seen, use, replicates, same)
    return name, out


def persons_of(use, people, recordings, speller: int) -> dict:
    """Corrected, overturned and net letters of every person with one speller, forecast and count, and how many of the persons with a
    net loss the forecast finds. ``recordings`` {person: number of recorded selections}."""
    out = {}
    for d, names in zip(use, people):
        m = each_person({**d, **{k: d[k][:, speller:speller + 1] for k in OF_SPELLERS if k in d}}, 0)
        for i, person in enumerate(m["person"]):
            out[names[person]] = {"letters": float(m["letters"][i]), "recordings": int(recordings[names[person]]),
                                  **{kind: [round(float(truth(m["audit"], kind)[i]), 5), round(float(truth(m, kind)[i]), 5)] for kind in KINDS}}
    net = np.array([v["net"] for v in out.values()])
    enough = np.array([v["recordings"] >= 30 for v in out.values()])
    return {"persons": out, "net_losses": net_losses(net[:, 0], net[:, 1]), "net_losses_with_30_recordings": net_losses(net[enough, 0], net[enough, 1])}


def message_figures(of, replicates: int) -> dict:
    """Share of messages with at least one overturned letter, forecast and count, averaged over participants."""
    x = {k: np.concatenate([d["messages"][k] for d in of]) for k in ("forecast", "counted")}
    n = len(x["counted"])
    draws = np.random.default_rng(SEED).integers(0, n, (replicates, n))
    return {**{k: interval(v.mean(), v[draws].mean(1)) for k, v in x.items()}, "difference": interval((x["forecast"] - x["counted"]).mean(), (x["forecast"] - x["counted"])[draws].mean(1))}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--replicates", type=int, default=N_BOOTSTRAP)
    parser.add_argument("--output", type=Path, default=PROJECT / "output" / NAME)
    parser.add_argument("--allow-unpinned", action="store_true")
    args = parser.parse_args(argv)
    started, pinned = time.time(), require_pinned_environment(allow=args.allow_unpinned)
    jobs, ready, data, everyday = [(g, d, h) for g, of in GROUPS.items() for h in "AB" for d in of[1]], {}, {}, {}
    with ProcessPoolExecutor(2) as pool:
        for job, found in zip(jobs, pool.map(typed_half, jobs)):
            ready[job] = found
            print(f"  {' '.join(job)} typed, {time.time() - started:.0f} s", flush=True)
    for g, (_, decoders, *_) in GROUPS.items():
        for h in "AB":
            first, kept = ready[g, decoders[0], h], {}
            for key in first:
                same = ("letters", "read_sets", "crowds")
                m = {x: first[key][x] if x in same else np.concatenate([ready[g, d, h][key][x] for d in decoders]) for x in first[key]}
                kept.update({f"{'|'.join(key)}|{x}": v for x, v in m.items()})
                data[(g, h, *key)] = as_spellers(m, EVERY[key[1]])
                if key == ("apply", "everyday") and g == "ngram":
                    everyday[h] = {k: one_weight(as_spellers(m, k), FULL[g]) for k in (SAME_SYMBOL, EXCHANGED, READ_HERE, COUNT_THERE)}
            np.savez(INTERMEDIATE / f"audit_typed_{g.replace('/', '_')}_{h}.npz", **kept)
    del ready
    table, cohorts = selections("swlda8"), further()
    larger = {kind: [stored_outputs(kind, "BA"["AB".index(h)])[0] for h in "AB"] for kind in TEXTS}
    print(f"everything typed, {time.time() - started:.0f} s", flush=True)

    member, groups = halves(table), table[CLUSTER].to_numpy()
    names, recordings = {h: sorted(set(groups[member == h])) for h in "AB"}, dict(zip(*np.unique(groups, return_counts=True)))
    others = [names["B"], names["A"]]  # the participants read with what half A, half B learned
    slim = lambda d: {k: d[k] for k in (*OF_SPELLERS, "crowds", "count", "letters", "letters_of") if k in d}  # noqa: E731
    learned = {k: [data["ngram", h, "learn", k] for h in "AB"] for k in TEXTS}
    fit = [slim(one_weight(d, FULL["ngram"])) for d in learned["everyday"]]
    wrong = {k: [slim(joined([one_weight(learned[m][i], FULL["ngram"]) for m in misfit_for(k)])) for i in (0, 1)] for k in TEXTS}
    at = lambda g, k: [slim(one_weight(data[g, h, "apply", k], FULL[g])) for h in "AB"]  # noqa: E731
    new, decoders, amounts = {m: at(m, "everyday") for m in MODELS}, GROUPS["low"][1], len(AMOUNTS)

    def only_orders(d, i):  # spellers go decoder by decoder, within it order by order
        keep = np.concatenate([np.arange(amounts) + amounts * (len(NEW_ORDERS) * j + i) for j in range(len(decoders))])
        return {**d, **{k: d[k][:, keep] for k in OF_SPELLERS if k in d}}
    new.update({f"ngram{n}": [only_orders(d, i) for d in at("low", "everyday")] for i, n in enumerate(NEW_ORDERS)})
    of_text = {k: [slim(one_weight(d, FULL["ngram"])) for d in learned[k]] for k in TEXTS}  # counts of the fitting participants on the text that is read
    everyday_there = {g: [slim(one_weight(data[g, h, "learn", "everyday"], FULL[g])) for h in "AB"] for g in ("low", *MODELS)}
    of_models = {**{m: everyday_there[m] for m in MODELS}, **{f"ngram{n}": [only_orders(d, i) for d in everyday_there["low"]] for i, n in enumerate(NEW_ORDERS)}}
    unseen = {"everyday": [joined([new[m][i] for m in new]) for i in (0, 1)], **{k: [joined([at(m, k)[i] for m in MODELS]) for i in (0, 1)] for k in OTHER_TEXTS}}
    all_ = {h: np.ones(len(names[h])) for h in "AB"}
    elsewhere = {h: np.array([0.0 if p.startswith(SAME_WORDS) else 1.0 for p in names[h]]) for h in "AB"}
    uses = {"other_people": ("everyday", at("ngram", "everyday"), all_), "without_study_b": ("everyday", at("ngram", "everyday"), elsewhere),
            "same_symbol_recordings": ("everyday", [slim(everyday[h][SAME_SYMBOL]) for h in "AB"], all_), "exchanged_recordings": ("everyday", [slim(everyday[h][EXCHANGED]) for h in "AB"], all_),
            "own_recordings_apart": ("everyday", [slim(counted_elsewhere(everyday[h][READ_HERE], everyday[h][COUNT_THERE])) for h in "AB"], None),
            "unseen_models": ("everyday", unseen["everyday"], all_), **{f"unseen_models|{m}": ("everyday", d, all_) for m, d in new.items()},
            **{f"{k}|ngram": (k, at("ngram", k), all_) for k in OTHER_TEXTS}, **{f"{k}|unseen_models": (k, unseen[k], all_) for k in OTHER_TEXTS},
            **{f"{k}|reference_model": (k, [slim(d) for d in of], all_) for k, of in larger.items()},
            "own_recordings_apart|reference_model": ("everyday", [slim(d["apart"]) for d in larger["everyday"]], None),
            **{c: ("everyday", [slim(one_weight(d, FULL["ngram"]))], {**all_, "cohort": np.ones(d["measures"].shape[2])}) for c, d in cohorts.items()}}
    same = {**{n: of_text["everyday"] for n in ("other_people", "without_study_b", "same_symbol_recordings", "exchanged_recordings", "own_recordings_apart")},
            "unseen_models": [joined([of_models[m][i] for m in new]) for i in (0, 1)], **{f"unseen_models|{m}": of_models[m] for m in new}, **{f"{k}|ngram": of_text[k] for k in OTHER_TEXTS},
            **{f"{k}|reference_model": [slim({x: v for x, v in d.items() if x == "measures"}) for d in of[::-1]] for k, of in larger.items()}}
    same["own_recordings_apart|reference_model"] = same["everyday|reference_model"]
    with ProcessPoolExecutor(2) as pool:
        full = dict(pool.map(both_views, [(name, fit, wrong[k], same.get(name), use, people, args.replicates) for name, (k, use, people) in uses.items()]))
    print(f"compared at full weight, {time.time() - started:.0f} s", flush=True)

    every = {}
    for name, group, kind in (("other_people", ("ngram",), "everyday"), ("unseen_models", ("low", *MODELS), "everyday"),
                              *((f"{k}|ngram", ("ngram",), k) for k in OTHER_TEXTS), *((f"{k}|unseen_models", MODELS, k) for k in OTHER_TEXTS)):
        for w, weight in enumerate(GROUPS[group[0]][2]):
            use = [averages(joined([one_weight(data[g, h, "apply", kind], w) for g in group]), 0) for h in "AB"]
            a = [between(d, WEIGHTS, weight) for d in learned["everyday"]]
            if a[0] is None:  # no curve reaches this weight: the forecasts without targets only
                found = compared([((averages(one_weight(d, FULL["ngram"]), 0), None), u) for d, u in zip(learned["everyday"], use)])
                for of in found.values():
                    of["readings"] = {r: v for r, v in of["readings"].items() if r in (*FORECASTS, "output_posterior")}
            else:
                a = [averages(d, 0) for d in a]
                seen = [pooled([m, *(averages(between(learned[k][i], WEIGHTS, weight), 0) for k in misfit_for(kind))]) for i, m in enumerate(a)]
                found = compared(list(zip(zip(a, seen), use)))
            every.setdefault(name, {})[f"{weight:g}"] = found
    for c, d in cohorts.items():
        for w, weight in enumerate(WEIGHTS):
            a = averages(everyone([one_weight(x, w) for x in learned["everyday"]]), 0)
            seen = pooled([a, *(averages(everyone([one_weight(x, w) for x in learned[k]]), 0) for k in OTHER_TEXTS)])
            every.setdefault(c, {})[f"{weight:g}"] = compared([((a, seen), averages(one_weight(d, w), 0))])
    last = amounts - 1  # SWLDA with all flashes
    shown = {"ngram5": ("ngram", amounts * ORDERS.index(5) + last), **{m: (m, last) for m in MODELS}}
    persons = {f"{name}|{k}": persons_of(at(g, k), others, recordings, i) for name, (g, i) in shown.items() for k in TEXTS}
    persons.update({f"{REFERENCE}|{k}": persons_of([slim(d) for d in of], [d["people"] for d in of], recordings, 0) for k, of in larger.items()})
    read_ = {name: [averages(d, 0) for d in use] for name, (_, use, _) in uses.items()}
    digest = {"description": __doc__, "readings": READINGS, "weights": {"ngram": WEIGHTS.tolist(), "unseen_models": WEIGHTS_NEURAL.tolist()},
              "spellers": {name: int(use[0]["measures"].shape[1]) for name, (_, use, _) in uses.items()},
              "participants": {name: [int(d["measures"].shape[2]) for d in use] for name, (_, use, _) in uses.items()},
              "letters": {name: [d["letters"] for d in use] for name, (_, use, _) in uses.items()},
              "full_weight": full, "every_weight": every, "points": {name: points_of(m) for name, m in read_.items()}, "trust": {name: trust_given(m) for name, m in read_.items()},
              "by_eeg_accuracy": {f"read_in_{o}": by_eeg_accuracy(d, 0) for o, d in zip("BA", at("ngram", "everyday"))}, "persons": persons,
              "messages_with_an_overturned_letter": {k: message_figures(of, args.replicates) for k, of in larger.items()},
              "replicates": args.replicates, "seed": SEED, "pinned_environment": pinned, **code_provenance(), "environment": environment()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(_json_safe(digest), indent=1, sort_keys=True) + "\n")
    if args.output == PROJECT / "output" / NAME:
        shutil.copyfile(args.output, PROJECT / "results" / "digests" / NAME)
    print(f"wrote {args.output} in {time.time() - started:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
