"""Is somebody spelling? Running text from a speller whose user attends to all, some or none of the letters.

A stream is 200 letters of running text by one participant (``authorship.attention_streams``): held-out temperatures, the
language model at full weight and everything typed so far, right or wrong, as its context. In 0, 25, 50, 75 or 100% of the
letters, drawn at random, the evidence is a recorded selection of that participant; in the others it is rebuilt from the
participant's responses to flashes that did not light the target. The main speller is SWLDA with the 5-gram and all recorded
sequences. Others have fewer sequences, another decoder or another language model, lose attention in two other ways (only
flashes long after the last target flash; the recorded scores rotated in time), or stop after 1, 2, 3, 5 or all sequences as
soon as the fused confidence is 0.8.

Read without targets over windows of 20 to 200 letters: shared bits, confidence and entropy of the fused posterior,
probability of the typed text under the language model, neural confidence, disagreement, unique model bits and NCF. Each is
read in its everyday direction, with one cut-off for all participants (AUROC), and within participants.

A test needs a cut-off. For every measure it is the value that 5% of the main speller's windows of 20 letters without
attention pass; it is then read in the other spellers, and, learned in all other participants, in each participant of the main
speller. Shared bits also give a test without a cut-off from data: without information in the EEG their running sum reaches
log2(20) with a chance of at most 5% if the amount of EEG per letter is fixed (``authorship.ledger``). It is read as it stands
and with the language model mixed in equal parts with a flat one. A speller that stops early is also read with one bet per
step of the EEG (``stepwise``), for which the 5% holds whenever it stops.

The main speller also types with attention to other things than everyday messages: first names, random strings, digit strings,
or the letter E throughout.

Neural language models are asked on another machine for texts not yet stored (``--host``); with stored texts the run needs
no other machine. The 5% is a limit for one window, or for the running sum of one whole stream; how often at least one of a stream's
ten windows passes is given beside it. Intervals resample participants.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
for entry in (PROJECT, PROJECT / "scripts"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from authorship.attention_streams import (DIRECTION, idle_evidence, pair_matrix, pooled_auroc, summed_evidence, type_streams,  # noqa: E402
                                          wanted_text, windows)
from authorship.flashes import unpack_membership  # noqa: E402
from authorship.grid import SYMBOLS, symbol_index  # noqa: E402
from authorship.information_share import summed_share  # noqa: E402
from authorship.ledger import hedged, letters_to_certify  # noqa: E402
from authorship.message_cells import stored_cells, texts_of  # noqa: E402
from authorship.neural_language import NeuralLanguage  # noqa: E402
from authorship.ngram_language import NgramLanguage  # noqa: E402
from authorship.priors import load_brown_corpus, normalize_corpus  # noqa: E402
from authorship.provenance import code_provenance, environment, require_pinned_environment  # noqa: E402
from authorship.speller_systems import (AMOUNTS, DECODERS, INTERMEDIATE, held_out_temperature, interval, neural_posteriors, normalised,  # noqa: E402
                                        scaled, selections, target_indices)
from phantom_audit import _json_safe  # noqa: E402
from run_stats import CLUSTER, N_BOOTSTRAP, SEED  # noqa: E402

NAME = "patient_in_loop_digest.json"
ORDER = 5
LETTERS, STREAMS = 200, 50  # streams per participant with an n-gram
STREAMS_NEURAL = {"gpt2": 3, "Qwen/Qwen2.5-14B": 3}  # one for any other neural model
FRACTIONS = (0.0, 0.25, 0.5, 0.75, 1.0)
MIXED_LETTERS = 100  # letters of the mixed streams with a neural language model
WINDOWS, STOP, ALPHA = (20, 50, 100, 200), 0.8, 0.05
TEST_WINDOW, SAMPLES = 20, 5
ALL = AMOUNTS.index(99)
READ = (*DIRECTION, "correct")
OTHER_TEXTS = ("one_letter", "names", "random", "digits")


def evidence_at(fraction, chance, attended, idle, recorded):
    """Evidence and recorded symbols when ``fraction`` of the letters are attended (the same letters stay attended as it grows)."""
    attends = chance < fraction
    return np.where(attends[None, ..., None], attended, idle), np.where(attends, recorded, -1)


def recorded_selections(table, decoder) -> dict:
    """Flash data of every participant's selections, for ``idle_evidence``; as in ``neural_posteriors``, decoders other than
    SWLDA leave out flashes with artifacts."""
    flash = pd.read_parquet(INTERMEDIATE / f"flash_{decoder}.parquet",
                            columns=["flash_scores", "flash_masks", "flash_onset_s", "sequence_index", "artifact_free"])
    targets, out = target_indices(table), {}
    for i, (person, row) in enumerate(zip(table[CLUSTER], flash.itertuples(index=False))):
        use = np.ones(len(row.flash_scores), bool) if decoder.startswith("swlda") else np.asarray(row.artifact_free, bool)
        if use.any():
            out.setdefault(person, []).append(dict(
                scores=np.asarray(row.flash_scores, float)[use], member=unpack_membership(np.asarray(row.flash_masks, np.int64)).astype(float)[use],
                onset=np.asarray(row.flash_onset_s, float)[use], sequence=np.unique(np.asarray(row.sequence_index), return_inverse=True)[1][use],
                target=targets[i]))
    return out


def other_text(kind: str, table, shape) -> np.ndarray:
    """What is attended to in place of everyday messages, (streams, letters): another kind of text, or one letter throughout."""
    if kind == "one_letter":
        return np.full(shape, symbol_index("E"))
    texts, rng = texts_of(stored_cells(kind, (0, 1), table)), np.random.default_rng([SEED, 2])
    return np.array([[symbol_index(c) for c in wanted_text(texts, shape[1], rng)] for _ in range(shape[0])])


class Streams:
    """Evidence and wanted text of every stream; participant ``person[s]`` types stream ``s``. With ``steps``, also the
    evidence of every step by itself, at the temperature of one sequence."""

    def __init__(self, table, decoder: str, per_person: int, modes=("nontarget",), steps=False) -> None:
        groups, targets = table[CLUSTER].to_numpy(), target_indices(table)
        idle, rng = (np.random.default_rng([SEED, k]) for k in (0, 1))  # letters, texts and attention are the same for every decoder
        raw = neural_posteriors(decoder)
        temperature = np.stack([held_out_temperature(r, targets, groups) for r in raw])
        calibrated = np.stack([scaled(r, t) for r, t in zip(raw, temperature)]).astype(np.float32)
        everyone, flashes = sorted(set(groups)), recorded_selections(table, decoder)
        first = {p: int(np.flatnonzero(groups == p)[0]) for p in everyone}
        self.idle, kept = {}, set(everyone)
        for mode in modes:
            found, usable = idle_evidence(flashes, per_person * LETTERS, idle, mode, AMOUNTS)
            kept &= set(usable)
            self.idle[mode] = {p: np.stack([scaled(normalised(r), t) for r, t in zip(x, temperature[:, first[p]])]).astype(np.float32) for p, x in found.items()}
            if steps and mode == modes[0]:
                alone = {p: np.stack([scaled(r, temperature[0, first[p]]) for r in normalised(np.diff(x, axis=0, prepend=0.0))]).astype(np.float32) for p, x in found.items()}
        self.people, self.left_out = [p for p in everyone if p in kept], len(everyone) - len(kept)
        shape = (len(AMOUNTS), len(self.people) * per_person, LETTERS, 36)
        self.idle = {m: np.concatenate([x[p] for p in self.people], 1).reshape(shape) for m, x in self.idle.items()}
        self.person, self.first = np.repeat(np.arange(len(self.people)), per_person), [first[p] for p in self.people]
        rows = np.concatenate([rng.choice(np.flatnonzero(groups == p), (per_person, LETTERS)) for p in self.people])
        self.attended, self.recorded = calibrated[:, rows], targets[rows]
        if steps:
            self.idle_steps = np.concatenate([alone[p] for p in self.people], 1).reshape(shape)
            by_step = np.empty(raw.shape)
            for p in everyone:
                for i, one in zip(np.flatnonzero(groups == p), flashes[p]):
                    by_step[:, i] = np.diff(summed_evidence(one["scores"], one["member"], one["sequence"], AMOUNTS), axis=0, prepend=0.0)
            self.attended_steps = np.stack([scaled(normalised(r), temperature[0]) for r in by_step]).astype(np.float32)[:, rows]
        texts = texts_of(stored_cells("everyday", (0, 1), table))
        self.wanted = np.array([[symbol_index(c) for c in wanted_text(texts, LETTERS, rng)] for _ in self.person])
        self.chance = rng.random(self.recorded.shape)

    def typed(self, language, exponent, fraction, mode="nontarget", amount=ALL, stop=None, letters=LETTERS, wanted=None):
        q, recorded = evidence_at(fraction, self.chance, self.attended, self.idle[mode], self.recorded)
        wanted, steps = self.wanted if wanted is None else wanted, None
        if stop is None:
            q = q[amount:amount + 1]
        else:
            steps = evidence_at(fraction, self.chance, self.attended_steps, self.idle_steps, self.recorded)[0][:, :, :letters]
        return type_streams(q[:, :, :letters], recorded[:, :letters], wanted, language, exponent[self.person], stop, steps)


def real_words(text: str, words) -> tuple:
    """(words of three letters or more that are in ``words``, all such words); the last, unfinished word is left out."""
    found = [w for w in text.split(" ")[:-1] if len(w) >= 3]
    return sum(w in words for w in found), len(found)


def readable(symbols, typed) -> str:
    return "".join(SYMBOLS[s] for s, t in zip(symbols, typed) if t)


def median_stream(text_probability, further: int = 0) -> int:
    """The stream whose text is of median probability under the language model, or one some places above it."""
    means = np.nanmean(text_probability, 1)
    return int(np.argsort(means, kind="stable")[(len(means) - 1) // 2 + further])


def by_person(values, person):
    """Participant means of one value per stream; streams without a value are left out."""
    values, ok = np.asarray(values, float), np.isfinite(values)
    total = np.bincount(person[ok], minlength=person.max() + 1)
    return np.divide(np.bincount(person[ok], values[ok], person.max() + 1), total, out=np.full(person.max() + 1, np.nan), where=total > 0)


def over_people(values, counts):
    """Mean over participants with its interval; ``counts`` (replicates, participants) says how often each is drawn."""
    ok = np.isfinite(values)
    draws = (counts * np.where(ok, values, 0.0)).sum(1) / np.maximum((counts * ok).sum(1), 1e-12)
    return interval(values[ok].mean(), draws)


def pooled_ratio(some, others, counts):
    """``some`` over ``some`` + ``others`` (participant means), added up over participants before the ratio, with its interval."""
    ok = np.isfinite(some) & np.isfinite(others)
    some, others = np.where(ok, some, 0.0), np.where(ok, others, 0.0)
    return interval(float(summed_share(some.sum(), others.sum())), summed_share((counts * some).sum(1), (counts * others).sum(1)))


def level(run, person, counts, words) -> dict:
    """Every measure over all typed letters of a run, and over all attempts for shared bits."""
    typed = run["typed"]
    mean = lambda v, keep: np.divide((v * keep).sum(1), keep.sum(1), out=np.full(len(v), np.nan), where=keep.any(1))  # noqa: E731
    out = {k: over_people(by_person(mean(run[k], typed), person), counts) for k in READ if k != "ncf"}
    neural, model = (by_person(mean(run[k], typed), person) for k in ("unique_neural", "unique_model"))
    out["ncf"] = pooled_ratio(neural, model, counts)
    out["shared_all_attempts"] = over_people(by_person(run["shared"].mean(1), person), counts)
    out["ratio_all_attempts"] = over_people(by_person((2.0 ** run["shared"]).mean(1), person), counts)  # n Z, mean 1 without information
    out["typed"] = over_people(by_person(typed.mean(1), person), counts)
    hits = np.array([real_words(readable(s, t), words) for s, t in zip(run["symbol"], typed)], float)
    known, all_words = (np.bincount(person, hits[:, i], person.max() + 1) for i in (0, 1))
    out["real_words"] = over_people(np.divide(known, all_words, out=np.full(len(known), np.nan), where=all_words > 0), counts)
    return out


def separation(attended, idle, person, sizes, counts, typed_only=True) -> dict:
    """AUROC of every measure with one cut-off for all, by window; ``within`` is the mean AUROC inside participants."""
    out = {}
    for size in sizes:
        one, two = (windows(r, size, typed_only) for r in (attended, idle))
        out[str(size)] = {}
        for k, direction in DIRECTION.items():
            a, b = ([np.concatenate([x[k][s] for s in np.flatnonzero(person == p)]) for p in range(person.max() + 1)] for x in (one, two))
            m = pair_matrix(a, b, direction)
            if not np.isfinite(m).any():
                continue
            draws = [pooled_auroc(m, w) if (np.outer(w, w) * np.isfinite(m)).any() else np.nan for w in counts]
            diagonal = np.diag(m)
            out[str(size)][k] = {**interval(pooled_auroc(m), draws), "within": float(np.nanmean(diagonal)) if np.isfinite(diagonal).any() else None,
                                 "participants": int(np.isfinite(diagonal).sum())}
    return out


def cut_offs(idle, size=TEST_WINDOW, alpha=ALPHA) -> dict:
    """For every measure, the value that a share ``alpha`` of the windows without attention pass."""
    found = windows(idle, size)
    return {k: float(np.quantile(np.concatenate(list(found[k])), 1 - alpha if direction > 0 else alpha)) for k, direction in DIRECTION.items()}


def running_tests(run, size, alpha=ALPHA) -> dict:
    """{test: (streams, windows)}: windows of successive attempts, typed or not, in which the running sum gets far enough."""
    cut = lambda bits: bits[:, :bits.shape[1] // size * size].reshape(len(bits), -1, size)  # noqa: E731
    bits = {"shared_bits_test": cut(run["shared"]), "hedged_test": hedged(cut(run["shared"]))}
    if "stepwise" in run:
        bits["stepwise_test"] = cut(run["stepwise"])
    return {name: letters_to_certify(b, alpha) > 0 for name, b in bits.items()}


def passing(run, cuts, person, size, counts, alpha=ALPHA) -> dict:
    """Share of windows that pass: with the cut-offs given, and by the tests on running sums, which need none."""
    found = windows(run, size)
    out = {k: over_people(by_person([np.mean(DIRECTION[k] * w > DIRECTION[k] * cut) if len(w) else np.nan for w in found[k]], person), counts)
           for k, cut in cuts.items()}
    out.update({name: over_people(by_person(passed.mean(1), person), counts) for name, passed in running_tests(run, size, alpha).items()})
    return out


def any_window(run, person, size, counts, alpha=ALPHA) -> dict:
    """Share of whole streams in which at least one of the successive windows passes."""
    return {name: over_people(by_person(passed.any(1).astype(float), person), counts) for name, passed in running_tests(run, size, alpha).items()}


def single_people(run, person, size, alpha=ALPHA) -> dict:
    """How participants differ: whose shared bits average below zero, and in whom fewer than half of the windows pass."""
    typed = run["typed"]
    bits = by_person(np.divide((run["shared"] * typed).sum(1), typed.sum(1), out=np.full(len(typed), np.nan), where=typed.any(1)), person)
    passed = by_person(running_tests(run, size, alpha)["shared_bits_test"].mean(1), person)
    return {"participants": len(bits), "shared_bits_below_zero": int((bits < 0).sum()), "under_half_of_windows_pass": int((passed < 0.5).sum()),
            "lowest_shared_bits": float(np.nanmin(bits)), "highest_shared_bits": float(np.nanmax(bits))}


def from_other_people(idle, attended, person, size, counts, alpha=ALPHA) -> dict:
    """Windows that pass when every participant is read with the cut-offs of all others; the tests on running sums need none."""
    people, rates = range(person.max() + 1), {}
    found = [windows(r, size) for r in (idle, attended)]
    for k, direction in DIRECTION.items():
        none, some = ([direction * np.concatenate([w[k][s] for s in np.flatnonzero(person == p)]) for p in people] for w in found)
        cut = [np.quantile(np.concatenate([x for j, x in enumerate(none) if j != p]), 1 - alpha) for p in people]
        rates[k] = [np.array([(x > c).mean() for x, c in zip(v, cut)]) for v in (none, some)]
    tests = [running_tests(r, size, alpha) for r in (idle, attended)]
    rates.update({k: [by_person(t[k].mean(1), person) for t in tests] for k in tests[0]})
    return {k: {"no_attention": over_people(none, counts), "attention": over_people(some, counts), "highest_person": float(none.max()),
                "people_above_10_percent": int((none > 0.1).sum())} for k, (none, some) in rates.items()}


def certificate(shared, typed, person, sizes, counts, alpha=ALPHA) -> dict:
    """Share of streams whose running sum of shared bits has reached log2(1 / alpha) within some numbers of attempts."""
    needed = letters_to_certify(shared, alpha)
    out = {"within": {str(n): over_people(by_person(((needed > 0) & (needed <= n)).astype(float), person), counts) for n in sizes}}
    middle = np.median(np.where(needed > 0, needed, np.inf))
    out["median_letters"] = float(middle) if np.isfinite(middle) else None
    return out


def flat_mean(streams, mode) -> dict:
    """Average evidence without attention, as a multiple of a flat posterior, over the 36 symbols."""
    q = 36 * streams.idle[mode][ALL].astype(float).mean((0, 1))
    return {"lowest": float(q.min()), "highest": float(q.max()), "letters": int(np.prod(streams.recorded.shape))}


def read(typed, given, person, counts, words, cuts) -> dict:
    """All readouts of one setting; ``typed`` holds its runs by the fraction of letters attended."""
    percent = lambda f: str(round(100 * f))  # noqa: E731
    sizes = {f: [w for w in WINDOWS if w <= r["shared"].shape[1]] for f, r in typed.items()}
    out = {"letters": {percent(f): r["shared"].shape[1] for f, r in typed.items()},
           "levels": {percent(f): level(r, person, counts, words) for f, r in typed.items()},
           "certificate": {percent(f): certificate(r["shared"], r["typed"], person, sizes[f], counts) for f, r in typed.items()},
           "hedged_certificate": {percent(f): certificate(hedged(r["shared"]), r["typed"], person, sizes[f], counts) for f, r in typed.items()},
           "windows_that_pass": {percent(f): passing(r, cuts, person, TEST_WINDOW, counts) for f, r in typed.items()},
           "streams_with_a_window_that_passes": {percent(f): any_window(r, person, TEST_WINDOW, counts) for f, r in typed.items()},
           "single_participants": {percent(f): single_people(r, person, TEST_WINDOW) for f, r in typed.items()},
           "auroc": {percent(f): separation(r, typed[0.0], person, sizes[f], counts) for f, r in typed.items() if f > 0}}
    if given.get("stop") is not None:
        out["stepwise_certificate"] = {percent(f): certificate(r["stepwise"], r["typed"], person, sizes[f], counts) for f, r in typed.items()}
        out["auroc_all_attempts"] = {percent(f): separation(r, typed[0.0], person, sizes[f], counts, typed_only=False) for f, r in typed.items() if f > 0}
    return out


def samples(run_none, run_all) -> list:
    """Typed text of streams near the median probability without attention, and of the same streams with attention."""
    out = []
    for further in range(min(SAMPLES, len(run_none["shared"]) // 2)):
        s = median_stream(run_none["text_probability"], further)
        out.append({"without_attention": readable(run_none["symbol"][s], run_none["typed"][s]),
                    "with_attention": readable(run_all["symbol"][s], run_all["typed"][s]), "wanted": "".join(SYMBOLS[i] for i in run_all["wanted"][s])})
    return out


def settings(neural_models, ngrams=True):
    """(name, decoder, language model, arguments of ``Streams.typed``, {fraction: letters}, streams per participant)."""
    every, ends = {f: LETTERS for f in FRACTIONS}, {0.0: LETTERS, 1.0: LETTERS}
    out = []
    if ngrams:
        out.append(("main", "swlda8", ORDER, {}, every, STREAMS))
        out += [(name, "swlda8", ORDER, dict(mode=mode), ends, STREAMS) for name, mode in (("late_flashes", "late"), ("rotated_scores", "rotated"))]
        out += [(f"sequences_{a}", "swlda8", ORDER, dict(amount=i), ends, STREAMS) for i, a in enumerate(AMOUNTS) if i != ALL]
        out += [("stopping", "swlda8", ORDER, dict(stop=STOP), ends, STREAMS)]
        out += [(f"decoder_{d}", d, ORDER, {}, ends, STREAMS) for d in DECODERS[1:]]
        out += [(f"ngram_{n}", "swlda8", n, {}, ends, STREAMS) for n in range(1, ORDER)]
    mixed = {f: LETTERS if f in ends else MIXED_LETTERS for f in FRACTIONS}
    return out + [(m, "swlda8", m, {}, mixed, STREAMS_NEURAL.get(m, 1)) for m in neural_models]


def with_other_texts(streams, language, exponent, table, counts, words, cuts) -> dict:
    """The main speller when every letter is attended but the text is not an everyday message."""
    out = {}
    for kind in OTHER_TEXTS:
        run = streams.typed(language, exponent, 1.0, wanted=other_text(kind, table, streams.wanted.shape))
        out[kind] = {"levels": level(run, streams.person, counts, words), "windows_that_pass": passing(run, cuts, streams.person, TEST_WINDOW, counts),
                     "certificate": certificate(run["shared"], run["typed"], streams.person, WINDOWS, counts),
                     "hedged_certificate": certificate(hedged(run["shared"]), run["typed"], streams.person, WINDOWS, counts)}
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--replicates", type=int, default=N_BOOTSTRAP)
    parser.add_argument("--neural", nargs="*", default=[], help="neural language models to read besides the n-grams")
    parser.add_argument("--host", help="machine that answers texts not yet in output/neural_texts")
    parser.add_argument("--python", default="python3", help="python on that machine")
    parser.add_argument("--device", default="cuda", choices=("cuda", "mps"))
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--ask-only", action="store_true", help="store the neural models' answers and stop")
    parser.add_argument("--output", type=Path, default=PROJECT / "output" / NAME)
    parser.add_argument("--allow-unpinned", action="store_true")
    args = parser.parse_args(argv)
    started, pinned = time.time(), require_pinned_environment(allow=args.allow_unpinned)
    table = selections("swlda8")
    groups, targets = table[CLUSTER].to_numpy(), target_indices(table)
    common = Counter(normalize_corpus(load_brown_corpus()).split(" "))
    words = {w for w, n in common.items() if n >= 5}
    neural = NeuralLanguage(args.neural, args.host, args.python, device=args.device, batch=args.batch, chunk=8 * args.batch) if args.neural else None
    ngram, made, results, texts, flat, cuts, others = NgramLanguage(models=range(1, ORDER + 1)), {}, {}, {}, {}, {}, {}
    for name, decoder, model, given, letters, per_person in settings(args.neural, not args.ask_only):
        if (decoder, per_person) not in made:
            made.clear()  # one decoder's evidence at a time
            full = (decoder, per_person) == ("swlda8", STREAMS)
            made[decoder, per_person] = Streams(table, decoder, per_person, ("nontarget", "late", "rotated") if full else ("nontarget",), steps=full)
        streams = made[decoder, per_person]
        if isinstance(model, int):
            prior = {c: ngram.prior(c, model) for c in table["context_prefix"].unique()}
            language, rows = ngram.contexts(model), np.stack([prior[c] for c in table["context_prefix"]])
        else:
            language, rows = neural.contexts(model), neural._priors[model][table["context_prefix"].map(neural._index).to_numpy(int)]
        exponent = 1 / held_out_temperature(rows, targets, groups)[streams.first]
        typed = {}
        for f, n in letters.items():
            typed[f] = streams.typed(language, exponent, f, letters=n, **given)
            if neural and not isinstance(model, int):
                neural.save()
                print(f"    {model} at {f:.0%}: typed, {time.time() - started:.0f} s", flush=True)
        if args.ask_only:
            continue
        n = len(streams.people)
        rng = np.random.default_rng(SEED)
        counts = np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(args.replicates)])
        if name == "main":
            cuts = cut_offs(typed[0.0])
            others = {"cut_offs_from_other_people": from_other_people(typed[0.0], typed[1.0], streams.person, TEST_WINDOW, counts),
                      "other_texts": with_other_texts(streams, language, exponent, table, counts, words, cuts)}
        results[name] = {"decoder": decoder, "language_model": f"ngram{model}_kn" if isinstance(model, int) else model, "participants": n,
                         "participants_left_out": streams.left_out, "streams": len(streams.person), **read(typed, given, streams.person, counts, words, cuts)}
        if name == "main" or name in args.neural:
            texts[name] = samples(typed[0.0], typed[1.0])
        flat.setdefault(f"{decoder}|{given.get('mode', 'nontarget')}", flat_mean(streams, given.get("mode", "nontarget")))  # the first is the longest
        print(f"  {name}: read, {time.time() - started:.0f} s", flush=True)
    if neural:
        neural.close()
    if args.ask_only:
        return 0
    digest = {"description": __doc__, "letters": LETTERS, "fractions": FRACTIONS, "windows": WINDOWS, "test_window": TEST_WINDOW, "stop": STOP, "alpha": ALPHA,
              "bits_to_certify": float(-np.log2(ALPHA)), "direction": DIRECTION, "cut_offs": cuts, "mean_evidence_without_attention": flat,
              "results": results, "samples": texts, **others,
              "replicates": args.replicates, "seed": SEED, "pinned_environment": pinned, **code_provenance(), "environment": environment()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(_json_safe(digest), indent=1, sort_keys=True) + "\n")
    if args.output == PROJECT / "output" / NAME:
        shutil.copyfile(args.output, PROJECT / "results" / "digests" / NAME)
    print(f"wrote {args.output} in {time.time() - started:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
