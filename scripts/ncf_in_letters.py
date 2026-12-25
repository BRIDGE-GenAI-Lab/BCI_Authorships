"""NCF in bits and in letters (Proposition 5, Note S1.47): what is read without targets, against what ablation counts with them.

All numbers come from one formula (``authorship.two_units.parts``). The output, the EEG alone and the language model alone are scored, in bits or in letters;
what the output gains over the language model alone is the neural part, what it gains over the EEG alone is the model's part. Every symbol
counts by its chance of being the target. Four kinds of chances are put in:

  output        the posterior that the speller acts on; in bits this is pooled NCF;
  forecast      the chances of the forecast (``authorship.audit``, finer EEG calibration); in letters, the model's part is the forecast of corrected minus
                overturned letters, and the neural part is the same forecast with the language model's own choice in place of the EEG's;
  speller_eeg   as ``forecast``, with the EEG calibrated as the speller has it;
  known         the targets; this is ablation, the count with which the other three are compared.

Settings, all at full weight of the language model and with everything calibrated in the other split of the participants:

  right_context, wrong_context      copy-spelling, 720 spellers in each split, with the recorded text or with the text of another trial (20 exchanges, averaged);
  everyday, names, random, digits   typed text with the errors left in, 90 spellers in each split (n-grams of orders 3 to 5).

The trusts of the forecast are found without targets: here for copy-spelling as in ``audit_archive.py``, for typed text they are those that ``audit_typed.py``
stored. The model's part in letters has to agree with the forecasts that these two scripts report.

``one_speller`` is the speller of ``hidden_message.py`` (SWLDA, all flashes, 5-gram, all participants, calibrated as there: the EEG with temperatures from the
other folds of all participants, the 5-gram with the average over the folds). The finer EEG calibration of the forecast comes from the other split. Its
intervals resample participants 2,000 times and find the trusts again in every draw; ``by_split`` gives each split alone, because the form of the forecast
was worked out on spellers of split B, this one among them. Averages over spellers have no intervals here; those of the model's part in letters are in
``audit_archive`` and ``audit_typed``.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
for entry in (PROJECT, PROJECT / "scripts"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from audit_archive import eeg_of, mass_of, net_losses, recordings, temperatures  # noqa: E402
from audit_typed import GROUPS, finer_eeg, language_of  # noqa: E402
from authorship.audit import GRID, Listener, powered, trusted  # noqa: E402
from authorship.audit_text import RECOVERY, Readers, fitted, letters_of, order_of, tables  # noqa: E402
from authorship.calibration import fit_temperature  # noqa: E402
from authorship.free_text import type_messages  # noqa: E402
from authorship.information_share import FLOOR  # noqa: E402
from authorship.message_cells import exchange, stored_cells  # noqa: E402
from authorship.ngram_language import NgramLanguage  # noqa: E402
from authorship.provenance import code_provenance, environment, require_pinned_environment  # noqa: E402
from authorship.speller_systems import (AMOUNTS, DECODERS, INTERMEDIATE, halves, interval, neural_posteriors, person_means, product,  # noqa: E402
                                        scaled, selections, swapped_contexts, target_indices)
from authorship.two_units import in_bits, in_letters, ncf, parts  # noqa: E402
from hidden_message import ORDER, PASSES, recorded, study_temperatures  # noqa: E402
from information_account import DRAWS, rank_correlation  # noqa: E402
from phantom_audit import _json_safe  # noqa: E402
from run_stats import CLUSTER, N_BOOTSTRAP, SEED  # noqa: E402

NAME = "ncf_in_letters_digest.json"
UNITS, CHANCES, PARTS = ("bits", "letters"), ("output", "forecast", "speller_eeg", "known"), ("neural", "model")
KNOWN = CHANCES.index("known")
READINGS = tuple(f"{unit}_{chance}" for unit in UNITS for chance in CHANCES[:KNOWN])
COPY, TYPED = ("right_context", "wrong_context"), ("everyday", "names", "random", "digits")
OTHER = {"A": "B", "B": "A"}
NAMED = ("swlda8", AMOUNTS[-1])


def trusted_prior(log_prior, trust: int):
    """The prior under one trust of ``GRID``: sharpened or flattened, and mixed with a flat one; ``log_prior`` [..., symbols] in base 2."""
    exponent, share = GRID[trust]
    logs = exponent * log_prior
    raised = np.exp2(logs - logs.max(-1, keepdims=True))
    return share * raised / raised.sum(-1, keepdims=True) + (1 - share) / raised.shape[-1]


def chances_in_text(neural, log_prior, output, order, fit):
    """Chance of every symbol to be the target, [letters, symbols], in typed text read under two trusts and a recovery, ``fit``: the chances g of
    ``authorship.audit_text``, for all symbols instead of the two that it needs."""
    right, wrong = (neural * trusted_prior(log_prior, x) for x in fit[:2])
    out, chance = np.empty_like(right), np.ones(order.blocks[0][1])  # chance that the text before the letter is right
    for start, stop in order.blocks:
        k = order.letters[start:stop]
        c = chance[:stop - start, None]
        after_right, after_wrong = c * right[k], (1 - c) * wrong[k]
        whole = (after_right + after_wrong).sum(1)
        out[k] = (after_right + after_wrong) / whole[:, None]
        at = np.arange(len(k)), output[k]
        chance = (after_right[at] + RECOVERY[fit[2]] * after_wrong[at]) / whole
    return out


def scores(neural, log_prior):
    """The fused posterior and, for each unit, the scores of the output, of the EEG alone and of the language model alone. ``log_prior`` holds base-2
    logarithms of probabilities; the bits of the output come from them, so that no small probability is cut off."""
    prior = np.exp2(log_prior)
    mass = (neural * prior).sum(-1, keepdims=True)
    fused, log_neural = neural * prior / mass, in_bits(neural)
    return fused, {"bits": (log_neural + log_prior - np.log2(mass), log_neural, log_prior), "letters": (in_letters(log_neural + log_prior), in_letters(neural), in_letters(log_prior))}


def contributions(neural, log_prior, forecast, speller_eeg, targets):
    """Neural and model part of every letter in both units under all chances, [UNITS, CHANCES, PARTS, letters]."""
    fused, of = scores(neural, log_prior)
    chances = np.stack([fused, forecast, speller_eeg, np.eye(fused.shape[-1])[targets]])
    return np.stack([np.stack(parts(chances, *of[unit]), 1) for unit in UNITS])


def normal(logs):
    logs = logs - logs.max(-1, keepdims=True)
    return logs - np.log2(np.exp2(logs).sum(-1, keepdims=True))


def in_copy_spelling(half: str) -> dict:
    """{setting: [UNITS, CHANCES, PARTS, spellers]} of the 720 spellers of one split, means over its participants."""
    table, raw, priors, index = recordings()
    warm, exchanged = temperatures(table, raw, priors, index, OTHER[half]), swapped_contexts(index, DRAWS, len(table))
    out = {}
    for name, contexts, kept in (("right_context", table["context_prefix"].map(index).to_numpy(int)[:, None], None), ("wrong_context", exchanged, (exchanged >= 0).all(1))):
        eeg = eeg_of(table, raw, warm, half, kept)
        contexts, people = contexts[eeg.rows], eeg.mean.sum(1) > 0
        weight, versions = eeg.mean[people].mean(0), (eeg.finer, eeg.q)
        out[name] = np.zeros((len(UNITS), len(CHANCES), len(PARTS), len(eeg.spellers), len(priors)))
        for m, (model, rows) in enumerate(priors.items()):
            logs = [np.log2(np.maximum(scaled(rows[c], warm["model"][model]), FLOOR)) for c in contexts.T]
            bits = np.zeros((2, len(eeg.spellers), len(GRID)))
            for one in logs:
                raised = powered(one)
                for v, q in enumerate(versions):
                    bits[v, :, 1:] += np.einsum("l,lqt->qt", weight, np.log2(one.shape[1] * mass_of(raised, q)))
            trusts = trusted(bits / len(logs))
            for one in logs:
                under = {t: trusted_prior(one, t) for t in np.unique(trusts)}
                for s, q in enumerate(eeg.q):
                    chances = [version[s] * under[trusts[v, s]] for v, version in enumerate(versions)]
                    out[name][..., s, m] += contributions(q, one, *(g / g.sum(1, keepdims=True) for g in chances), eeg.targets) @ weight / len(logs)
        out[name] = out[name].reshape(*out[name].shape[:3], -1)
    return out


def in_typed_text(job) -> dict:
    """{text: [UNITS, CHANCES, PARTS, spellers]} for the 15 spellers of one decoder in one split."""
    decoder, half = job
    table, language = selections("swlda8"), language_of("ngram")
    member, people, targets = halves(table), table[CLUSTER].to_numpy(), target_indices(table)
    fit_on, names = member == OTHER[half], set(people[member == half])
    raw = neural_posteriors(decoder)
    q = np.stack([scaled(rows, fit_temperature(rows[fit_on], targets[fit_on])) for rows in raw])
    fine = np.stack([finer_eeg(rows, a, fit_on, targets)[0] for rows, a in zip(raw, AMOUNTS)])
    stored, first, out = np.load(INTERMEDIATE / f"audit_typed_ngram_{OTHER[half]}.npz"), DECODERS.index(decoder) * len(AMOUNTS) * len(language.models), {}
    for kind in TYPED:
        cells = stored_cells(kind, GROUPS["ngram"][3], table).of(names)
        neural, finer = (exchange(x[:, cells.rows], cells.row_targets, cells.targets) for x in (q, fine))
        fits, found = [stored[f"apply|{kind}|follows_fit{label}"][:, -1, 0].astype(int) for label in ("", "_speller_eeg")], []
        order, weight = order_of(cells.messages), person_means(cells.people)[1].mean(0)
        for name in language.models:
            logs, output = typed(neural, cells, language.contexts(name), language.temperature(name, table, np.flatnonzero(fit_on)))
            for a in range(len(AMOUNTS)):
                chances = [chances_in_text(x[a], logs[a], output[a], order, fit[first + len(found)]) for x, fit in zip((finer, neural), fits)]
                found.append(contributions(neural[a], logs[a], *chances, cells.targets) @ weight)
        out[kind] = np.stack(found, -1)
    return out


def typed(neural, cells, language, temperature):
    """(base-2 logarithms of the priors [spellers, letters, symbols], output [spellers, letters]) of messages typed letter by letter, errors left in."""
    heard, logs, output = Listener(language), np.empty(neural.shape), np.empty(neural.shape[:2], int)

    def hear(rows, values, emitted):
        logs[:, rows], output[:, rows] = heard.rows[:, 0], emitted[:, 0]
    type_messages(neural, cells.targets, cells.messages, cells.person_code, np.ones((1, neural.shape[1]), bool), heard, np.array([1 / temperature]), per_letter=hear)
    return normal(logs / temperature), output


def told(sums, people) -> dict:
    """Averages over participants with their intervals; ``people`` [draws] counts them. A draw without any of a split's participants is left out."""
    mean, out = sums[people > 0] / people[people > 0, None, None, None], {unit: {} for unit in UNITS}
    for (u, unit), (c, chance) in ((a, b) for a in enumerate(UNITS) for b in enumerate(CHANCES)):
        neural_part, model_part = mean[:, u, c].T
        fraction = 1 - ncf(neural_part, model_part)
        out[unit][chance] = {k: interval(x[0], x[1:]) for k, x in (("neural", neural_part), ("model", model_part), ("fraction", fraction))}
    return out


def named_speller(job) -> dict:
    """One text typed with the speller of ``hidden_message``, the forecast in each split with the finer EEG calibration of the other: {unit: {chance: {part,
    fraction: value with interval}}} over all participants, and the same for the participants of each split under ``by_split``."""
    kind, replicates = job
    table, calibrated = recorded(NAMED[0])
    member, targets, raw = halves(table), target_indices(table), neural_posteriors(NAMED[0], AMOUNTS[-1:])[0]
    language, (_, temperature), cells = NgramLanguage(), study_temperatures(), stored_cells(kind, PASSES, table)
    everybody = np.unique(cells.people)
    draws = np.random.default_rng(SEED).integers(0, len(everybody), (replicates, len(everybody)))
    weights = np.vstack([np.ones(len(everybody)), [np.bincount(d, minlength=len(everybody)) for d in draws]])  # the first is everybody
    trusts, sums, people = {}, {}, {}
    for half in "AB":
        of = cells.of(set(table[CLUSTER][member == half]))
        names, code = np.unique(of.people, return_inverse=True)
        fine = finer_eeg(raw, NAMED[1], member == OTHER[half], targets)[0]
        neural, finer = (exchange(x[of.rows], of.row_targets, of.targets) for x in (calibrated, fine))
        (logs,), (output,) = typed(neural[None], of, language.contexts(ORDER), temperature)
        order, mean, use = order_of(of.messages), person_means(of.people)[1], weights[:, np.searchsorted(everybody, names)]
        in_order = Readers.averaging(np.ones((1, len(code)), bool), code, order.letters, len(names))
        fits = [fitted(tables(letters_of(x, powered(logs), output, neural.argmax(1)), x.shape[1], order), in_order, use)[0] for x in (finer, neural)]
        values = np.empty((len(weights), len(UNITS), len(CHANCES), len(PARTS)))
        for chosen in np.unique(np.hstack(fits), axis=0):
            mine = (np.hstack(fits) == chosen).all(1)
            chances = [chances_in_text(x, logs, output, order, fit) for x, fit in zip((finer, neural), (chosen[:3], chosen[3:]))]
            values[mine] = np.einsum("dp,ucap->duca", use[mine], product(contributions(neural, logs, *chances, of.targets), mean.T))
        sums[half], people[half] = values, use.sum(1)
        trusts[half] = {label: fit[0].tolist() for label, fit in zip(CHANCES[1:3], fits)}
    return {**told(sums["A"] + sums["B"], weights.sum(1)), "participants": len(everybody), "letters_typed": len(cells.targets), "trusts": trusts,
            "by_split": {h: {**told(sums[h], people[h]), "participants": int(people[h][0])} for h in "AB"}}


def compared(read, known) -> dict:
    """What a reading [PARTS, spellers] says against the count, in the unit of both; the fraction is the language model's."""
    off, fraction = read - known, np.abs(ncf(*read) - ncf(*known))
    return {**{f"{part}_part": {"mean_error": float(np.abs(off[i]).mean()), "mean_difference": float(off[i].mean()), "largest_error": float(np.abs(off[i]).max()),
                                "rank": rank_correlation(read[i], known[i])} for i, part in enumerate(PARTS)},
            "fraction": {"median_error": float(np.nanmedian(fraction)), "mean_error": float(np.nanmean(fraction))}}


def spread(x) -> dict:
    return {"median": float(np.median(x)), "lowest": float(np.min(x)), "highest": float(np.max(x))}


def summary(found: dict, stored) -> dict:
    """One setting: ``found`` {split read: [UNITS, CHANCES, PARTS, spellers]}, ``stored`` the forecast of corrected minus overturned letters, split B first."""
    both = np.concatenate([found["B"], found["A"]], -1)
    model, forecast = PARTS.index("model"), both[UNITS.index("letters"), CHANCES.index("forecast"), PARTS.index("model")]
    places = [(f"{unit}_{chance}", u, c) for u, unit in enumerate(UNITS) for c, chance in enumerate(CHANCES[:KNOWN])]
    return {"spellers": found["A"].shape[-1], "largest_difference_from_the_stored_forecast": float(np.abs(forecast - stored).max()),
            "read_in": {h: {r: compared(x[u, c], x[u, KNOWN]) for r, u, c in places} for h, x in sorted(found.items())},
            "counted": {h: {unit: {**{f"{part}_part": spread(x[u, KNOWN, i]) for i, part in enumerate(PARTS)}, "fraction": spread(1 - ncf(*x[u, KNOWN]))} for u, unit in enumerate(UNITS)}
                        for h, x in sorted(found.items())},
            "took_away": {r: net_losses(*(np.where(np.abs(x) < 1e-12, 0.0, x) for x in (both[u, c, model], both[u, KNOWN, model]))) for r, u, c in places}}


def units_agree(found: dict) -> dict:
    """Do both units put the spellers in the same order? Fraction of the language model, counted by ablation and read without targets."""
    out = {}
    for h, x in sorted(found.items()):
        fraction = {(unit, chance): 1 - ncf(*x[UNITS.index(unit), CHANCES.index(chance)]) for unit in UNITS for chance in CHANCES}
        out[h] = {"rank_by_ablation": rank_correlation(fraction["bits", "known"], fraction["letters", "known"]),
                  "rank_as_read": rank_correlation(fraction["bits", "output"], fraction["letters", "forecast"]),
                  "as_read": {"bits": spread(fraction["bits", "output"]), "letters": spread(fraction["letters", "forecast"])}}
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--replicates", type=int, default=N_BOOTSTRAP)
    parser.add_argument("--output", type=Path, default=PROJECT / "output" / NAME)
    parser.add_argument("--allow-unpinned", action="store_true")
    args = parser.parse_args(argv)
    started, pinned, provenance = time.time(), require_pinned_environment(allow=args.allow_unpinned), code_provenance()
    jobs = [(d, h) for h in "AB" for d in DECODERS]
    with ProcessPoolExecutor(2) as pool:
        copied = dict(zip("AB", pool.map(in_copy_spelling, "AB")))
        print(f"copy-spelling read, {time.time() - started:.0f} s", flush=True)
        text = dict(zip(jobs, pool.map(in_typed_text, jobs)))
        print(f"typed text read, {time.time() - started:.0f} s", flush=True)
        one = dict(zip(TYPED, pool.map(named_speller, [(kind, args.replicates) for kind in TYPED])))
    found = {**{s: {h: copied[h][s] for h in "AB"} for s in COPY}, **{k: {h: np.concatenate([text[d, h][k] for d in DECODERS], -1) for h in "AB"} for k in TYPED}}
    archive = json.loads((PROJECT / "results" / "digests" / "audit_archive_digest.json").read_text())["points"]
    stored = {s: np.array(archive[s]["net"]["forecast"]) for s in COPY}
    for kind in TYPED:
        follows = [np.load(INTERMEDIATE / f"audit_typed_ngram_{h}.npz")[f"apply|{kind}|follows"][:, -1, 0, 0].astype(float) for h in "AB"]
        stored[kind] = np.concatenate([x[:, 0] - x[:, 1] for x in follows])
    digest = {"description": __doc__, "units": UNITS, "chances": CHANCES, "settings": {s: summary(x, stored[s]) for s, x in found.items()}, "units_agree": units_agree(found["right_context"]),
              "one_speller": one, "exchanges": DRAWS, "replicates": args.replicates, "seed": SEED, "pinned_environment": pinned, **provenance, "environment": environment()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(_json_safe(digest), indent=1, sort_keys=True) + "\n")
    if args.output == PROJECT / "output" / NAME:
        shutil.copyfile(args.output, PROJECT / "results" / "digests" / NAME)
    print(f"wrote {args.output} in {time.time() - started:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
