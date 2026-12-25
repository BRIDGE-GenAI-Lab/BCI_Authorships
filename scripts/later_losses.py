"""Which spellers lose the most letters once the language model reads the wrong context, and which measure tells so beforehand?

``information_account.py`` (question 2) turns each measure into the size of that loss with a curve learned from known losses. Here nothing
is learned: every measure is read as it stands, from the correct context and without targets, and the 720 spellers of a split are ranked by it.
The loss is the share of letters that the EEG alone had right and that the output misses when the language model reads the context of
another trial (20 exchanges, averaged). Spellers, calibration, contexts and letters are those of ``information_account.read_half``.

Losses are counted in five ways:
  per_letter           as a share of all letters that have another context to draw;
  per_correct_choice   as a share of those among them that the EEG alone had right, since a speller with weak EEG has less to lose;
  equal_accuracy       per letter, but ranked only among spellers whose output is about equally often right (at most one point apart,
                       at least ten spellers, ``source_ledger.accuracy_bands``): median over these bands;
  newly_lost           per letter, without the letters that the output already missed with the correct context;
  output_lost          per letter, all letters that the output had right with the correct context, whether the EEG alone had them right or not.

Measures: NCF (the unique-model fraction, 1 minus pooled NCF), disagreement, neural confidence, posterior entropy, unique model bits;
the last three needing more: a regression on disagreement, confidence and entropy learned from the known losses of the other split,
and the accuracy of the output and of the EEG alone, which need known targets. Confidence and accuracies are read with
the sign reversed, so that a higher value goes with more loss. A measure that does not vary inside a band ranks nothing there: 0.

Intervals: 2,000 draws of the participants of the split read (and, for the regression, of the split it was learned in); temperatures kept.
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

from authorship.information_share import summed_share  # noqa: E402
from authorship.provenance import code_provenance, environment, require_pinned_environment  # noqa: E402
from authorship.speller_systems import (AMOUNTS, DECODERS, halves, held_out_temperature, interval, neural_posteriors, person_means, product,  # noqa: E402
                                        scaled, selections, stored_priors, swapped_contexts, target_indices)
from information_account import COLUMNS, DRAWS, NAMED, averaged, rank_correlation, read_half, squares, together  # noqa: E402
from phantom_audit import _json_safe  # noqa: E402
from run_stats import CLUSTER, N_BOOTSTRAP, SEED  # noqa: E402
from source_ledger import BAND, FEWEST  # noqa: E402

NAME = "later_losses_digest.json"
KEPT = ("neural_bits", "prior_bits", "changed", "neural_top", "fused_entropy", "correct", "neural_correct", "overturned")
EXTRA = ("eeg_right_there", "newly_lost", "output_lost")  # the EEG's own choice was right; two further losses; on the letters with another context to draw
LOST = {"per_letter": lambda m: m["overturned"], "per_correct_choice": lambda m: m["overturned"] / m["eeg_right_there"],
        "newly_lost": lambda m: m["newly_lost"], "output_lost": lambda m: m["output_lost"]}
ALONE = {
    "ncf": lambda m: summed_share(m["prior_bits"], m["neural_bits"]),
    "disagreement": lambda m: m["changed"],
    "neural_confidence": lambda m: -m["neural_top"],
    "posterior_entropy": lambda m: m["fused_entropy"],
    "model_bits": lambda m: m["prior_bits"],
    "accuracy": lambda m: -m["correct"],
    "eeg_accuracy": lambda m: -m["neural_correct"],
}
MEASURES = ("ncf", "disagreement", "neural_confidence", "posterior_entropy", "three_measures", "model_bits", "accuracy", "eeg_accuracy")


def band_ranks(accuracy, values, lost, width: float = BAND, fewest: int = FEWEST) -> np.ndarray:
    """Rank correlation of every measure (rows of ``values``) with ``lost`` inside every band of about equal accuracy, [measures, bands].

    Bands are those of ``source_ledger.accuracy_bands``: from each speller up to ``width`` more accurate. Inside a band, twice the
    rank of a speller less the size of the band and 1 is the sum of the signs of its differences from the others, so
    all bands are ranked at once."""
    order = np.argsort(accuracy, kind="stable")
    a, values, lost = np.asarray(accuracy)[order], np.asarray(values, float)[:, order], np.asarray(lost, float)[order]
    n = len(a)
    ends = np.searchsorted(a, a + width, "right")
    ends = np.array([next(e for e in range(end, i, -1) if a[e - 1] - a[i] <= width) for i, end in enumerate(ends)])  # rounding of a + width
    inside = (np.arange(n) >= np.arange(n)[:, None]) & (np.arange(n) < ends[:, None])
    inside = inside[ends - np.arange(n) >= fewest].astype(np.float32)

    def ranked(x):
        with np.errstate(all="ignore"):  # the Accelerate library raises false warnings here (``speller_systems.product``)
            return ((inside @ np.sign(x - x[:, None]).astype(np.float32)) * inside).astype(float)
    of_loss = ranked(lost)
    size_of_loss, out = (of_loss ** 2).sum(1), np.zeros((len(values), len(inside)))
    for row, x in zip(out, values):
        of_x = ranked(x)
        size = np.sqrt((of_x ** 2).sum(1) * size_of_loss)
        row[size > 0] = (of_x * of_loss).sum(1)[size > 0] / size[size > 0]
    return out


def letters_lost(neural, prior, others, targets) -> np.ndarray:
    """Share of the exchanges in which the output misses a letter, the language model reading another trial's context (``others`` [exchanges, letters,
    symbols]), [3, letters]: for letters that the EEG alone had right; for those among them that the output had right with the correct context
    (``prior``); for all that the output had right. A letter that does not count has 0."""
    eeg, before = neural.argmax(1) == targets, (neural * prior).argmax(1) == targets
    missed = ((neural[None] * others).argmax(2) != targets).mean(0)
    return np.stack([eeg * missed, (eeg & before) * missed, before * missed])


def losses(posteriors, priors, index, table, rows, mean) -> tuple:
    """(names, participant means [speller, 3 ways to count, participant]) of ``letters_lost``, calibrated as in ``information_account.read_half``."""
    groups, targets = table[CLUSTER].to_numpy()[rows], target_indices(table)[rows]
    context, swapped = table["context_prefix"].map(index).to_numpy(int)[rows], np.maximum(swapped_contexts(index, DRAWS, len(table))[rows], 0)
    language, names, out = {}, [], []
    for name, prior in priors.items():
        t = held_out_temperature(prior[context], targets, groups)
        language[name] = scaled(prior[context], t), np.stack([scaled(prior[of], t) for of in swapped.T])
    for (decoder, amount), everyone in posteriors.items():
        neural = scaled(everyone[rows], held_out_temperature(everyone[rows], targets, groups))
        for name, (prior, others) in language.items():
            names.append((decoder, amount, name))
            out.append(product(letters_lost(neural, prior, others, targets), mean.T))
    return names, np.array(out)


def read_split(half: str) -> dict:
    """Participant means [speller, participant, ``KEPT`` and ``EXTRA``] of one split."""
    table = selections("swlda8")
    member, targets = halves(table), target_indices(table)
    priors, index = stored_priors()
    posteriors = {(d, a): rows for d in DECODERS for a, rows in zip(AMOUNTS, neural_posteriors(d))}
    read = read_half(posteriors, priors, index, table, half, member)
    rows = np.flatnonzero(member == half)
    drawable = (swapped_contexts(index, DRAWS, len(table))[rows] >= 0).all(1)
    _, mean = person_means(table[CLUSTER].to_numpy()[rows], drawable)
    right = {key: product((x[rows].argmax(1) == targets[rows]).astype(float), np.nan_to_num(mean).T) for key, x in posteriors.items()}
    names, lost = losses(posteriors, priors, index, table, rows, np.nan_to_num(mean))
    again, newly, output = np.moveaxis(lost, 1, 0)
    there = np.stack([[right[decoder, amount] for decoder, amount, _ in read["names"]], newly, output], 2)
    some, stored = np.isfinite(mean).all(1), read["values"][:, :, COLUMNS.index("overturned")]
    if names != read["names"] or not np.allclose(again[:, some], stored[:, some], atol=1e-12):
        raise ValueError("these are not the losses of information_account.py")
    there[:, ~some] = np.nan
    values = np.concatenate([read["values"][:, :, [COLUMNS.index(c) for c in KEPT]], there], 2)
    return {"values": values, "names": [tuple(map(str, n)) for n in read["names"]], "people": len(read["people"]), "letters": read["letters"], "drawable": read["drawable"]}


def ranks(m: dict, other: dict, neural: np.ndarray) -> dict:
    """{(group, count, measure): rank correlation} of one split; ``other`` holds the averages of the split in which the regression is learned."""
    alone, out = {k: f(m) for k, f in ALONE.items()}, {}
    predicted = {count: squares(together(other, NAMED), lost(other), together(m, NAMED)) for count, lost in LOST.items()}
    for group, use in (("all_models", np.ones(len(neural), bool)), ("neural_models", neural)):
        for count, lost in LOST.items():
            for k in MEASURES:
                x = predicted[count] if k == "three_measures" else alone[k]
                out[group, count, k] = rank_correlation(x[use], lost(m)[use])
        of = band_ranks(m["correct"][use], np.stack([(predicted["per_letter"] if k == "three_measures" else alone[k])[use] for k in MEASURES]), LOST["per_letter"](m)[use])
        out.update({(group, "equal_accuracy", k): float(np.median(x)) for k, x in zip(MEASURES, of)})
        out[group, "equal_accuracy", "bands"] = of.shape[1]
    return out


def split_read(job) -> dict:
    """The ranks of one split with their intervals; runs in a process of its own."""
    read, other, replicates = job
    neural = np.array([not n[2].startswith("ngram") for n in read["names"]])
    columns = (*KEPT, *EXTRA)
    if read["names"] != other["names"]:
        raise ValueError("the two splits hold different spellers")
    point = ranks(averaged(read["values"], columns=columns), averaged(other["values"], columns=columns), neural)
    rng, drawn = np.random.default_rng(SEED), []
    for _ in range(replicates):
        a, b = (averaged(r["values"], np.bincount(rng.integers(0, r["people"], r["people"]), minlength=r["people"]).astype(float), columns) for r in (read, other))
        drawn.append(ranks(a, b, neural))
    out = {}
    for group, count, measure in point:
        block = out.setdefault(group, {}).setdefault(count, {})
        if measure == "bands":
            block["bands"] = point[group, count, measure]
            continue
        value, ncf = (np.array([d[group, count, k] for d in drawn]) for k in (measure, "ncf"))
        block[measure] = {"rank": interval(point[group, count, measure], value)}
        if measure != "ncf":
            block[measure]["ncf_minus"] = interval(point[group, count, "ncf"] - point[group, count, measure], ncf - value)
    m = averaged(read["values"], columns=columns)
    out["lost"] = {k: {"mean": float(f(m).mean()), "largest": float(f(m).max())} for k, f in LOST.items()}
    return {**out, "neural_spellers": int(neural.sum())}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--replicates", type=int, default=N_BOOTSTRAP)
    parser.add_argument("--output", type=Path, default=PROJECT / "output" / NAME)
    parser.add_argument("--allow-unpinned", action="store_true")
    args = parser.parse_args(argv)
    started, pinned = time.time(), require_pinned_environment(allow=args.allow_unpinned)
    provenance = code_provenance()
    with ProcessPoolExecutor(2) as pool:
        read = dict(zip("AB", pool.map(read_split, "AB")))
        print(f"read both splits, {time.time() - started:.0f} s", flush=True)
        found = dict(zip("AB", pool.map(split_read, [(read[h], read[o], args.replicates) for h, o in ("AB", "BA")])))
    neural = {f.pop("neural_spellers") for f in found.values()}
    digest = {"description": __doc__, "read_in": found, "spellers": len(read["A"]["names"]), "neural_spellers": neural.pop(),
              "participants": {h: r["people"] for h, r in read.items()}, "letters": {h: r["letters"] for h, r in read.items()},
              "letters_with_another_context": {h: r["drawable"] for h, r in read.items()}, "band": BAND, "fewest_in_a_band": FEWEST,
              "exchanges": DRAWS, "replicates": args.replicates, "seed": SEED, "pinned_environment": pinned, **provenance, "environment": environment()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(_json_safe(digest), indent=1, sort_keys=True) + "\n")
    if args.output.name == NAME and args.output.parent == PROJECT / "output":
        shutil.copyfile(args.output, PROJECT / "results" / "digests" / NAME)
    print(f"wrote {args.output} in {time.time() - started:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
