"""When only one source changes, which line of the ledger moves?

Four contrasts inside the recorded selections, read with SWLDA and two language models at held-out temperatures.

* ``position_in_word``: letters 1 to 6 of the six-letter words. The words and the recordings are the same at every
  position on average; the context, and so what the language model knows, grows.
* ``amount_of_eeg``: the same selections after 1, 2, 3, 5 or all stimulation sequences. Only the EEG changes.
* ``electrodes``: dry against wet electrodes in the study that used both, within participants. Mainly the EEG changes; the
  words of the two conditions differ too, and dry selections had more flashes (``recorded``).
  ``electrodes_own_temperature`` repeats it with the neural temperature fitted for each electrode type.
* ``digits``: strings of six digits against six-letter words in the study that used both, within participants. The 5-gram
  expects words and fits the digits badly; the reference model does not.

Every line is read without the target (``authorship.ledger.ledger``) and with it (``ablation``), beside measures of one
output: neural confidence, fused confidence, entropy of the fused posterior and disagreement. The change is the last level
minus the first, over the participants who have every level; ``same_way`` counts the participants whose own change has the
sign of the average. Intervals resample these participants.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
for entry in (PROJECT, PROJECT / "scripts"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from authorship.information_share import entropy_bits, fuse, summed_share  # noqa: E402
from authorship.ledger import ablation, ledger  # noqa: E402
from authorship.provenance import code_provenance, environment, require_pinned_environment  # noqa: E402
from authorship.speller_systems import (AMOUNTS, held_out_temperature, interval, neural_posteriors, scaled, selections,  # noqa: E402
                                        stored_priors, target_indices)
from phantom_audit import _json_safe  # noqa: E402
from run_stats import CLUSTER, N_BOOTSTRAP, PRIMARY_PRIOR, SEED  # noqa: E402

NAME = "natural_experiments_digest.json"
MODELS, WORD = (PRIMARY_PRIOR, "ngram5_kn"), 6
VALUES = ("unique_neural", "unique_model", "shared", "true_neural", "true_model", "neural_confidence", "fused_confidence",
          "posterior_entropy", "disagreement", "correct", "neural_correct")
at = {name: i for i, name in enumerate(VALUES)}
READINGS = {**{name: (lambda m, i=i: m[i]) for name, i in at.items()},
            "model_fraction": lambda m: summed_share(m[at["unique_model"]], m[at["unique_neural"]]),
            "true_model_fraction": lambda m: summed_share(m[at["true_model"]], m[at["true_neural"]])}


def contrasts(table) -> dict:
    """{contrast: [(level, its selections, position of the amount of EEG in AMOUNTS)]}."""
    numeric, every = table["phrase_is_numeric"].to_numpy(bool), len(AMOUNTS) - 1
    word = (table["phrase_length"] == WORD).to_numpy() & ~numeric
    place, condition = table["position_in_phrase"].to_numpy(int), table["condition"].to_numpy()
    both = table["study"].isin(table["study"][table["condition"] == "Dry"]).to_numpy()
    with_digits = table[CLUSTER].isin(table[CLUSTER][numeric]).to_numpy()
    return {"position_in_word": [(str(k + 1), word & (place == k), every) for k in range(WORD)],
            "amount_of_eeg": [("all" if a == 99 else str(a), np.ones(len(table), bool), i) for i, a in enumerate(AMOUNTS)],
            "electrodes": [(level, both & (condition == level), every) for level in ("Dry", "Wet")],
            "digits": [("letters", word & with_digits, every), ("digits", numeric, every)]}


def letter_values(q, p, targets) -> np.ndarray:
    """Rows in the order of ``VALUES``, one column per letter."""
    f, lines, true = fuse(q, p), ledger(q, p), ablation(q, p, targets)
    return np.array([lines["unique_neural"], lines["unique_model"], lines["shared"], true["unique_neural"], true["unique_model"], q.max(1), f.max(1),
                     entropy_bits(f), f.argmax(1) != q.argmax(1), f.argmax(1) == targets, q.argmax(1) == targets], float)


def level_means(values, group, mask, people: int) -> np.ndarray:
    """(values, participants): each participant's mean over the selections of ``mask``; NaN where there are none."""
    total = np.bincount(group[mask], minlength=people)
    sums = np.array([np.bincount(group[mask], v[mask], people) for v in values])
    return np.divide(sums, total, out=np.full(sums.shape, np.nan), where=total > 0)


def compared(levels, readings, replicates) -> dict:
    """Every reading at each level and its change from the first level to the last, over participants who have all levels;
    each of the ``replicates`` draws as many of them as there are."""
    has = np.isfinite(np.array(levels)).all((0, 1))
    n, rng = int(has.sum()), np.random.default_rng(SEED)
    weights = np.vstack([np.ones(n), *(np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(replicates))]).astype(float)
    means = [np.einsum("vp,rp->vr", m[:, has], weights) / weights.sum(1) for m in levels]
    read = [{name: f(m) for name, f in readings.items()} for m in means]
    out = {"participants": int(has.sum()), "levels": [{k: interval(v[0], v[1:]) for k, v in r.items()} for r in read], "change": {}}
    for k, f in readings.items():
        each = f(levels[-1][:, has]) - f(levels[0][:, has])
        change = interval(read[-1][k][0] - read[0][k][0], read[-1][k][1:] - read[0][k][1:])
        out["change"][k] = {**change, "same_way": int((each * np.sign(change["estimate"]) > 0).sum())}
    return out


def recorded(table, levels) -> dict:
    """What else differs between levels: flashes per selection (mean of the participants' means) and phrases spelled."""
    flashes, phrases = {}, {}
    for level, mask, _ in levels:
        flashes[level] = float(table[mask].groupby(CLUSTER)["n_flashes"].mean().mean())
        phrases[level] = set(table["intended_phrase"][mask])
    return {"flashes": flashes, "phrases": {k: len(v) for k, v in phrases.items()}, "phrases_at_every_level": len(set.intersection(*phrases.values()))}


def temperature_by(rows, targets, groups, condition) -> np.ndarray:
    """Temperature of every row, fitted on other participants' rows of the same condition."""
    out = np.zeros(len(rows))
    for one in np.unique(condition):
        of = condition == one
        out[of] = held_out_temperature(rows[of], targets[of], groups[of])
    return out


def direction(change) -> str:
    return "up" if change["ci_low"] > 0 else "down" if change["ci_high"] < 0 else "flat"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--replicates", type=int, default=N_BOOTSTRAP)
    parser.add_argument("--output", type=Path, default=PROJECT / "output" / NAME)
    parser.add_argument("--allow-unpinned", action="store_true")
    args = parser.parse_args(argv)
    started, pinned = time.time(), require_pinned_environment(allow=args.allow_unpinned)
    table = selections("swlda8")
    targets, groups = target_indices(table), table[CLUSTER].to_numpy()
    people, group = np.unique(groups, return_inverse=True)
    raw = neural_posteriors("swlda8")
    neural = [scaled(r, held_out_temperature(r, targets, groups)) for r in raw]
    by_type = scaled(raw[-1], temperature_by(raw[-1], targets, groups, np.where(table["condition"].isin(["Dry", "Wet"]), table["condition"], "other")))
    priors, index = stored_priors(MODELS)
    context = table["context_prefix"].map(index).to_numpy(int)
    results = {}
    for model in MODELS:
        p = scaled(priors[model][context], held_out_temperature(priors[model][context], targets, groups))
        values = [letter_values(q, p, targets) for q in neural]
        found_in, own = contrasts(table), letter_values(by_type, p, targets)
        found_in["electrodes_own_temperature"] = found_in["electrodes"]
        results[model] = {}
        for name, levels in found_in.items():
            read = [own if name == "electrodes_own_temperature" else values[amount] for _, _, amount in levels]
            found = compared([level_means(v, group, mask, len(people)) for v, (_, mask, _) in zip(read, levels)], READINGS, args.replicates)
            found["levels"] = [{"level": level, "selections": int(mask.sum()), **r} for (level, mask, _), r in zip(levels, found["levels"])]
            results[model][name] = {**found, "direction": {k: direction(v) for k, v in found["change"].items()}}
    digest = {"description": __doc__, "decoder": "swlda8", "contrasts": results, "recorded": {name: recorded(table, levels) for name, levels in contrasts(table).items()}, "replicates": args.replicates, "seed": SEED,
              "pinned_environment": pinned, **code_provenance(), "environment": environment()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(_json_safe(digest), indent=1, sort_keys=True) + "\n")
    if args.output == PROJECT / "output" / NAME:
        shutil.copyfile(args.output, PROJECT / "results" / "digests" / NAME)
    print(f"wrote {args.output} in {time.time() - started:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
