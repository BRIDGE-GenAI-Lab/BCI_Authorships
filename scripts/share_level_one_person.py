"""One person's own letters and a language model: how often the weight costs too much, and what it gives.

``share_level.py`` sets the weight of a language model from one participant's first letters, without their targets, and
counts the participant-by-speller pairs in which more than 5% of letters are lost to it. Here the same rules are followed
into three settings: the n-gram orders they were learned with; GPT-2 and Qwen2.5-14B, with rules learned with these two
models in the other half of the participants; and four language models that had no part in the learning (rules learned with
the n-gram orders). Loss and accuracy gain over the EEG alone are counted in the participant's other messages (everyday
text, 2% aim). The first two settings are checked against the digests of ``share_level.py``. Intervals resample
participants and keep the rules as learned.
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

from authorship.level_control import fit_level  # noqa: E402
from authorship.neural_language import NeuralLanguage  # noqa: E402
from authorship.ngram_language import NgramLanguage  # noqa: E402
from authorship.provenance import code_provenance, environment, require_pinned_environment  # noqa: E402
from authorship.speller_systems import DECODERS, interval, selections  # noqa: E402
from phantom_audit import _json_safe  # noqa: E402
from run_stats import N_BOOTSTRAP, SEED  # noqa: E402
from share_level import (AIMS, LETTERS, NAME as MAIN, NAME_NEURAL as MAIN_NEURAL, NEW_ORDERS, OWN, PASSES_NEURAL, WEIGHTS,  # noqa: E402
                         WEIGHTS_NEURAL, curves_with_features, first_cohort, positions, read_curves, rules)

NAME = "share_level_one_person_digest.json"
AIM, LIMIT = 0.02, 0.05
CURVE = "ncf_share_fitted"
RULES = (CURVE, "ncf_share", "usual_fusion", "fixed_weight", "confidence_fitted", "posterior_entropy_fitted", "disagreement_fitted",
         "three_measures_fitted", "model_bits", "true_letters")
MODELS = ("gpt2", "Qwen/Qwen2.5-14B")
SETS = {**{str(n): 2 + i for i, n in enumerate(LETTERS)}, "all": 0}  # set of letters that sets the weight; set 1 is scored


def of_each_person(rows, learned, k, names, weights) -> dict:
    """Loss and accuracy gain [2, participant, speller] under each rule when the weight is set from the letters of set ``k``."""
    out = {rule: np.full((2, rows.shape[3], len(rows)), np.nan) for rule in names}
    for p in range(rows.shape[3]):
        read, scored = rows[:, :, k, p], rows[:, :, 1, p]
        if np.isfinite(read[..., 0]).all() and np.isfinite(scored[..., 0]).all():
            c, i = curves_with_features(read, scored, weights), np.arange(len(rows))
            for rule in names:
                j = positions(c, rule, learned[rule])[:, AIMS.index(AIM)]
                out[rule][:, p] = c["harm"][i, j], c["gain"][i, j]
    return out


def summary(halves, names, replicates, rng) -> dict:
    """All participant-by-speller pairs; ``halves`` holds one list per half of the participants, with one ``of_each_person`` per
    group of spellers. Every participant weighs the same, and intervals resample participants."""
    pooled = {rule: np.concatenate([np.concatenate([part[rule] for part in half], 2) for half in halves], 1) for rule in names}
    complete = np.isfinite(pooled[names[0]]).all((0, 2))
    people = {rule: {"above_5_percent": (v[0, complete] > LIMIT).mean(1), "loss": v[0, complete].mean(1), "gain": v[1, complete].mean(1)}
              for rule, v in pooled.items()}
    n = int(complete.sum())
    draws = rng.integers(0, n, (replicates, n))
    out = {}
    for rule, of in people.items():
        out[rule] = {k: interval(x.mean(), x[draws].mean(1)) for k, x in of.items()}
        if rule != CURVE:
            out[rule].update({f"{k}_minus_ncf_curve": interval((x - people[CURVE][k]).mean(), (x - people[CURVE][k])[draws].mean(1)) for k, x in of.items()})
    return {"participants": n, "pairs": n * pooled[names[0]].shape[2], "rules": out}


def check_against(found, stored) -> None:
    """Pairs above the limit and gains must be the values that ``share_level.py`` reports for the same setting."""
    for letters, of in found.items():
        for rule, entry in of["rules"].items():
            expected = stored[letters][rule]
            here = (of["pairs"], entry["above_5_percent"]["estimate"], entry["gain"]["estimate"])
            there = (expected["pairs"], expected["above_5_percent"]["estimate"], expected["gain"])
            if not np.allclose(here, there, atol=1e-9, rtol=0):
                raise ValueError(f"{rule}, {letters} letters: {here} is not the {there} of the main analysis")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--replicates", type=int, default=N_BOOTSTRAP)
    parser.add_argument("--output", type=Path, default=PROJECT / "output" / NAME)
    parser.add_argument("--allow-unpinned", action="store_true")
    args = parser.parse_args(argv)
    started, pinned = time.time(), require_pinned_environment(allow=args.allow_unpinned)
    table, rng, digests = selections("swlda8"), np.random.default_rng(SEED), PROJECT / "results" / "digests"
    everyday = ("everyday",)
    data, _, _ = first_cohort(table, NgramLanguage(), DECODERS, kinds=everyday)
    low, low_names, _ = first_cohort(table, NgramLanguage(models=NEW_ORDERS), DECODERS[:2], WEIGHTS_NEURAL, PASSES_NEURAL, kinds=everyday)
    high, high_names, _ = first_cohort(table, NeuralLanguage(MODELS), DECODERS[:2], WEIGHTS_NEURAL, PASSES_NEURAL, kinds=everyday)  # every text is stored
    print(f"typed, {time.time() - started:.0f} s", flush=True)

    from_ngrams = {h: rules(read_curves(data[h, "learn", "everyday"])) for h in "AB"}
    from_these = {h: rules(read_curves(high[h, "learn", "everyday"], weights=WEIGHTS_NEURAL)) for h in "AB"}
    new = {}
    for d, of, models in ((low, low_names, NEW_ORDERS), (high, high_names, MODELS)):
        for m in models:
            keep = np.array([x.endswith(f"|{m}") for x in of])
            own = {h: fit_level(read_curves(d[h, "learn", "everyday"][keep], weights=WEIGHTS_NEURAL), "fixed_weight", AIMS) for h in "AB"}
            new[f"ngram{m}_kn" if m in NEW_ORDERS else m] = {h: (d[h, "apply", "everyday"][keep], {**from_ngrams[h], OWN: own[h]}) for h in "AB"}

    settings = {"ngram_orders": ({h: [(data[h, "apply", "everyday"], from_ngrams[h])] for h in "AB"}, RULES, WEIGHTS),
                "learned_with_the_same_two_models": ({h: [(high[h, "apply", "everyday"], from_these[h])] for h in "AB"}, RULES, WEIGHTS_NEURAL),
                "models_unseen_in_the_learning": ({h: [by_half[h] for by_half in new.values()] for h in "AB"}, (*RULES, OWN), WEIGHTS_NEURAL),
                **{f"unseen|{m}": ({h: [by_half[h]] for h in "AB"}, (*RULES, OWN), WEIGHTS_NEURAL) for m, by_half in new.items()}}
    results = {name: {letters: summary([[of_each_person(rows, learned, k, names, weights) for rows, learned in by_half[h]] for h in "AB"], names, args.replicates, rng)
                      for letters, k in SETS.items()} for name, (by_half, names, weights) in settings.items()}
    for name, main_digest in (("ngram_orders", MAIN), ("learned_with_the_same_two_models", MAIN_NEURAL)):
        check_against(results[name], json.loads((digests / main_digest).read_text())["own_weight_per_participant"])

    digest = {"description": __doc__, "aim": AIM, "limit": LIMIT, "results": results,
              "replicates": args.replicates, "seed": SEED, "pinned_environment": pinned, **code_provenance(), "environment": environment()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(_json_safe(digest), indent=1, sort_keys=True) + "\n")
    if args.output == PROJECT / "output" / NAME:
        shutil.copyfile(args.output, digests / NAME)
    print(f"wrote {args.output} in {time.time() - started:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
