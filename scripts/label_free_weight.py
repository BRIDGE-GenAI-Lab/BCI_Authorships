"""A weight for the language model that needs no training: where the two sources agree most.

Every rule of ``share_level.py`` learns something with known targets: a curve or a level. Shared bits, log2(36 Z), need
nothing. Averaged over letters they are the evidence for the language model that the EEG gives at a weight, so
the weight at which their mean over a speller's own unlabelled letters is largest is the one that makes the recorded EEG most
probable. Here this rule stands beside the curve that reads NCF, one weight tuned on others, the full-weight fusion
and curves that read neural confidence, posterior entropy, disagreement or all three.

Settings, as in ``share_level.py``: n-gram spellers of the first cohort (rules learned in the other half of the
participants), the two further ALS cohorts (rules learned in the first), and four language models that had no part in
the learning. The weight is set on everyday letters and the outcome counted in other messages. Names, random
strings and digit strings are read twice: with the weight kept from everyday text, and with a weight set from that text's
own unlabelled letters.

``shortfall`` is the gain of the best rule in a setting minus the rule's own; its largest value over the settings is
the worst shortfall. Gains and losses of the rules of ``share_level.py`` must equal those stored there. Intervals resample
participants in the group that a rule is learned from and in the group that uses it.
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

from authorship.free_text import MEASURES  # noqa: E402
from authorship.level_control import fit_level, weighted  # noqa: E402
from authorship.message_cells import stored_cells, texts_of  # noqa: E402
from authorship.neural_language import NeuralLanguage  # noqa: E402
from authorship.ngram_language import ORDERS, NgramLanguage  # noqa: E402
from authorship.provenance import code_provenance, environment, require_pinned_environment  # noqa: E402
from authorship.speller_systems import DECODERS, interval, selections  # noqa: E402
from phantom_audit import _json_safe  # noqa: E402
from run_stats import N_BOOTSTRAP, SEED  # noqa: E402
from share_level import (AIMS, LETTERS, NAME as MAIN, NAME_NEURAL as MAIN_NEURAL, NEW_ORDERS, OTHER_TEXTS, OWN, PASSES,  # noqa: E402
                         PASSES_NEURAL, WEIGHTS, WEIGHTS_NEURAL, curves_with_features, first_cohort, further_cohorts, positions,
                         resampled, rules)
from share_level_one_person import CURVE, MODELS, SETS, summary  # noqa: E402

NAME = "label_free_weight_digest.json"
LABEL_FREE = "largest_shared_bits"
RULES = (CURVE, LABEL_FREE, "fixed_weight", "usual_fusion", "confidence_fitted", "posterior_entropy_fitted", "disagreement_fitted", "three_measures_fitted")
WITH_TARGETS = ("true_letters", OWN)  # shown for comparison: they use known targets of the speller itself
SHARED = MEASURES.index("shared_bits")
PERCENT = [f"{round(100 * a)}%" for a in AIMS]


def shared_bits_position(shared, weights, fine) -> np.ndarray:
    """Position in ``fine`` of the typed weight at which each speller's mean shared bits (spellers, weights) are largest."""
    best = np.log(weights)[np.argmax(shared, 1)]
    return np.abs(np.log(fine)[None] - best[:, None]).argmin(1)


def reading(rows, people=None, weights=WEIGHTS, sets=(0, 1), also=None, others=None) -> dict:
    """Curves of the spellers in ``rows`` [speller, weight, set, participant, measure], read in one set of letters and
    counted in another (or in the first set of ``also``), with the position of the label-free weight."""
    read = weighted(rows[:, :, sets[0]], people)
    c = curves_with_features(read, weighted(rows[:, :, sets[1]], people) if also is None else weighted(also[:, :, 0], others), weights)
    c["largest"] = shared_bits_position(read[..., SHARED], weights, c["weight"])
    return c


def outcomes(pairs, names=RULES) -> dict:
    """{rule: {gain, loss, worst_loss: [per target loss rate]}} over the pooled spellers of (curves, learned rules) pairs."""
    harm, gain = (np.concatenate([c[k] for c, _ in pairs]) for k in ("harm", "gain"))
    i, out = np.arange(len(harm)), {}
    for rule in names:
        j = np.concatenate([np.repeat(c["largest"][:, None], len(AIMS), 1) if rule == LABEL_FREE else positions(c, rule, l[rule]) for c, l in pairs])
        lost, won = harm[i[:, None], j], gain[i[:, None], j]
        out[rule] = {"gain": won.mean(0).tolist(), "loss": lost.mean(0).tolist(), "worst_loss": lost.max(0).tolist()}
    return out


def best_and_shortfall(gains) -> dict:
    """``gains`` {setting: {rule: [per target]}} to {rule: by_setting, worst, where}: the best rule's gain minus the rule's own."""
    out = {}
    for rule in next(iter(gains.values())):
        by_setting = {s: [float(max(g[r][a] for r in g) - g[rule][a]) for a in range(len(g[rule]))] for s, g in gains.items()}
        worst = [max(by_setting, key=lambda s, a=a: by_setting[s][a]) for a in range(len(next(iter(by_setting.values()))))]
        out[rule] = {"by_setting": by_setting, "worst": [by_setting[s][a] for a, s in enumerate(worst)], "where": worst}
    return out


def with_intervals(point, draws) -> dict:
    """{rule: {target: gain, loss and their differences from the NCF curve with intervals, and the worst loss}}."""
    out = {}
    for rule, of in point.items():
        out[rule] = {}
        for a, label in enumerate(PERCENT):
            entry = {"worst_loss": of["worst_loss"][a]}
            for k in ("gain", "loss"):
                x, base = (np.array([d[r][k][a] for d in draws]) for r in (rule, CURVE))
                entry[k] = interval(of[k][a], x)
                if rule != CURVE:
                    entry[f"{k}_minus_ncf_curve"] = interval(of[k][a] - point[CURVE][k][a], x - base)
            out[rule][label] = entry
    return out


def of_each_person(rows, learned, k, weights, names) -> dict:
    """Loss and gain [2, participant, speller] when each participant's own letters of set ``k`` set the weight (target 2%)."""
    out = {rule: np.full((2, rows.shape[3], len(rows)), np.nan) for rule in names}
    for p in range(rows.shape[3]):
        one = rows[:, :, :, p:p + 1]
        if np.isfinite(one[:, :, [k, 1], 0, 0]).all():
            c, i = reading(one, None, weights, (k, 1)), np.arange(len(rows))
            for rule in names:
                j = c["largest"] if rule == LABEL_FREE else positions(c, rule, learned[rule])[:, AIMS.index(0.02)]
                out[rule][:, p] = c["harm"][i, j], c["gain"][i, j]
    return out


def as_in_main(rng, sizes, participants: int, replicates: int):
    """Use up the random numbers that ``share_level.py`` draws before it assembles the messages of the further cohorts."""
    for _ in range(replicates):
        for n in sizes:
            resampled(n, rng)
    for _ in range(len(LETTERS) + 1):
        rng.integers(0, participants, (replicates, participants))
    return rng


def check(found, stored, setting) -> None:
    for rule in RULES:
        for a, label in enumerate(PERCENT):
            if rule != LABEL_FREE and not np.isclose(found[rule]["gain"][a], stored[rule][label]["gain"]["estimate"], atol=1e-9, rtol=0):
                raise ValueError(f"{setting}, {rule}, {label}: {found[rule]['gain'][a]} is not {stored[rule][label]['gain']['estimate']}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--replicates", type=int, default=N_BOOTSTRAP)
    parser.add_argument("--output", type=Path, default=PROJECT / "output" / NAME)
    parser.add_argument("--allow-unpinned", action="store_true")
    args = parser.parse_args(argv)
    started, pinned = time.time(), require_pinned_environment(allow=args.allow_unpinned)
    digests, everyday = PROJECT / "results" / "digests", ("everyday",)
    main_digest, neural_digest = (json.loads((digests / n).read_text()) for n in (MAIN, MAIN_NEURAL))
    table, language = selections("swlda8"), NgramLanguage()
    data, _, _ = first_cohort(table, language, DECODERS, divide_all=True)
    low, low_names, _ = first_cohort(table, NgramLanguage(models=NEW_ORDERS), DECODERS[:2], WEIGHTS_NEURAL, PASSES_NEURAL, kinds=everyday)
    high, high_names, _ = first_cohort(table, NeuralLanguage(MODELS), DECODERS[:2], WEIGHTS_NEURAL, PASSES_NEURAL, kinds=everyday)
    sizes = [data[h, use, "everyday"].shape[3] for use in ("learn", "apply") for h in "AB"]
    rng = as_in_main(np.random.default_rng(SEED), sizes, sizes[0] + sizes[1], main_digest["replicates"])
    everyone_t = {n: language.temperature(n, table, np.arange(len(table))) for n in ORDERS}
    further = further_cohorts(language, everyone_t, texts_of(stored_cells("everyday", PASSES, table)), rng)
    print(f"typed, {time.time() - started:.0f} s", flush=True)

    new = {}
    for d, of, models in ((low, low_names, NEW_ORDERS), (high, high_names, MODELS)):
        for m in models:
            keep = np.array([x.endswith(f"|{m}") for x in of])
            new[f"ngram{m}_kn" if m in NEW_ORDERS else m] = {(h, use): d[h, use, "everyday"][keep] for h in "AB" for use in ("learn", "apply")}
    everyone = np.concatenate([data[h, "learn", "everyday"] for h in "AB"], axis=3)
    third_people = 5

    def every_setting(learn=None, use=None, second=None, third=None):
        """Outcomes in every setting; arguments give how often each participant is drawn."""
        learned = {h: rules(reading(data[h, "learn", "everyday"], learn and learn[h])) for h in "AB"}
        both = rules(reading(everyone, learn and np.concatenate([learn["A"], learn["B"]])))
        users = {h: reading(data[h, "apply", "everyday"], use and use[h]) for h in "AB"}
        own = {m: {h: fit_level(reading(r[h, "learn"], learn and learn[h], WEIGHTS_NEURAL), "fixed_weight", AIMS) for h in "AB"} for m, r in new.items()}
        unseen = {m: [(reading(r[h, "apply"], use and use[h], WEIGHTS_NEURAL), {**learned[h], OWN: own[m][h]}) for h in "AB"] for m, r in new.items()}
        rows3 = further["third"] if third is None else further["third"][(third[:, None] * len(ORDERS) + np.arange(len(ORDERS))).ravel()]
        out = {"first_cohort": outcomes([(users[h], learned[h]) for h in "AB"], (*RULES, WITH_TARGETS[0])),
               "second_cohort": outcomes([(reading(further["second"], second), both)], (*RULES, WITH_TARGETS[0])),
               "third_cohort": outcomes([(reading(rows3), both)], (*RULES, WITH_TARGETS[0])),
               "unseen_models": outcomes([p for pairs in unseen.values() for p in pairs], (*RULES, *WITH_TARGETS))}
        out.update({f"unseen_models|{m}": outcomes(pairs, (*RULES, *WITH_TARGETS)) for m, pairs in unseen.items()})
        for kind in OTHER_TEXTS:
            rows = {h: data[h, "apply", kind] for h in "AB"}
            out[f"{kind}|weight_kept"] = outcomes([(reading(data[h, "apply", "everyday"], use and use[h], also=rows[h], others=use and use[h]), learned[h]) for h in "AB"])
            out[f"{kind}|own_letters"] = outcomes([(reading(rows[h], use and use[h], sets=(1, 2)), learned[h]) for h in "AB"])
        return out, learned

    point, learned = every_setting()
    check(point["first_cohort"], main_digest["results"]["everyday"], "first cohort")
    check(point["second_cohort"], main_digest["further_cohorts"]["second"]["rules"], "second cohort")
    check(point["third_cohort"], main_digest["further_cohorts"]["third"]["rules"], "third cohort")
    check(point["unseen_models"], neural_digest["learned_with_ngrams_used_with_others"]["results"]["all"], "unseen models")
    for kind in OTHER_TEXTS:
        check(point[f"{kind}|weight_kept"], main_digest["results"][kind], kind)
    print(f"rules of share_level.py as stored, {time.time() - started:.0f} s", flush=True)
    draws, rng = [], np.random.default_rng(SEED)
    for _ in range(args.replicates):
        learn, use = ({h: resampled(data[h, k, "everyday"].shape[3], rng) for h in "AB"} for k in ("learn", "apply"))
        draws.append(every_setting(learn, use, resampled(further["second"].shape[3], rng), rng.integers(0, third_people, third_people))[0])
    four = ("first_cohort", "second_cohort", "third_cohort", "unseen_models")
    gains = {s: {r: point[s][r]["gain"] for r in RULES} for s in four}
    persons = {name: {letters: summary([[of_each_person(rows, learned[h], k, weights, RULES) for rows in by_half[h]] for h in "AB"], RULES, args.replicates, rng)
                      for letters, k in SETS.items()}
               for name, by_half, weights in (("ngram_orders", {h: [data[h, "apply", "everyday"]] for h in "AB"}, WEIGHTS),
                                              ("unseen_models", {h: [r[h, "apply"] for r in new.values()] for h in "AB"}, WEIGHTS_NEURAL))}
    given = {}  # the label-free weights themselves
    for name, by_half, weights in (("first_cohort", {h: data[h, "apply", "everyday"] for h in "AB"}, WEIGHTS), *((m, {h: r[h, "apply"] for h in "AB"}, WEIGHTS_NEURAL) for m, r in new.items())):
        c = [reading(by_half[h], None, weights) for h in "AB"]
        given[name] = np.concatenate([x["weight"][x["largest"]] for x in c]).round(4).tolist()
    digest = {"description": __doc__, "aims": AIMS, "rules": RULES, "with_known_targets": WITH_TARGETS, "weights": {"ngram": WEIGHTS.tolist(), "neural": WEIGHTS_NEURAL.tolist()},
              "settings": {s: with_intervals(of, [d[s] for d in draws]) for s, of in point.items()},
              "shortfall": best_and_shortfall(gains), "one_participant": persons, "label_free_weights": given,
              "replicates": args.replicates, "seed": SEED, "pinned_environment": pinned, **code_provenance(), "environment": environment()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(_json_safe(digest), indent=1, sort_keys=True) + "\n")
    if args.output == PROJECT / "output" / NAME:
        shutil.copyfile(args.output, digests / NAME)
    print(f"wrote {args.output} in {time.time() - started:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
