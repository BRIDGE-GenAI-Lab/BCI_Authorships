"""How far each rule for the language model's weight depends on which messages set it.

``share_level.py`` and ``label_free_weight.py`` divide every participant's everyday messages once, at random: one half sets the
weight, the other counts the outcome. What is typed does not depend on that division. Here every message is typed once, its
measures are kept by participant and text, and the division is drawn again many times, in the participants from whom the rules
are learned and in those who use them, in all four settings (three ALS cohorts and four language models left out of the
learning). The division of the main analysis must give the stored gains.

``shortfall`` is the gain of the best rule in a setting minus the rule's own, and ``worst`` its largest value over the settings.
Given are its mean over the divisions, the range that holds 95% of them, its highest value and the share of divisions in which
a rule has the smallest one.

``at_equal_loss``: with a target loss rate of 2% the rules do not lose the same number of letters, and a rule that loses more can
gain more. Every rule with a target is therefore also learned at 32 target rates, and its gain read where its actual mean loss
in the setting is 2% of letters.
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

from authorship.calibration import fit_temperature  # noqa: E402
from authorship.free_text import type_messages  # noqa: E402
from authorship.level_control import rates  # noqa: E402
from authorship.message_cells import SecondCohort, ThirdCohort, exchange, new_cells, stored_cells, texts_of  # noqa: E402
from authorship.neural_language import NeuralLanguage  # noqa: E402
from authorship.ngram_language import ORDERS, NgramLanguage  # noqa: E402
from authorship.provenance import code_provenance, environment, require_pinned_environment  # noqa: E402
from authorship.speller_systems import DECODERS, halves, neural_posteriors, scaled, selections, target_indices  # noqa: E402
from label_free_weight import LABEL_FREE, RULES, as_in_main, best_and_shortfall, outcomes, reading  # noqa: E402
from phantom_audit import _json_safe  # noqa: E402
from run_stats import CLUSTER, SEED  # noqa: E402
from share_level import AIMS, NEW_ORDERS, PASSES, PASSES_NEURAL, WEIGHTS, WEIGHTS_NEURAL, rules  # noqa: E402
from share_level_one_person import MODELS  # noqa: E402

NAME, DIVISIONS = "message_divisions_digest.json", 400
EQUAL, SWEEP = 0.02, tuple(np.arange(1, 33) / 400)  # the actual loss compared, and the target rates tried (0.25% to 8%)
LEARNED = tuple(r for r in RULES if r not in (LABEL_FREE, "usual_fusion"))  # these two have no target rate
SETTINGS = ("first_cohort", "second_cohort", "third_cohort", "unseen_models")


def texts_of_people(cells):
    """(code of every letter, participant of every code): one code per participant and message text, in the order of ``letter_sets``."""
    by_person = {}
    for m in cells.messages:
        by_person.setdefault(cells.people[m[0]], {}).setdefault(tuple(cells.targets[m]), []).append(m)
    code, owner = np.empty(len(cells.targets), int), []
    for person in sorted(by_person):
        for drawn in by_person[person].values():
            code[np.concatenate(drawn)] = len(owner)
            owner.append(person)
    return code, np.array(owner)


def half_of_texts(owner, rng) -> np.ndarray:
    """A random half of every participant's texts, those that set the weight."""
    out = np.zeros(len(owner), bool)
    for person in sorted(set(owner)):
        of = np.flatnonzero(owner == person)
        out[of[rng.permutation(len(of))[:len(of) // 2]]] = True
    return out


def typed_by_text(neural, cells, language, temperatures, weights) -> np.ndarray:
    """Sums [speller, weight, text, measure] over all draws of every participant's texts."""
    code, _ = texts_of_people(cells)
    every = np.ones((1, len(code)), bool)
    return np.concatenate([type_messages(neural, cells.targets, cells.messages, code, every, language.contexts(n), weights / t)[:, :, 0]
                           for n, t in temperatures.items()])


def divided(sums, owner, chosen) -> np.ndarray:
    """Sums [speller, weight, set, participant, measure]: the chosen texts, then the others."""
    people = np.unique(owner, return_inverse=True)[1]
    member = np.stack([np.eye(people.max() + 1)[people] * (chosen == side)[:, None] for side in (True, False)])
    return np.einsum("swtm,ktp->swkpm", sums, member, optimize=True)


def over_divisions(found) -> dict:
    """``found`` [{rule: {"worst": [per target]}}] to {rule: mean, low, high, highest, closest}, each per target loss rate."""
    names = list(found[0])
    worst = np.array([[d[r]["worst"] for r in names] for d in found])  # division, rule, target
    closest = worst == worst.min(1, keepdims=True)
    return {r: {"mean": worst[:, i].mean(0).tolist(), "low": np.quantile(worst[:, i], 0.025, axis=0).tolist(), "high": np.quantile(worst[:, i], 0.975, axis=0).tolist(),
                "highest": worst[:, i].max(0).tolist(), "closest": closest[:, i].mean(0).tolist()} for i, r in enumerate(names)}


def gain_at(loss, lost, gained) -> float:
    """Gain where the mean loss, which grows with the target rate, passes ``loss``; NaN if it never does."""
    return float(np.interp(loss, np.maximum.accumulate(lost), gained, left=np.nan, right=np.nan))


def at_equal_loss(pairs, loss=EQUAL) -> dict:
    """{rule: gain at the same actual loss} over the pooled spellers of (curves, rules learned at the rates of ``SWEEP``) pairs."""
    return {rule: gain_at(loss, of["loss"], of["gain"]) for rule, of in outcomes(pairs, LEARNED).items()}


def first_cohort_by_text(table, language, decoders, weights, passes):
    """{(half, use): sums} of ``share_level.first_cohort`` for everyday text, the participant of every text and the half they are in."""
    member, groups, targets = halves(table), table[CLUSTER].to_numpy(), target_indices(table)
    everyone, out = stored_cells("everyday", passes, table), {}
    people = {h: sorted(set(groups[member == h])) for h in "AB"}
    temperatures = {h: {n: language.temperature(n, table, np.flatnonzero(member == h)) for n in language.models} for h in "AB"}
    for decoder in decoders:
        raw = neural_posteriors(decoder)
        for h, other in ("AB", "BA"):
            own = member == h
            q = np.stack([scaled(rows, fit_temperature(rows[own], targets[own])) for rows in raw])
            for use, who in (("learn", h), ("apply", other)):
                c = everyone.of(people[who])
                out.setdefault((h, use), []).append(typed_by_text(exchange(q[:, c.rows], c.row_targets, c.targets), c, language, temperatures[h], weights))
        print(f"  {decoder} typed", flush=True)
    return {k: np.concatenate(v) for k, v in out.items()}, texts_of_people(everyone)[1], people


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--divisions", type=int, default=DIVISIONS)
    parser.add_argument("--output", type=Path, default=PROJECT / "output" / NAME)
    parser.add_argument("--allow-unpinned", action="store_true")
    args = parser.parse_args(argv)
    started, pinned = time.time(), require_pinned_environment(allow=args.allow_unpinned)
    digests = PROJECT / "results" / "digests"
    stored = json.loads((digests / "label_free_weight_digest.json").read_text())["settings"]
    replicates = json.loads((digests / "share_level_digest.json").read_text())["replicates"]
    table, language = selections("swlda8"), NgramLanguage()
    source, owner, people = first_cohort_by_text(table, language, DECODERS, WEIGHTS, PASSES)
    low, _, _ = first_cohort_by_text(table, NgramLanguage(models=NEW_ORDERS), DECODERS[:2], WEIGHTS_NEURAL, PASSES_NEURAL)
    high, _, _ = first_cohort_by_text(table, NeuralLanguage(MODELS), DECODERS[:2], WEIGHTS_NEURAL, PASSES_NEURAL)
    new = {}  # spellers are ordered by decoder, language model and amount of EEG
    for d, models in ((low, NEW_ORDERS), (high, MODELS)):
        for i, m in enumerate(models):
            new[m] = {k: v.reshape(2, len(models), -1, *v.shape[1:])[:, i].reshape(-1, *v.shape[1:]) for k, v in d.items()}

    # the further cohorts, with the letters that the main analysis drew for them
    sizes = [len(people[h if use == "learn" else "BA"["AB".index(h)]]) for use in ("learn", "apply") for h in "AB"]
    rng = as_in_main(np.random.default_rng(SEED), sizes, sizes[0] + sizes[1], replicates)
    temperatures = {n: language.temperature(n, table, np.arange(len(table))) for n in ORDERS}
    texts, second, third = texts_of(stored_cells("everyday", PASSES, table)), SecondCohort(), ThirdCohort()
    cells = new_cells(second.people, texts, 90, second.person, second.targets, rng, same_symbol=False)
    second_sums = typed_by_text(np.stack([second.posteriors(cells, k) for k in second.amounts]), cells, language, temperatures, WEIGHTS)
    second_owner = texts_of_people(cells)[1]
    as_drawn = {"second": half_of_texts(second_owner, rng)}
    cells = new_cells(third.people, [t for t in texts if not any(ch.isdigit() for ch in t)], 150, third.person, third.targets, rng, least=3)
    third_sums = typed_by_text(third.posteriors(cells)[None], cells, NgramLanguage(third.restricted), temperatures, WEIGHTS)
    third_owner = texts_of_people(cells)[1]
    as_drawn["third"], as_drawn["first"] = half_of_texts(third_owner, rng), half_of_texts(owner, np.random.default_rng(SEED))
    print(f"typed, {time.time() - started:.0f} s", flush=True)

    def gains(first, second_half, third_half):
        """{setting: {rule: gain per target}} and the same at an equal actual loss, when these texts set the weights."""
        def rows(sums, h, use):
            of = np.isin(owner, people[h if use == "learn" else "BA"["AB".index(h)]])
            return rates(divided(sums[h, use], owner[of], first[of]))
        learn = {h: rows(source, h, "learn") for h in "AB"}
        learners = {**{h: reading(learn[h]) for h in "AB"}, "both": reading(np.concatenate([learn[h] for h in "AB"], axis=3))}
        each = rates(divided(third_sums, third_owner, third_half)).transpose(3, 0, 1, 2, 4)
        users = {"first_cohort": [(reading(rows(source, h, "apply")), h) for h in "AB"],
                 "second_cohort": [(reading(rates(divided(second_sums, second_owner, second_half))), "both")],
                 "third_cohort": [(reading(each.reshape(-1, *each.shape[2:4], 1, each.shape[4])), "both")],
                 "unseen_models": [(reading(rows(d, h, "apply"), None, WEIGHTS_NEURAL), h) for d in new.values() for h in "AB"]}
        main, sweep = ({k: rules(c, aims) for k, c in learners.items()} for aims in (AIMS, SWEEP))
        found = {s: outcomes([(c, main[k]) for c, k in pairs]) for s, pairs in users.items()}
        equal = {s: at_equal_loss([(c, sweep[k]) for c, k in pairs]) for s, pairs in users.items()}
        return {s: {r: of[r]["gain"] for r in RULES} for s, of in found.items()}, equal

    point, point_equal = gains(as_drawn["first"], as_drawn["second"], as_drawn["third"])
    for s in SETTINGS:
        for r in RULES:
            for a, aim in enumerate(AIMS):
                if not np.isclose(point[s][r][a], stored[s][r][f"{round(100 * aim)}%"]["gain"]["estimate"], atol=1e-9, rtol=0):
                    raise ValueError(f"{s}, {r}, {aim}: {point[s][r][a]} is not the stored gain")
    print(f"main division as stored, {time.time() - started:.0f} s", flush=True)
    rng, drawn = np.random.default_rng([SEED, 1]), []
    for _ in range(args.divisions):
        drawn.append(gains(half_of_texts(owner, rng), half_of_texts(second_owner, rng), half_of_texts(third_owner, rng)))
    drawn, equal = zip(*drawn)
    shortfalls = [best_and_shortfall(g) for g in drawn]
    listed = lambda g: {s: {r: [v] for r, v in of.items()} for s, of in g.items()}  # noqa: E731  one level in place of three targets
    alike = [best_and_shortfall(listed(g)) for g in equal]
    digest = {"description": __doc__, "divisions": args.divisions, "aims": AIMS, "rules": RULES, "main_division": best_and_shortfall(point), "worst_shortfall": over_divisions(shortfalls),
              "by_setting": {s: {r: {"gain": np.mean([g[s][r] for g in drawn], 0).tolist(), "shortfall": np.mean([d[r]["by_setting"][s] for d in shortfalls], 0).tolist(),
                                     "shortfall_high": np.quantile([d[r]["by_setting"][s] for d in shortfalls], 0.975, axis=0).tolist()} for r in RULES} for s in SETTINGS},
              "at_equal_loss": {"loss": EQUAL, "rules": LEARNED, "main_division": {"gain": point_equal, "shortfall": best_and_shortfall(listed(point_equal))},
                                "worst_shortfall": over_divisions(alike),
                                "by_setting": {s: {r: {"gain": float(np.mean([g[s][r] for g in equal])), "shortfall": float(np.mean([d[r]["by_setting"][s][0] for d in alike]))}
                                                   for r in LEARNED} for s in SETTINGS}},
              "seed": SEED, "pinned_environment": pinned, **code_provenance(), "environment": environment()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(_json_safe(digest), indent=1, sort_keys=True) + "\n")
    if args.output == PROJECT / "output" / NAME:
        shutil.copyfile(args.output, digests / NAME)
    print(f"wrote {args.output} in {time.time() - started:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
