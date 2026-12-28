"""Among configurations that are about equally accurate, which measure picks the one that loses fewer letters once the language model is misled?

A developer reads several configurations in one group of people, with the correct context and without a wrong one. Which of those that lie within one point
of accuracy should go into the speller? The choice is made in one half of the participants and counted in the other; both directions are averaged.

Two ways to be misled:
  another_context  copy-spelling, the language model reads the context of another trial (20 exchanges): the 720 spellers of ``later_losses.py``
                   (six decoders, five amounts of EEG, 24 language models);
  own_errors       everyday messages typed with every error left in: six decoders, five amounts of EEG, three n-gram orders and ten weights
                   (``own_errors``), and two decoders with four other language models and eight weights (``own_errors_other_models``). The choice is
                   read in the messages that set weights in ``share_level.py`` and counted in the others.

Groups to choose from, by the accuracy of the output in the choosing half:
  eeg_fixed      same decoder and amount of EEG: from each configuration up to one point more accurate, at least two; every EEG setting counts the same;
  best_group     same, but only the group that reaches from the most accurate configuration one point down; settings that leave no choice are left out;
  nothing_fixed  (another context only) the bands of Table S83, at least ten configurations; every group counts the same.

Rules, lowest value first, ties share the choice: ``random``; ``most_accurate``; ``least_accurate``; ``disagreement``; ``neural_confidence`` (highest);
``posterior_entropy``; ``three_measures``, the loss that a regression on these three and their squares predicts, learned from the losses counted in the choosing half;
``ncf``, the unique-model fraction (1 minus pooled NCF); ``model_bits``; in typed messages also ``lowest_weight`` of the language model. For scale,
``counted_losses``, the loss counted in the choosing half (needs known targets and the wrong context), and ``fewest_possible``, the lowest loss in the other half itself.

Outcomes in the other half: ``lost``, letters that the EEG alone had right and the output has wrong, as a share of all letters; ``newly_lost``, those among
them that the output had right with the correct context; ``accuracy`` of the output; ``accuracy_misled``, with the wrong context; ``pairs_right``, the share of pairs
within one point in which a rule takes the configuration that loses fewer letters (a tie counts one half); ``seconds`` of flashing per letter.

Intervals leave out one participant at a time and use Student's t (``audit_archive.jackknife``); groups, regression and choices are made anew each time.
``resampled`` holds the middle 95% of 2,000 draws of the participants of both halves. Drawing participants again adds noise to a choice of the lowest
value and to a ranking, so that these values are shifted and can lie to one side of the estimate. Exploratory.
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

from authorship.free_text import MEASURES  # noqa: E402
from authorship.information_share import summed_share  # noqa: E402
from authorship.neural_language import NeuralLanguage  # noqa: E402
from authorship.ngram_language import NgramLanguage  # noqa: E402
from authorship.provenance import code_provenance, environment, require_pinned_environment  # noqa: E402
from authorship.speller_systems import (AMOUNTS, DECODERS, halves, held_out_temperature, neural_posteriors, person_means, product,  # noqa: E402
                                        scaled, selections, stored_priors, swapped_contexts, target_indices)
from audit_archive import jackknife  # noqa: E402
from information_account import DRAWS, averaged, squares  # noqa: E402
from later_losses import EXTRA, KEPT, read_split  # noqa: E402
from phantom_audit import _json_safe  # noqa: E402
from run_stats import CLUSTER, N_BOOTSTRAP, SEED  # noqa: E402
from share_level import NEW_ORDERS, PASSES_NEURAL, WEIGHTS, WEIGHTS_NEURAL, first_cohort  # noqa: E402
from source_ledger import BAND, FEWEST  # noqa: E402

NAME = "configuration_choice_digest.json"
RULES = ("random", "most_accurate", "least_accurate", "disagreement", "neural_confidence", "posterior_entropy", "three_measures", "ncf", "model_bits",
         "counted_losses", "fewest_possible")
THREE = ("changed", "neural_top", "fused_entropy")
OUTCOMES = {"another_context": ("lost", "newly_lost", "accuracy", "accuracy_misled"), "own_errors": ("lost", "accuracy"), "own_errors_other_models": ("lost", "accuracy")}
NEURAL_TYPED = ("gpt2", "Qwen/Qwen2.5-14B")
TIE = 1e-12


# ---- choosing: every array is [setting, configuration]; a group is a row of a mask [setting, group, configuration]

def groups_of(accuracy, width: float = BAND, fewest: int = 2) -> np.ndarray:
    """For each configuration, those from it up to ``width`` more accurate (as ``source_ledger.accuracy_bands``); smaller groups than ``fewest`` are empty."""
    a = np.asarray(accuracy, float)
    place = np.argsort(np.argsort(a, 1, kind="stable"), 1)
    low, high = a[:, :, None], a[:, None, :]
    groups = (place[:, None, :] >= place[:, :, None]) & (high - low <= width) & (high <= low + width)
    return groups & (groups.sum(2, keepdims=True) >= fewest)


def best_group(accuracy, width: float = BAND) -> np.ndarray:
    """One group per setting: the most accurate configuration and those up to ``width`` less accurate; empty when it stands alone."""
    a = np.asarray(accuracy, float)
    near = a.max(1, keepdims=True) - a <= width
    return (near & (near.sum(1, keepdims=True) >= 2))[:, None, :]


def chosen(values, groups) -> np.ndarray:
    """Share of each group's choice that falls on each configuration: the lowest value, ties share it."""
    v = np.where(groups, np.asarray(values, float)[:, None, :], np.inf)
    take = groups & (v <= v.min(2, keepdims=True) + TIE)
    return take / np.maximum(take.sum(2, keepdims=True), 1)


def mean_outcome(share, outcome) -> float:
    """Outcome of the chosen configurations: mean over the groups of a setting, then over the settings that have any."""
    there = share.any(2)
    of_group = np.einsum("sgc,sc->sg", share, outcome)
    some = there.any(1)
    return float((of_group.sum(1)[some] / there.sum(1)[some]).mean())


def pairs_within(accuracy, width: float = BAND) -> tuple:
    """(setting, one configuration, another) for all pairs of a setting at most ``width`` apart in accuracy."""
    a = np.asarray(accuracy, float)
    return np.nonzero(np.triu(np.ones((a.shape[1],) * 2, bool), 1) & (np.abs(a[:, :, None] - a[:, None, :]) <= width))


def pairs_right(values, lost, pairs) -> float:
    """Share of the pairs in which the lower value goes with the lower loss, a tie counting one half; mean over the settings that have pairs."""
    s, i, j = pairs

    def signs(x):
        d = x[s, i] - x[s, j]
        return np.where(np.abs(d) <= TIE, 0, np.sign(d))
    right, of = np.bincount(s, 0.5 + 0.5 * signs(values) * signs(lost)), np.bincount(s)
    return float((right[of > 0] / of[of > 0]).mean())


def rule_values(m: dict, lost_there) -> dict:
    """{rule: values, lower is preferred} from the averages of the choosing half; ``lost_there`` is the loss in the other half."""
    x = np.column_stack([m[k].ravel() for k in THREE])
    return {"random": np.zeros_like(m["correct"]), "most_accurate": -m["correct"], "least_accurate": m["correct"], "disagreement": m["changed"],
            "neural_confidence": -m["neural_top"], "posterior_entropy": m["fused_entropy"],
            "three_measures": squares(x, m["lost"].ravel(), x).reshape(m["lost"].shape), "ncf": summed_share(m["prior_bits"], m["neural_bits"]),
            "model_bits": m["prior_bits"], **({"lowest_weight": m["weight"]} if "weight" in m else {}),
            "counted_losses": m["lost"], "fewest_possible": np.asarray(lost_there)}


def one_direction(here: dict, there: dict, group_of, outcomes, seconds=None, pairs=True) -> dict:
    """{(rule, outcome): value}: chosen from the averages ``here``, counted in the averages ``there``."""
    groups, near, out = group_of(here["correct"]), pairs_within(here["correct"]) if pairs else None, {}
    for rule, values in rule_values(here, there["lost"]).items():
        share = chosen(values, groups)
        for k in outcomes:
            out[rule, k] = mean_outcome(share, there[k])
        if seconds is not None:
            out[rule, "seconds"] = mean_outcome(share, seconds)
        if pairs:
            out[rule, "pairs_right"] = pairs_right(values, there["lost"], near)
    return out


# ---- the two ways to be misled: {half that chooses: (averages here, averages there)}, each average [setting, configuration]

def accuracy_misled(half: str) -> np.ndarray:
    """Accuracy of the 720 spellers with another trial's context, [speller, participant], over the letters that have one (as ``later_losses.losses``)."""
    table = selections("swlda8")
    rows, targets = np.flatnonzero(halves(table) == half), target_indices(table)
    priors, index = stored_priors()
    targets, groups = targets[rows], table[CLUSTER].to_numpy()[rows]
    context, swapped = table["context_prefix"].map(index).to_numpy(int)[rows], swapped_contexts(index, DRAWS, len(table))[rows]
    _, mean = person_means(groups, (swapped >= 0).all(1))
    some, language, out = np.isfinite(mean).all(1), [], []
    for prior in priors.values():
        t = held_out_temperature(prior[context], targets, groups)
        language.append(np.stack([scaled(prior[np.maximum(of, 0)], t) for of in swapped.T]))
    for decoder in DECODERS:
        for raw in neural_posteriors(decoder):
            q = scaled(raw[rows], held_out_temperature(raw[rows], targets, groups))
            out += [product(((q[None] * others).argmax(2) == targets).mean(0), np.nan_to_num(mean).T) for others in language]
    out = np.array(out)
    out[:, ~some] = np.nan
    return out


def copied_words(half: str) -> dict:
    """Participant means of the 720 spellers of one half, [speller, participant, column], in the order decoder, amount of EEG, language model."""
    read, misled = read_split(half), accuracy_misled(half)
    return {**read, "columns": (*KEPT, *EXTRA, "accuracy_misled"), "values": np.concatenate([read["values"], misled[:, :, None]], 2)}


def named(m: dict) -> dict:
    return {**m, "lost": m["overturned"], "accuracy": m["correct"]}


def typed_messages(table, language, decoders, weights, passes):
    """Rates [EEG setting, language model x weight, participant, measure] of the everyday messages by (half that chooses, use): the choosing half read in the
    messages that set weights, the other half in the messages that count."""
    data, names, _ = first_cohort(table, language, decoders, weights, passes, kinds=("everyday",))
    order = sorted(range(len(names)), key=lambda i: (names[i].split("|")[0], AMOUNTS.index(int(names[i].split("|")[1])), i))
    out = {}
    for h in "AB":
        for use, letters in (("learn", 0), ("apply", 1)):
            x = data[h, use, "everyday"][order][:, :, letters]  # speller, weight, participant, measure
            models = len(names) // (len(decoders) * len(AMOUNTS))
            out[h, use] = x.reshape(len(decoders) * len(AMOUNTS), models * len(weights), *x.shape[2:])
    return out, [names[i] for i in order]


def average_rates(x, people=None) -> dict:
    """Participant-weighted means of ``typed_messages`` by measure."""
    w = (np.ones(x.shape[2]) if people is None else people) * np.isfinite(x[..., 0])
    m = dict(zip(MEASURES, np.moveaxis(np.einsum("scpm,scp->scm", np.nan_to_num(x), w) / w.sum(2)[..., None], -1, 0)))
    return {**m, "lost": m["harm"], "accuracy": m["correct"]}


def weights_of(weights, models: int, use, settings: int) -> np.ndarray:
    """Weight of the language model in every configuration of ``typed_messages``, [setting, configuration]: the weight runs fastest."""
    return np.tile(np.tile(np.asarray(weights, float), models)[use], (settings, 1))


# ---- results

def with_intervals(build, sizes: dict, replicates: int) -> dict:
    """{rule: {outcome, outcome_minus_ncf, outcome_minus_random}} of the mean of both directions, each with its interval; ``each_direction`` holds the two.
    ``build(people)`` gives {(rule, outcome): value} for both directions; ``people`` = {half: weight of every participant}, None for everybody once."""
    def both(people=None):
        first, second = build(people)
        mean = {k: (first[k] + second[k]) / 2 for k in first}
        return {**mean, **{(r, f"{o}_minus_{base}"): mean[r, o] - mean[base, o] for r, o in mean for base in ("ncf", "random") if r != base and (base, o) in mean}}
    rng, everyone = np.random.default_rng(SEED), {h: np.ones(n) for h, n in sizes.items()}
    draws = [both({h: resampled(n, rng) for h, n in sizes.items()}) for _ in range(replicates)]
    left = {h: [both({**everyone, h: (np.arange(n) != i).astype(float)}) for i in range(n)] for h, n in sizes.items()}
    out, directions = {}, build(None)
    for (rule, outcome), value in both().items():
        low, high = np.percentile([d[rule, outcome] for d in draws], [2.5, 97.5])
        entry = out.setdefault(rule, {"each_direction": {}})
        entry[outcome] = {**jackknife(value, {h: [d[rule, outcome] for d in v] for h, v in left.items()}), "resampled": [float(low), float(high)]}
        if (rule, outcome) in directions[0]:
            entry["each_direction"][outcome] = [float(d[rule, outcome]) for d in directions]
    return out


def resampled(n, rng):
    return np.bincount(rng.integers(0, n, n), minlength=n).astype(float)


GROUPS = {"eeg_fixed": groups_of, "best_group": best_group, "nothing_fixed": lambda a: groups_of(a, fewest=FEWEST)}


def group_counts(accuracy, group_of) -> dict:
    g = group_of(accuracy)
    sizes = g.sum(2)[g.any(2)]
    return {"settings": int(g.any((1, 2)).sum()), "groups": int(len(sizes)), "median_size": float(np.median(sizes)), "largest": int(sizes.max())}


def copied_results(job) -> tuple:
    """One group definition and set of language models of the first experiment."""
    data, part, neural_only, seconds, replicates = job
    names, columns = data["A"]["names"], data["A"]["columns"]
    use = np.array([not neural_only or not n[2].startswith("ngram") for n in names])
    settings = 1 if part == "nothing_fixed" else len(DECODERS) * len(AMOUNTS)
    time_of = np.array([seconds[n[1]] for n in names])[use].reshape(settings, -1) if part == "nothing_fixed" else None

    def average(h, people=None):
        return {k: v.reshape(settings, -1) for k, v in named(averaged(data[h]["values"][use], people, columns)).items()}

    def both(people=None):
        m = {h: average(h, people and people[h]) for h in "AB"}
        return [one_direction(m[h], m[o], GROUPS[part], OUTCOMES["another_context"], time_of, pairs=part != "best_group") for h, o in ("AB", "BA")]
    return {h: group_counts(average(h)["correct"], GROUPS[part]) for h in "AB"}, with_intervals(both, {h: data[h]["people"] for h in "AB"}, replicates)


def typed_results(data, group_of, use, weights, replicates, pairs=True) -> tuple:
    """One group definition and set of configurations of the second experiment; ``use`` marks the configurations."""
    settings, configurations = data["A", "learn"].shape[:2]
    weight = weights_of(weights, configurations // len(weights), use, settings)

    def average(h, kind, people=None):
        return {**average_rates(data[h, kind][:, use], people), "weight": weight}

    def both(people=None):
        return [one_direction(average(h, "learn", people and people[h]), average(h, "apply", people and people[o]), group_of, OUTCOMES["own_errors"], pairs=pairs)
                for h, o in ("AB", "BA")]
    return {h: group_counts(average(h, "learn")["correct"], group_of) for h in "AB"}, with_intervals(both, {h: data[h, "learn"].shape[2] for h in "AB"}, replicates)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--replicates", type=int, default=N_BOOTSTRAP)
    parser.add_argument("--output", type=Path, default=PROJECT / "output" / NAME)
    parser.add_argument("--allow-unpinned", action="store_true")
    args = parser.parse_args(argv)
    started, pinned = time.time(), require_pinned_environment(allow=args.allow_unpinned)
    provenance, table = code_provenance(), selections("swlda8")
    seconds = json.loads((PROJECT / "results" / "digests" / "audit_weight_digest.json").read_text())["seconds_of_flashing"]["by_amount"]
    results, groups = {}, {}

    def keep(experiment, part, models, found):
        groups.setdefault(experiment, {}).setdefault(part, {})[models], rules = found
        results.setdefault(experiment, {}).setdefault(part, {})[models] = {"rules": rules}

    with ProcessPoolExecutor(2) as pool:
        copied = dict(zip("AB", pool.map(copied_words, "AB")))
        print(f"copied words read, {time.time() - started:.0f} s", flush=True)
        jobs = [(part, models) for part in GROUPS for models in ("all_models", "neural_models")]
        for (part, models), found in zip(jobs, pool.map(copied_results, [(copied, part, models == "neural_models", seconds, args.replicates) for part, models in jobs])):
            keep("another_context", part, models, found)
    print(f"another context done, {time.time() - started:.0f} s", flush=True)
    orders, _ = typed_messages(table, NgramLanguage(), DECODERS, WEIGHTS, (0, 1))
    low, _ = typed_messages(table, NgramLanguage(models=NEW_ORDERS), DECODERS[:2], WEIGHTS_NEURAL, PASSES_NEURAL)
    neural, _ = typed_messages(table, NeuralLanguage(NEURAL_TYPED), DECODERS[:2], WEIGHTS_NEURAL, PASSES_NEURAL)
    other = {k: np.concatenate([low[k], neural[k]], 1) for k in low}
    print(f"messages typed, {time.time() - started:.0f} s", flush=True)
    is_neural = np.arange(4 * len(WEIGHTS_NEURAL)) >= 2 * len(WEIGHTS_NEURAL)
    for part in ("eeg_fixed", "best_group"):
        pairs = part == "eeg_fixed"
        keep("own_errors", part, "all_models", typed_results(orders, GROUPS[part], slice(None), WEIGHTS, args.replicates, pairs))
        keep("own_errors_other_models", part, "all_models", typed_results(other, GROUPS[part], slice(None), WEIGHTS_NEURAL, args.replicates, pairs))
        keep("own_errors_other_models", part, "neural_models", typed_results(other, GROUPS[part], is_neural, WEIGHTS_NEURAL, args.replicates, pairs))
    lost = {h: averaged(copied[h]["values"], columns=copied[h]["columns"])["overturned"] for h in "AB"}
    digest = {"description": __doc__, "results": results, "groups": groups, "mean_loss_of_all": {h: float(v.mean()) for h, v in lost.items()},
              "configurations": {"another_context": len(copied["A"]["names"]), "own_errors": len(DECODERS) * len(AMOUNTS) * 3 * len(WEIGHTS),
                                 "own_errors_other_models": 2 * len(AMOUNTS) * 4 * len(WEIGHTS_NEURAL)},
              "participants": {h: copied[h]["people"] for h in "AB"}, "band": BAND, "fewest_when_nothing_is_fixed": FEWEST, "exchanges": DRAWS, "seconds_by_amount": seconds,
              "replicates": args.replicates, "seed": SEED, "pinned_environment": pinned, **provenance, "environment": environment()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(_json_safe(digest), indent=1, sort_keys=True) + "\n")
    if args.output == PROJECT / "output" / NAME:
        shutil.copyfile(args.output, PROJECT / "results" / "digests" / NAME)
    print(f"wrote {args.output} in {time.time() - started:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
