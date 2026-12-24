"""What setting the weight gives at each amount of EEG, and for the rebuilt online classifier with all recorded flashes.

Spellers, rules, levels and curves are those of ``share_level.py`` (everyday messages, 2% aim); nothing is learned for a
group. Here the accuracy gain over the EEG alone and the letters lost to the language model are averaged over the spellers
that share an amount of EEG, and over the spellers of the rebuilt online classifier (SWLDA) with all recorded flashes, for the
n-gram orders and for the four language models that had no part in the learning. The average over all spellers is checked
against the digests of ``share_level.py``. Intervals resample participants in the half that sets the level and in the half
that uses it.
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
from authorship.speller_systems import AMOUNTS, DECODERS, interval, selections  # noqa: E402
from phantom_audit import _json_safe  # noqa: E402
from run_stats import N_BOOTSTRAP, SEED  # noqa: E402
from share_level import (AIMS, NAME as MAIN, NAME_NEURAL as MAIN_NEURAL, NEW_ORDERS, OWN, PASSES_NEURAL, WEIGHTS_NEURAL,  # noqa: E402
                         first_cohort, positions, read_curves, resampled, rules)

NAME = "share_level_by_eeg_digest.json"
AIM = 0.02
CURVE = "ncf_share_fitted"
RULES = (CURVE, "usual_fusion", "fixed_weight", "confidence_fitted", "posterior_entropy_fitted", "disagreement_fitted", "three_measures_fitted")
MODELS = ("gpt2", "Qwen/Qwen2.5-14B")


def groups_of(names) -> dict:
    """Spellers ("decoder|amount|language model") by amount of EEG, and the rebuilt online classifier with all flashes."""
    split = [n.split("|") for n in names]
    out = {str(a): np.array([int(s[1]) == a for s in split]) for a in AMOUNTS}
    out["online_classifier"] = np.array([s[0] == "swlda8" and int(s[1]) == AMOUNTS[-1] for s in split])
    out["all"] = np.ones(len(names), bool)
    return out


def by_group(pairs, groups, names=RULES) -> dict:
    """Means over the spellers of each group: {group: {"eeg_alone": right, rule: (gain, loss)}}. ``pairs`` holds (user curves, rules)
    for each set of spellers in the order of the groups' masks."""
    a = AIMS.index(AIM)
    right = np.concatenate([c["eeg_correct"][:, 0] for c, _ in pairs])
    out = {g: {"eeg_alone": float(right[m].mean())} for g, m in groups.items()}
    for rule in names:
        gain, loss = [], []
        for c, learned in pairs:
            at = (np.arange(len(c["harm"])), positions(c, rule, learned[rule])[:, a])
            gain.append(c["gain"][at])
            loss.append(c["harm"][at])
        gain, loss = np.concatenate(gain), np.concatenate(loss)
        for g, m in groups.items():
            out[g][rule] = (float(gain[m].mean()), float(loss[m].mean()))
    return out


def with_intervals(point, draws) -> dict:
    out = {}
    for g, found in point.items():
        out[g] = {"eeg_alone": interval(found["eeg_alone"], [d[g]["eeg_alone"] for d in draws])}
        for rule in (r for r in found if r != "eeg_alone"):
            x, base = np.array([d[g][rule] for d in draws]), np.array([d[g][CURVE] for d in draws])
            entry = {"gain": interval(found[rule][0], x[:, 0]), "loss": interval(found[rule][1], x[:, 1])}
            if rule != CURVE:
                entry["gain_minus_ncf_curve"] = interval(found[rule][0] - found[CURVE][0], x[:, 0] - base[:, 0])
            out[g][rule] = entry
    return out


def check_against(results, stored) -> None:
    """The average over all spellers must be the value that ``share_level.py`` reports."""
    for rule, entry in results["all"].items():
        if rule != "eeg_alone":
            expected = stored[rule][f"{round(100 * AIM)}%"]["gain"]["estimate"]
            if abs(entry["gain"]["estimate"] - expected) > 1e-9:
                raise ValueError(f"{rule}: {entry['gain']['estimate']} is not the {expected} reported for all spellers")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--replicates", type=int, default=N_BOOTSTRAP)
    parser.add_argument("--output", type=Path, default=PROJECT / "output" / NAME)
    parser.add_argument("--allow-unpinned", action="store_true")
    args = parser.parse_args(argv)
    started, pinned = time.time(), require_pinned_environment(allow=args.allow_unpinned)
    table, rng, digests = selections("swlda8"), np.random.default_rng(SEED), PROJECT / "results" / "digests"
    everyday = ("everyday",)
    data, names, _ = first_cohort(table, NgramLanguage(), DECODERS, kinds=everyday)
    low, low_names, _ = first_cohort(table, NgramLanguage(models=NEW_ORDERS), DECODERS[:2], WEIGHTS_NEURAL, PASSES_NEURAL, kinds=everyday)
    neural = NeuralLanguage(MODELS)  # every text is stored
    high, high_names, _ = first_cohort(table, neural, DECODERS[:2], WEIGHTS_NEURAL, PASSES_NEURAL, kinds=everyday)
    print(f"typed, {time.time() - started:.0f} s", flush=True)

    new = {str(m): (d, np.array([x.endswith(f"|{m}") for x in of])) for d, of, some in ((low, low_names, NEW_ORDERS), (high, high_names, MODELS)) for m in some}
    new_names = {m: [x for x, k in zip(low_names if d is low else high_names, keep) if k] for m, (d, keep) in new.items()}
    groups = {k: np.tile(m, 2) for k, m in groups_of(names).items()}
    new_groups = {k: np.concatenate([np.tile(groups_of(new_names[m])[k], 2) for m in new]) for k in groups}
    size = {h: data[h, "learn", "everyday"].shape[3] for h in "AB"}

    def both(people=None, users=None):
        """Point estimates, or one replicate with the learners and the users resampled."""
        learned = {h: rules(read_curves(data[h, "learn", "everyday"], people and people[h])) for h in "AB"}
        own = by_group([(read_curves(data[h, "apply", "everyday"], users and users[h]), learned[h]) for h in "AB"], groups)
        pairs = []
        for d, keep in new.values():
            for h in "AB":
                tuned = fit_level(read_curves(d[h, "learn", "everyday"][keep], people and people[h], weights=WEIGHTS_NEURAL), "fixed_weight", AIMS)
                pairs.append((read_curves(d[h, "apply", "everyday"][keep], users and users[h], weights=WEIGHTS_NEURAL), {**learned[h], OWN: tuned}))
        return own, by_group(pairs, new_groups, (*RULES, OWN))

    point, draws = both(), []
    for _ in range(args.replicates):
        draws.append(both({h: resampled(size[h], rng) for h in "AB"}, {h: resampled(size[other], rng) for h, other in ("AB", "BA")}))
    results = {k: with_intervals(point[i], [d[i] for d in draws]) for i, k in enumerate(("ngram_orders", "other_language_models"))}
    check_against(results["ngram_orders"], json.loads((digests / MAIN).read_text())["results"]["everyday"])
    check_against(results["other_language_models"], json.loads((digests / MAIN_NEURAL).read_text())["learned_with_ngrams_used_with_others"]["results"]["all"])
    digest = {"description": __doc__, "aim": AIM, "results": results,
              "spellers": {"ngram_orders": {k: int(m.sum()) for k, m in groups.items()}, "other_language_models": {k: int(m.sum()) for k, m in new_groups.items()}},
              "replicates": args.replicates, "seed": SEED, "pinned_environment": pinned, **code_provenance(), "environment": environment()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(_json_safe(digest), indent=1, sort_keys=True) + "\n")
    if args.output == PROJECT / "output" / NAME:
        shutil.copyfile(args.output, digests / NAME)
    print(f"wrote {args.output} in {time.time() - started:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
