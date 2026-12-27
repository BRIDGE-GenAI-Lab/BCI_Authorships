"""The forecast's weight when no recorded selection serves both the letters that set it and the letters that count.

In ``audit_weight.py`` a person's messages are divided by their text into letters that set the weight and letters that count, but a recorded
selection returns in several messages, so most counted letters come from recordings that also stand among the letters that set the weight
(``shared_recordings``). Here every person's recordings are divided in two at random first (``message_cells.halved``). The same people type
the same everyday messages, divided by text as before; only the recordings behind the letters are drawn again (``message_cells.drawn_from``):
the letters that set the weight from one half, the letters that count from the other (direction 1) and the reverse (direction 2). A letter
gets a recording of its own symbol where that half has one, otherwise a recording of another symbol with the two symbols exchanged; row and
column recordings never stand for another symbol, as in the main analysis.

Spellers: n-gram orders 3 to 5 with six decoders and five amounts of EEG (180, ``ngram``), and letter frequencies and a bigram model with two
decoders (40, ``low``). GPT-2 and Qwen2.5-14B would have to score texts that nobody has typed yet and are left out. Decoders, temperatures and
typed weights are those of ``audit_typed.py``; the rules that learn from letters with known targets learned them from the other participants
in the main analysis, whose recordings have no part here.

``lost`` and ``gained``: letters lost and gained, a speller's value being the mean of both directions, for the forecast with either EEG
calibration and six rules beside it; ``same_spellers_main``: the same spellers in the main analysis; ``..._minus_main`` the difference.
``both_readings``, ``sign_and_size`` and ``exact_weight`` as in ``weight_choice.py``; in the first, every speller counts once per direction.
Intervals resample participants with the draws of ``audit_weight.py``.

What is typed is kept in output/intermediate/split_recordings_<group>_<decoder>_<half>_<direction>.npz; a file that exists is not made again.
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

PROJECT = Path(__file__).resolve().parents[1]
for entry in (PROJECT, PROJECT / "scripts"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from audit_typed import FULL, GROUPS, SETTING, audited, finer_eeg, language_of, participants_drawn  # noqa: E402
from audit_weight import AIMS, PERCENT, read_rules  # noqa: E402
from authorship.calibration import fit_temperature  # noqa: E402
from authorship.message_cells import drawn_from, exchange, halved, stored_cells  # noqa: E402
from authorship.provenance import code_provenance, environment, require_pinned_environment  # noqa: E402
from authorship.replay import RELABEL_EXCLUDED_CONDITIONS  # noqa: E402
from authorship.speller_systems import AMOUNTS, halves, interval, neural_posteriors, scaled, selections, target_indices  # noqa: E402
from limit_on_harm import FORECAST, SPELLER_EEG, recordings_shared  # noqa: E402
from phantom_audit import _json_safe  # noqa: E402
from run_stats import CLUSTER, INTERMEDIATE, N_BOOTSTRAP, SEED  # noqa: E402
from share_level import letter_sets, rules  # noqa: E402
from weight_choice import RETYPED as RULES, at, at_chosen_weight, both_readings, pair, positions, sign_and_size  # noqa: E402

NAME = "split_recordings_digest.json"
HERE, DIRECTIONS, KEPT = ("ngram", "low"), (1, 2), (FORECAST, SPELLER_EEG)


# ---- the letters

def main_letters(group: str) -> tuple:
    """The everyday letters of the main analysis and the two sets, [letters that set the weight, letters that count]."""
    cells = stored_cells("everyday", GROUPS[group][3], selections("swlda8"))
    return cells, letter_sets(cells, np.random.default_rng(SEED))[:2]


@lru_cache(maxsize=4)
def divided(group: str, direction: int) -> tuple:
    """``main_letters`` with recordings drawn again. Direction 1: the letters that set the weight come from the first half of the recordings."""
    table, (cells, sets) = selections("swlda8"), main_letters(group)
    owner, movable = table[CLUSTER].to_numpy(), ~table["condition"].astype(str).isin(RELABEL_EXCLUDED_CONDITIONS).to_numpy()
    first = halved(owner, np.random.default_rng([SEED, 7]))
    return drawn_from(cells, sets[direction - 1], first, owner, target_indices(table), movable, np.random.default_rng([SEED, 7, direction])), sets


def of_the_other_half(group: str, decoder: str, h: str, cells, sets, models=None) -> dict:
    """What the participants whom half ``h`` does not contain type with: EEG posteriors with the speller's temperature and with the finer
    calibration, both fitted in half ``h``, their letters and sets, and the language models with their temperatures."""
    table, language = selections("swlda8"), language_of(group)
    member, people, targets = halves(table), table[CLUSTER].to_numpy(), target_indices(table)
    own, raw = member == h, neural_posteriors(decoder)
    names = set(people[~own])
    c, keep = cells.of(names), np.isin(cells.people, list(names))
    moved = lambda x: exchange(x[:, c.rows], c.row_targets, c.targets)  # noqa: E731
    return {"neural": moved(np.stack([scaled(rows, fit_temperature(rows[own], targets[own])) for rows in raw])),
            "finer": moved(np.stack([finer_eeg(rows, a, own, targets)[0] for rows, a in zip(raw, AMOUNTS)])), "cells": c, "sets": sets[:, keep],
            "language": language, "temperatures": {n: language.temperature(n, table, np.flatnonzero(own)) for n in models or language.models}}


def forecasts(group: str, decoder: str, h: str, cells, sets, models=None, weights=None, draws=None) -> dict:
    """``rates`` [speller, weight, set, participant, measure] of the letters that these spellers type, and with either EEG calibration what the
    forecast says from the letters that set the weight: {forecast: [speller, weight, 2], forecast|draws: [speller, weight, draw, 2]}."""
    of, out = of_the_other_half(group, decoder, h, cells, sets, models), {}
    weights, full = (GROUPS[group][2], FULL[group]) if weights is None else (weights, None)
    for rule, finer in ((FORECAST, of["finer"]), (SPELLER_EEG, None)):
        found = audited(of["neural"], of["cells"], of["sets"], of["language"], of["temperatures"], weights, finer=finer, read_sets=(SETTING,), draws=draws, draw_set=0, full=full)
        out.update({"rates": found["rates"], "letters": found["letters"], rule: found["follows"][:, :, 0, 0]})
        if draws is not None:
            out[f"{rule}|draws"] = found["follows_draws"]
    return out


def file_of(group: str, decoder: str, h: str, direction: int) -> Path:
    return INTERMEDIATE / f"split_recordings_{group}_{decoder}_{h}_{direction}.npz"


def typed_part(job) -> Path:
    """One decoder with the language models of one group, half and direction, kept in a file of its own. Runs in a process of its own."""
    group, decoder, h, direction = job
    path = file_of(*job)
    if not path.exists():
        cells, sets = divided(group, direction)
        people = len(set(cells.people)) - len(set(selections("swlda8")[CLUSTER].to_numpy()[halves(selections("swlda8")) == h]))
        found = forecasts(group, decoder, h, cells, sets, draws=participants_drawn("apply", h, people))
        if found["rates"].shape[3] != people:
            raise ValueError(f"{job}: a participant has no letters")
        unfinished = path.with_name(f"unfinished_{path.name}")
        np.savez(unfinished, **found)
        unfinished.replace(path)
    return path


# ---- letters lost and gained

@lru_cache(maxsize=1)
def typed() -> dict:
    """{(group, half, direction): rates and both forecasts, everybody and every draw}, the same without direction for the main analysis, and
    {("learn", half): rates of the participants that set the other rules}."""
    out = {}
    for h in "AB":
        for g in HERE:
            for d in DIRECTIONS:
                files = [np.load(file_of(g, decoder, h, d)) for decoder in GROUPS[g][1]]
                out[g, h, d] = {k: np.concatenate([f[k] for f in files]) for k in ("rates", *KEPT, *(f"{r}|draws" for r in KEPT))}
            with np.load(INTERMEDIATE / f"audit_typed_{g}_{h}.npz") as main, np.load(INTERMEDIATE / f"same_eeg_{g}_{h}.npz") as other:
                i = list(main["apply|everyday|read_sets"]).index(SETTING)
                out[g, h] = {"rates": main["apply|everyday|rates"][:, :, :2], FORECAST: main["apply|everyday|follows"][:, :, i, 0], f"{FORECAST}|draws": main["apply|everyday|follows_draws"],
                             SPELLER_EEG: other["apply|everyday|follows"], f"{SPELLER_EEG}|draws": other["apply|everyday|follows_draws"]}
                if g == "ngram":
                    out["learn", h] = main["learn|everyday|rates"]
    return out


@lru_cache(maxsize=4)
def draws_of(use: str, h: str) -> np.ndarray:
    return participants_drawn(use, h, (typed()["learn", h] if use == "learn" else typed()["ngram", h]["rates"]).shape[3])


def curves_of(r=None, split: bool = True) -> dict:
    """{group: [(curves of its spellers, learned rules)]}, half by half and, with divided recordings (``split``), direction by direction; with
    everybody once, or for draw ``r``."""
    data, out = typed(), {g: [] for g in HERE}
    for h in "AB":
        drawn = {use: None if r is None else draws_of(use, h)[r] for use in ("learn", "apply")}
        learned = rules(read_rules(data["learn", h], None, drawn["learn"]), AIMS)
        for g in HERE:
            for key in [(g, h, d) for d in DIRECTIONS] if split else [(g, h)]:
                x = data[key]
                said = {rule: x[rule] if r is None else x[f"{rule}|draws"][:, :, r] for rule in KEPT}
                out[g].append((read_rules(x["rates"], said, drawn["apply"], GROUPS[g][2]), learned))
    return out


def both_directions(parts) -> np.ndarray:
    """[lost and gained, speller, ...] of all spellers from the parts of ``curves_of``: the mean of the two directions, half after half."""
    return np.concatenate([(a + b) / 2 for a, b in zip(parts[::2], parts[1::2])], 1)


def outcome(parts, split: bool = True) -> dict:
    """{group: [lost and gained, speller, rule, accepted loss]} from the output of ``curves_of``."""
    out = {}
    for g, of in parts.items():
        each = []
        for c, learned in of:
            j = positions(c, learned)
            each.append(at(c, j.reshape(len(j), -1)).reshape(2, *j.shape))
        out[g] = both_directions(each) if split else np.concatenate(each, 1)
    return out


def range_of_draws(job) -> list:
    """[{(divided or not, group): [lost and gained, rule, accepted loss]}] for a range of draws."""
    return [{(split, g): x.mean(1) for split in (True, False) for g, x in outcome(curves_of(r, split), split).items()} for r in range(*job)]


def typed_exactly(job) -> np.ndarray:
    """Letters lost and gained [speller, rule x accepted loss, 2] of one decoder, half and direction with ``weights`` [speller, rule x accepted loss]."""
    group, decoder, h, direction, weights = job
    of = of_the_other_half(group, decoder, h, *divided(group, direction))
    return np.concatenate([np.nanmean(at_chosen_weight(of["neural"], of["cells"], of["sets"][1], of["language"], n, t, mine), 2)
                           for (n, t), mine in zip(of["temperatures"].items(), weights.reshape(-1, len(AMOUNTS), weights.shape[1]))])


def exact_weight(parts, pool) -> dict:
    """{group: {rule: {accepted loss: letters lost and gained typed at the chosen weights and interpolated}}}, as in ``weight_choice.py``."""
    out = {}
    for g, of in parts.items():
        decoders, keys = GROUPS[g][1], [(h, d) for h in "AB" for d in DIRECTIONS]
        weights = [c["weight"][positions(c, learned).reshape(len(c["harm"]), -1)] for c, learned in of]
        jobs = [(g, decoder, h, d, w) for (h, d), whole in zip(keys, weights) for decoder, w in zip(decoders, np.split(whole, len(decoders)))]
        found = list(pool.map(typed_exactly, jobs))
        each = [np.moveaxis(np.concatenate(found[i:i + len(decoders)]), -1, 0) for i in range(0, len(found), len(decoders))]
        between = outcome({g: of})[g]
        again = both_directions(each).reshape(between.shape)
        out[g] = {rule: {a: {"typed": pair(again[:, :, i, k].mean(1)), "interpolated": pair(between[:, :, i, k].mean(1)), "largest_change": float(np.abs(again - between)[0, :, i, k].max())}
                         for k, a in enumerate(PERCENT)} for i, rule in enumerate(RULES)}
    return out


def by_rule(point, draws) -> dict:
    """{rule: {accepted loss: value with interval}} from [rule, accepted loss] and the same for every draw."""
    return {rule: {a: interval(point[i, k], draws[:, i, k]) for k, a in enumerate(PERCENT)} for i, rule in enumerate(RULES)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--replicates", type=int, default=N_BOOTSTRAP)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--output", type=Path, default=PROJECT / "output" / NAME)
    parser.add_argument("--allow-unpinned", action="store_true")
    args = parser.parse_args(argv)
    started, pinned = time.time(), require_pinned_environment(allow=args.allow_unpinned)
    jobs = [(g, decoder, h, d) for g in HERE for decoder in GROUPS[g][1] for h in "AB" for d in DIRECTIONS]
    with ProcessPoolExecutor(args.workers) as pool:
        for i, path in enumerate(pool.map(typed_part, jobs), 1):
            print(f"  {i} of {len(jobs)}: {path.stem}, {time.time() - started:.0f} s", flush=True)
    parts, step = curves_of(), -(-args.replicates // 8)
    here, there = outcome(parts), outcome(curves_of(split=False), False)
    with ProcessPoolExecutor(args.workers) as pool:
        exact = exact_weight(parts, pool)
        print(f"typed at the exact weights, {time.time() - started:.0f} s", flush=True)
        draws = [d for part in pool.map(range_of_draws, [(s, min(s + step, args.replicates)) for s in range(0, args.replicates, step)]) for d in part]
    again = {(split, g): np.stack([d[split, g] for d in draws]) for split in (True, False) for g in HERE}  # [draw, lost and gained, rule, accepted loss]
    of_group = lambda i: {g: by_rule(here[g].mean(1)[i], again[True, g][:, i]) for g in HERE}  # noqa: E731
    minus = lambda i: {g: by_rule((here[g].mean(1) - there[g].mean(1))[i], (again[True, g] - again[False, g])[:, i]) for g in HERE}  # noqa: E731
    size = lambda x: {rule: sign_and_size([x[g].mean(1)[0, i] for g in HERE]) for i, rule in enumerate(RULES)}  # noqa: E731
    readings = both_readings(parts)
    within = {f"{rule}|within": sign_and_size([[readings[g][rule][a]["within"]["lost"] for a in PERCENT] for g in HERE]) for rule in KEPT}
    of_letters = {g: {"main": main_letters(g), **{d: divided(g, d) for d in DIRECTIONS}} for g in HERE}
    per_person, (cells, sets) = np.unique(selections("swlda8")[CLUSTER], return_counts=True)[1], of_letters["ngram"]["main"]
    same = lambda c: float((c.row_targets == c.targets).mean())  # noqa: E731
    digest = {"description": __doc__, "rules": list(RULES), "people": len(set(cells.people)), "recordings": {"least": int(per_person.min()), "median": float(np.median(per_person)), "most": int(per_person.max())},
              "letters": {"setting": int(sets[0].sum()), "counting": int(sets[1].sum()), "same_symbol": {"main": same(cells), "divided": float(np.mean([same(of_letters["ngram"][d][0]) for d in DIRECTIONS]))}},
              "shared_recordings": {"main": {g: recordings_shared(*of_letters[g]["main"]) for g in HERE}, "divided": {g: max(recordings_shared(*of_letters[g][d]) for d in DIRECTIONS) for g in HERE}},
              "spellers": {g: here[g].shape[1] for g in HERE}, "lost": of_group(0), "gained": of_group(1), "lost_minus_main": minus(0), "gained_minus_main": minus(1),
              "same_spellers_main": {g: {rule: {a: {k: interval(there[g].mean(1)[i, j, m], again[False, g][:, i, j, m]) for i, k in enumerate(("lost", "gained"))} for m, a in enumerate(PERCENT)}
                                         for j, rule in enumerate(RULES)} for g in HERE},
              "most_lost_by_one_speller": {g: {rule: dict(zip(PERCENT, here[g][0, :, i].max(0).tolist())) for i, rule in enumerate(RULES)} for g in HERE},
              "both_readings": readings, "sign_and_size": {**size(here), **within}, "sign_and_size_main": size(there), "exact_weight": exact,
              "aims": AIMS, "replicates": args.replicates, "seed": SEED, "pinned_environment": pinned, **code_provenance(), "environment": environment()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(_json_safe(digest), indent=1, sort_keys=True) + "\n")
    if args.output == PROJECT / "output" / NAME:
        shutil.copyfile(args.output, PROJECT / "results" / "digests" / NAME)
    print(f"wrote {args.output} in {time.time() - started:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
