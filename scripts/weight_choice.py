"""What the rule that sets the language model's weight from the forecast depends on: the reading of the accepted loss, and the typed weights.

The rule ``audit`` of ``audit_weight.py`` goes up from the smallest weight and takes the first one at which the letters expected to be lost
reach the accepted share (1, 2 or 3%). It is applied on the grid of ``authorship.level_control`` (160 weights, neighbours about 2% apart),
and forecast and letters lost are interpolated between ten (eight) typed weights. Here, with everybody once:

  ``both_readings``: letters lost and gained with that weight (``reaching``) and with the last weight at which the forecast is still at or
     below the accepted loss (``within``), in the seven settings of ``limit_on_harm.py`` and with either EEG calibration of the forecast
     (the two further cohorts have one only). Where the smallest weight is above the accepted loss already (``none_within``) the second
     reading leaves the EEG alone: nothing lost, nothing gained. ``never_reached``: spellers whose forecast stays below it at every weight;
  ``sign_and_size``: for every rule with an accepted loss, in how many of the 21 comparisons (seven settings, three accepted losses) more
     letters were lost than accepted, the mean distance whatever its sign, and the mean and largest excess and the largest shortfall;
  ``exact_weight``: letters typed again at exactly the weight that a rule gives a speller, beside those interpolated between the typed
     weights: n-gram spellers with every kind of text, and the two small models (letter frequencies, bigram).

The letters lost with ``reaching`` must be those of ``limit_on_harm.py``. Input: output/intermediate/audit_typed_<group>_<half>.npz and
same_eeg_<group>_<half>.npz.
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

from audit_typed import COUNTING, GROUPS, language_of  # noqa: E402
from audit_weight import AIMS, PERCENT, chosen  # noqa: E402
from authorship.calibration import fit_temperature  # noqa: E402
from authorship.free_text import MEASURES, type_messages  # noqa: E402
from authorship.level_control import last_within, picks, rates  # noqa: E402
from authorship.message_cells import exchange, stored_cells  # noqa: E402
from authorship.provenance import code_provenance, environment, require_pinned_environment  # noqa: E402
from authorship.speller_systems import AMOUNTS, halves, neural_posteriors, scaled, selections, target_indices  # noqa: E402
from limit_on_harm import FORECAST, NAME as LIMIT, OF, SETTINGS, SPELLER_EEG, curves_of, letters_lost  # noqa: E402
from phantom_audit import _json_safe  # noqa: E402
from run_stats import CLUSTER, SEED  # noqa: E402
from share_level import OTHER_TEXTS, WEIGHTS, letter_sets  # noqa: E402

NAME = "weight_choice_digest.json"
RETYPED = (FORECAST, SPELLER_EEG, "fixed_weight", "posterior_entropy_fitted", "disagreement_fitted", "confidence_fitted", "ncf_share_fitted", "three_measures_fitted")
SMALL = "small_models"
# setting: (setting of ``limit_on_harm.py``, group of spellers, text); the group stands first among the spellers of that setting
EXACT = {"first_cohort": ("first_cohort", "ngram", "everyday"), SMALL: ("unseen_models", "low", "everyday"), **{f"{k}|own_letters": (f"{k}|own_letters", "ngram", k) for k in OTHER_TEXTS}}


def at(c, positions) -> np.ndarray:
    """Letters lost and gained, [2, speller, accepted losses], at grid positions [speller, accepted losses]."""
    return np.stack([np.take_along_axis(c[k], positions, 1) for k in ("harm", "gain")])


def said_by(c, rule: str) -> np.ndarray:
    """The forecast of overturned letters on the grid of weights; a cohort with one EEG calibration has one forecast."""
    return c["dial"][rule if rule in c["dial"] else FORECAST]


def pair(x) -> dict:
    return dict(zip(("lost", "gained"), np.asarray(x, float).tolist()))


def both_readings(parts) -> dict:
    """{setting: {forecast: {accepted loss: both readings}}} from the output of ``limit_on_harm.curves_of``."""
    out = {}
    for s, of in parts.items():
        out[s] = {}
        for rule in (FORECAST, SPELLER_EEG):
            found = []
            for c, *_ in of:
                said = said_by(c, rule)
                last = last_within(said, AIMS)
                found.append((at(c, picks(said, AIMS)), np.where(last < 0, 0.0, at(c, np.maximum(last, 0))), last < 0, said[:, -1:] < np.array(AIMS)))
            reaching, within = (np.concatenate(x, 1) for x in list(zip(*found))[:2])
            none, never = (np.concatenate(x) for x in list(zip(*found))[2:])
            out[s][rule] = {a: {"reaching": pair(reaching[:, :, i].mean(1)), "within": pair(within[:, :, i].mean(1)), "spellers": len(none), "none_within": int(none[:, i].sum()),
                                "never_reached": int(never[:, i].sum()), "largest_change": float(np.abs(reaching - within)[0, :, i].max())} for i, a in enumerate(PERCENT)}
    return out


def sign_and_size(lost, aims=AIMS) -> dict:
    """How often and by how much the letters lost [setting, accepted losses] lie above or below the accepted losses."""
    gap = np.asarray(lost, float) - np.asarray(aims)
    more = np.maximum(gap, 0)
    return {"above": int((gap > 0).sum()), "of": int(gap.size), "mean_distance": float(np.abs(gap).mean()), "mean_excess": float(more.mean()),
            "largest_excess": float(more.max()), "largest_shortfall": float(np.maximum(-gap, 0).max())}


def of_every_rule(parts, readings) -> dict:
    """``sign_and_size`` of every rule with an accepted loss, and of the forecast in both readings with either EEG calibration."""
    lost = letters_lost(parts)
    out = {rule: sign_and_size([lost[s]["lost"][rule].mean(0) for s in parts]) for rule in (*OF, SPELLER_EEG)}
    return {**out, **{f"{rule}|within": sign_and_size([[readings[s][rule][a]["within"]["lost"] for a in PERCENT] for s in parts]) for rule in (FORECAST, SPELLER_EEG)}}


def at_chosen_weight(neural, cells, counted, language, order, temperature: float, weights) -> np.ndarray:
    """Letters lost and gained, [amount, weight, participant, 2], among the letters marked in ``counted`` when every amount of EEG in ``neural``
    [amount, letter, symbol] types all messages at weights of its own, ``weights`` [amount, weight]."""
    sums = type_messages(neural, cells.targets, cells.messages, cells.person_code, np.asarray(counted, bool)[None], language.contexts(order), np.asarray(weights, float) / temperature)
    mean = dict(zip(MEASURES, np.moveaxis(rates(sums)[:, :, 0], -1, 0)))
    return np.stack([mean["harm"], mean["correct"] - mean["neural_correct"]], -1)


def speller_parts(group: str, decoder: str, h: str, kinds=None) -> dict:
    """What the spellers of one decoder type in ``audit_typed.typed_half`` when half ``h`` calibrates: the language models, their temperatures
    and for every kind of text (EEG posteriors [amount, letter, symbol], letters, which of them count)."""
    _, _, _, passes, every = GROUPS[group]
    table, language = selections("swlda8"), language_of(group)
    member, people, targets = halves(table), table[CLUSTER].to_numpy(), target_indices(table)
    cells, rng = {k: stored_cells(k, passes, table) for k in every}, np.random.default_rng(SEED)
    counted = {k: letter_sets(c, rng)[COUNTING] for k, c in cells.items()}  # everyday text first: the random division of the main analysis
    own = member == h
    q = np.stack([scaled(rows, fit_temperature(rows[own], targets[own])) for rows in neural_posteriors(decoder)])
    names, out = set(people[~own]), {"language": language, "temperatures": {n: language.temperature(n, table, np.flatnonzero(own)) for n in language.models}}
    for k in kinds or every:
        c = cells[k].of(names)
        out[k] = exchange(q[:, c.rows], c.row_targets, c.targets), c, counted[k][np.isin(cells[k].people, list(names))]
    return out


def positions(c, learned) -> np.ndarray:
    """Grid positions [speller, rule, accepted loss] of the weights that the rules of ``RETYPED`` give."""
    return np.stack([picks(said_by(c, rule), AIMS) if rule == SPELLER_EEG else chosen(c, rule, learned, AIMS) for rule in RETYPED], 1)


def typed_again(job) -> dict:
    """{setting: letters lost and gained [speller, rule x accepted loss, 2]} of one decoder and half; ``weights`` {setting: [speller, rule x accepted
    loss]}. Runs in a process of its own."""
    group, decoder, h, weights = job
    of, out = speller_parts(group, decoder, h, [EXACT[s][2] for s in weights]), {}
    for s, w in weights.items():
        out[s] = np.concatenate([np.nanmean(at_chosen_weight(*of[EXACT[s][2]], of["language"], n, t, mine), 2)
                                 for (n, t), mine in zip(of["temperatures"].items(), w.reshape(-1, len(AMOUNTS), w.shape[1]))])
    return out


def exact_weight(parts, workers: int = 2) -> dict:
    """{setting: {rule: {accepted loss: letters lost and gained typed at the chosen weights and interpolated}}}."""
    read, jobs = {}, []
    for s, (setting, group, _) in EXACT.items():
        for h, (c, learned, _) in zip("AB", parts[setting]):
            j = positions(c, learned).reshape(len(c["harm"]), -1)
            read[s, h] = c["weight"][j], np.moveaxis(at(c, j), 0, -1)
    for group in dict.fromkeys(g for _, g, _ in EXACT.values()):
        decoders = GROUPS[group][1]
        for h in "AB":
            for i, d in enumerate(decoders):
                of = {s: read[s, h][0] for s, (_, g, _) in EXACT.items() if g == group}
                jobs.append((group, d, h, {s: np.split(w, len(decoders))[i] for s, w in of.items()}))
    with ProcessPoolExecutor(workers) as pool:
        found = {job[:3]: x for job, x in zip(jobs, pool.map(typed_again, jobs))}
    out = {}
    for s, (_, group, _) in EXACT.items():
        typed = np.concatenate([found[group, d, h][s] for h in "AB" for d in GROUPS[group][1]]).reshape(-1, len(RETYPED), len(AIMS), 2)
        between = np.concatenate([read[s, h][1] for h in "AB"]).reshape(typed.shape)
        out[s] = {rule: {a: {"typed": pair(typed[:, i, k].mean(0)), "interpolated": pair(between[:, i, k].mean(0)), "largest_change": float(np.abs(typed - between)[:, i, k, 0].max())}
                         for k, a in enumerate(PERCENT)} for i, rule in enumerate(RETYPED)}
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--output", type=Path, default=PROJECT / "output" / NAME)
    parser.add_argument("--allow-unpinned", action="store_true")
    args = parser.parse_args(argv)
    started, pinned = time.time(), require_pinned_environment(allow=args.allow_unpinned)
    parts = curves_of(1)  # no draws are used here
    print(f"curves read, {time.time() - started:.0f} s", flush=True)
    stored, readings = json.loads((PROJECT / "results" / "digests" / LIMIT).read_text())["lost"], both_readings(parts)
    for s in SETTINGS:
        for a in PERCENT:
            if not np.isclose(readings[s][FORECAST][a]["reaching"]["lost"], stored[s][FORECAST][a]["estimate"], atol=1e-12, rtol=0):
                raise ValueError(f"{s}, {a}: these are not the letters lost of limit_on_harm.py")
    digest = {"description": __doc__, "settings": list(SETTINGS), "both_readings": readings, "sign_and_size": of_every_rule(parts, readings), "exact_weight": exact_weight(parts),
              "aims": AIMS, "weights": WEIGHTS.tolist(), "seed": SEED, "pinned_environment": pinned, **code_provenance(), "environment": environment()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(_json_safe(digest), indent=1, sort_keys=True) + "\n")
    if args.output == PROJECT / "output" / NAME:
        shutil.copyfile(args.output, PROJECT / "results" / "digests" / NAME)
    print(f"wrote {args.output} in {time.time() - started:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
