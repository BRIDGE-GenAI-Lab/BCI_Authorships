"""Conversational stopping frontiers: each stopping rule's accuracy against its speed over its whole
threshold range, in the simulated conversational spelling replay.

Every rule (P0, P1, P3v, P2v, P4v, P6v) is replayed at every threshold of ``TAU_GRID`` on the
conversational closed-loop replay (``authorship.replay`` through ``free_composition._replay_cell``) of the
headline decoder's static-collection selections, under immediate correction, with:

* draws keyed by (pass, participant, message, position, attempt): every rule and threshold sees the
  same recording for the same attempt. Across characters the draws are with replacement (a recording can
  serve several characters); within one character's retries a recording is never reused. Keyed cells are
  compared only with keyed cells: references P0 and P1 and the transferred points are keyed too;
* each participant's own out-of-fold prior temperature (``free_composition.out_of_fold_temperature_record``)
  and the partial-flash temperatures the copy-spelling choices were made under (dynamic-stopping digest);
* after a cap failure (a character still wrong at its 20th attempt) the character is delivered wrong and
  the language model continues from the correct prefix, so every context is a correct prefix. All of
  them are scored before the replay (``prescore``), and the replay reads them from a cache that cannot
  score: a context outside it stops the run. The cap failures are counted per rule and threshold.

The second parameter of P2v (tau_n), P4v (kappa) and P6v (delta) is held at each participant's fold's
copy-spelling choice: the nested choices of the dynamic-stopping digest, and for P6v the fixed-fold
choices of the stopping-arms digest, whose folds must be the same.

Readouts, on each rule's curve of flashes per attempt against accuracy per attempt (participant-weighted):

(a) ``accuracy_at_P1_flashes``: the curve read at P1's flash count, the mean flashes per attempt of P1 at
    its copy-spelling thresholds (its transferred point, on the same keyed draws and context);
(b) ``flashes_at_P0_accuracy``: the curve read at P0's accuracy per attempt at its transferred point;
(c) ``min_seconds_per_character``: in each participant fold, the threshold with the lowest mean seconds
    per delivered character over the other folds' participants, read on the fold's own participants.

Each is set against P1 and P0 as a paired contrast. Intervals: 2,000 participant-cluster replicates (the
``run_stats`` draws, seed 20260726); in each, the targets, the curves, the interpolation and the threshold
choices are computed again on the drawn participants. A reading interpolates linearly between the two
thresholds that bracket the target, at the first crossing in threshold order; a target outside the curve
is not read and is never extrapolated. A readout or contrast is reported only when its point estimate is
read and at least 1,900 of the 2,000 replicates reach its target.

Transferred points: each rule at its copy-spelling per-participant parameters, keyed, under both context
modes after a cap: the correct prefix, and the emitted text as in the full closed loop (new contexts are
scored on demand; the 5-gram does that on the CPU, the reference prior needs its GPU scorer).

Subcommands:

``prescore``  every correct prefix of the conversational assignment, from the prior's caches. The 5-gram
              scores the ones its caches lack on the CPU. The reference prior is never scored here: its
              prefixes ending in a space come from the word-boundary cache, the others from the
              first-character caches (identical under both projections), and a missing one is refused.
``replay``    ``--part frontier`` (rule x threshold x pass) or ``--part transferred`` (rule x context mode x
              pass), one parquet of compact rows per cell and pass, resumable; several processes can take
              disjoint ``--rules``.
``digest``    curves, targets, readouts, contrasts, transferred points and checks of one prior, merged
              into the digest under that prior's name; the other prior's blocks are left as they are, so
              the reference prior is added later without rerunning the 5-gram.

Example (GPU host, staged code folder, pinned environment, BLAS threads 1; RUN is the run folder and PY the
interpreter of the pinned environment):

    OUT=$RUN/out/f7/ngram5_kn
    COMMON="--prior ngram5_kn --temperatures $RUN/out/fc/temperatures.json"
    nice -n 19 $PY scripts/conversational_frontiers.py prescore $COMMON --out-dir $OUT \\
        --seed-prior-cache $RUN/out/fcs/strict/prior_cache__ngram5_kn.parquet \\
        --seed-prior-cache $RUN/out/fc/cells/prior_cache__ngram5_kn.parquet \\
        --seed-prior-cache $RUN/out/fc/cells_secondary/prior_cache__ngram5_kn.parquet
    nice -n 19 $PY scripts/conversational_frontiers.py replay $COMMON --out-dir $OUT --part frontier \\
        --rules P0,P1 --passes 5 --prior-cache $OUT/prefix_cache__ngram5_kn.parquet
    nice -n 19 $PY scripts/conversational_frontiers.py replay $COMMON --out-dir $OUT --part transferred \\
        --rules P0,P1,P3v,P2v,P4v,P6v --context-modes correct_prefix,emitted --passes 5 \\
        --prior-cache $OUT/prefix_cache__ngram5_kn.parquet \\
        --seed-prior-cache $RUN/out/fcs/strict/prior_cache__ngram5_kn.parquet
    nice -n 19 $PY scripts/conversational_frontiers.py digest $COMMON --out-dir $OUT --passes 5 \\
        --prior-cache $OUT/prefix_cache__ngram5_kn.parquet --digest output/conversational_frontier_digest.json

The reference prior (after ``score_word_boundary_prefixes.py``): ``prescore --prior Qwen/Qwen2.5-32B
--word-boundary-cache .../g1/prior_cache_wb.parquet --first-character-cache <the replay's prior caches>
--first-character-cache .../g1/prior_cache_fc_missing.parquet``, then ``replay`` and ``digest`` with
``--passes 2`` and ``--context-modes correct_prefix``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "scripts"))

import free_composition as fc  # noqa: E402
from authorship.provenance import (  # noqa: E402
    OVERRIDE_FLAG,
    code_provenance,
    environment,
    head_commit,
    require_pinned_environment,
    sha256_file,
)
from authorship.replay import CLUSTER, MAX_ATTEMPTS, PriorCache, StoppingRule  # noqa: E402
from authorship.sequential import PartialTemperatures  # noqa: E402
from authorship.validity import STATIC_CELLS  # noqa: E402
from run_stats import N_BOOTSTRAP, SEED  # noqa: E402
from score_word_boundary_prefixes import correct_prefixes  # noqa: E402

KIND = "conversational_stopping_frontier"
TARGET_SET = "conversational"
POLICY = "immediate"
DRAW_KEYING = "keyed"
CAP_CONTEXT = "correct_prefix"
TEMPERATURE_MODE = "out_of_fold"
CONTEXT_MODES = ("correct_prefix", "emitted")
TAU_GRID = (0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 0.97, 0.99)
RULES = ("P0", "P1", "P3v", "P2v", "P4v", "P6v")
REFERENCES = ("P1", "P0")
# the second parameter of a rule, held at each participant's fold's copy-spelling choice
SECOND_PARAMETER = {"P2v": "tau_n", "P4v": "kappa", "P6v": "delta"}
DYNAMIC_STOPPING_RULES = ("P0", "P1", "P3v", "P2v", "P4v")
STOPPING_ARMS_RULES = ("P6v",)
ARMS_SCHEME = "fixed_folds"
READOUTS = ("accuracy_at_P1_flashes", "flashes_at_P0_accuracy", "min_seconds_per_character")
# a readout is reported when at least this many of the 2,000 replicates reach its target (95%)
REACH_SHARE = 0.95
MIN_REPLICATES_REACHING = int(np.ceil(REACH_SHARE * N_BOOTSTRAP))
DECODER = "swlda8"
REFERENCE_PRIOR = "Qwen/Qwen2.5-32B"
NGRAM_PRIOR = "ngram5_kn"
NGRAM_META = {"prior": NGRAM_PRIOR, "order": 5, "corpus": "brown"}
# the reference prior is read under both projections; the first-character block has its own key in the digest
PROJECTIONS = ("word_boundary", "first_character")
FIRST_CHARACTER_KEY_SUFFIX = " (first-character)"
# a frontier replayed with the emitted text left in the context after a cap failure has its own key
EMITTED_KEY_SUFFIX = " (emitted context)"
# the static-collection part of the conversational assignment of the stored stopping cells
STORED_STOPPING_ASSIGNMENT_SHA256 = "52ea041a63ca7bf67885d6cda8e0e0688efe4ef6d211db0fb278bf2f4592593a"
METADATA_KEY = b"conversational_frontiers"
RESCORE_SAMPLE = 200
RECORDING = ["source_relative_path", "source_trial_number", "relabeled"]
COMPACT_COLUMNS = [
    "pass_index", "participant", "message_id", "message_length", "position", "attempt", "decision", "target",
    "emitted", "correct", "neural_correct", "phantom_agreement", "prior_capture", "n_flashes", "capped",
    "prior_hastened", "neural_fallback", "deleted", "final", "correction_capped", "selections",
    "source_relative_path", "source_trial_number", "relabeled", "context_correct", "draw_key",
]
VALUE_COLUMNS = ("flashes_per_attempt", "accuracy_per_attempt", "seconds_per_delivered_character")
PASS_SPECIFIC = ("code_sha", "finished", "seconds", "n_rows", "cap_failures", "new_contexts")

DESCRIPTION = (
    "Conversational stopping frontiers: P0, P1, P3v, P2v, P4v and P6v replayed over the threshold grid in the "
    "simulated conversational spelling replay (headline decoder, static-collection selections, immediate "
    "correction, keyed draws, each participant's out-of-fold prior temperature, the correct prefix after a cap "
    "failure), with readouts at matched speed and matched accuracy against P1 and P0, the minimum seconds per "
    "delivered character with the threshold chosen on training participants, and the copy-spelling threshold "
    "points under both context modes"
)
DEFINITIONS = {
    "draws": (
        "each recording is drawn by a generator seeded from (pass, participant, message, position, attempt), so "
        "every rule and threshold sees the same recording for the same attempt; across characters the draws are "
        "with replacement (one recording can serve several characters), within a character's retries a recording "
        "is never reused. Under immediate correction keyed draws raise per-attempt accuracy against the stored "
        "stream draws (a retry does not use up a good recording); how far is in stream_reference. Every readout and "
        "contrast is keyed against keyed"
    ),
    "context_scope": (
        "curves, targets, readouts and contrasts are all under the correct prefix after a cap failure. This mode "
        "favours the rules with many cap failures, P1 above all, whose wrong symbols would otherwise enter the "
        "context and block further characters; transferred_points.<prior>.<rule>.emitted_minus_correct_prefix gives "
        "each rule's change under the emitted context at its copy-spelling thresholds; frontier_context names "
        "the block replayed under the emitted context"
    ),
    "grid_floor": (
        "the lowest threshold of the grid is 0.50 and the grid was not extended. A rule whose fastest point (tau "
        "0.50) is slower than P1's flash count does not reach readout (a). In readout (c), tau_at_grid_floor_share "
        "is the share of all fold choices over the 2,000 replicates that fell on 0.50, and "
        "tau_at_grid_floor_folds_point the number of folds whose point-estimate choice did; where they are high the "
        "rule's seconds per delivered character were still falling at the floor, so its minimum and its contrasts "
        "hold for thresholds of at least 0.50 only"
    ),
    "frontier_context": (
        "a block keyed '<prior> (emitted context)' is the same frontier (rules, grid, keyed draws, temperatures, "
        "readouts, bootstrap) replayed with the emitted wrong symbol left in the context after a cap failure, as in "
        "the full closed loop, its misses scored on demand; its targets are P1's and P0's transferred points under "
        "the emitted context. A block without that suffix is the correct-prefix frontier"
    ),
    "stream_reference": (
        "the keyed transferred points beside the stored stream-draw cells of the same rule, as levels and per-"
        "participant differences that are unpaired by draw; each entry names the projection of both sides and the "
        "stored cell's prior temperature, and its note says what the difference mixes"
    ),
    "context_after_cap": (
        "correct_prefix: a character still wrong at its 20th attempt is delivered wrong and the language model "
        "continues from the correct prefix, so every context is a correct prefix; emitted: the wrong symbol enters "
        "the context, as in the full closed loop"
    ),
    "temperatures": (
        "each participant's own out-of-fold prior temperature (its t_lm_used); the partial-flash neural "
        "temperatures of the dynamic-stopping digest, under which the copy-spelling choices were made"
    ),
    "second_parameter": (
        "tau_n (P2v), kappa (P4v) and delta in bits (P6v) held at each participant's fold's copy-spelling choice"
    ),
    "flashes_per_attempt": "participant mean of the commit flash over every emission attempt, retries included",
    "accuracy_per_attempt": "participant mean of the share of emission attempts that emitted the target character",
    "seconds_per_delivered_character": (
        "per message, (commit flashes x 0.25 s + 3.5 s pause) x selections summed over its attempts, a deleted "
        "attempt paying for its deletion, divided by the characters delivered (every character of the message, "
        "a cap failure delivered wrong); participant mean over messages and passes; language-model inference "
        "time excluded"
    ),
    "cap_failures": "characters still wrong at the 20th attempt, summed over participants and passes",
    "delivered_accuracy": "participant mean of the share of delivered characters that are the target character",
    "participant_weighting": "every point is the mean of per-participant values (each participant's rows over all passes)",
    "accuracy_at_P1_flashes": (
        "the rule's curve (thresholds in order) read at P1's mean flashes per attempt at its copy-spelling "
        "thresholds (transferred point, correct prefix), by linear interpolation between the bracketing thresholds"
    ),
    "flashes_at_P0_accuracy": (
        "the rule's curve read at P0's accuracy per attempt at its copy-spelling threshold (transferred point, "
        "correct prefix), flashes interpolated against accuracy"
    ),
    "min_seconds_per_character": (
        "per participant fold of the copy-spelling choices, the grid threshold with the lowest mean seconds per "
        "delivered character over the other folds' participants (the lower threshold on a tie), read on the "
        "fold's own participants; the mean over every participant at its own fold's threshold"
    ),
    "interpolation": (
        "first crossing in threshold order: a point equal to the target is read as it is; otherwise the first pair "
        "of consecutive thresholds whose values bracket the target; a target outside the curve is not read "
        "(never extrapolated)"
    ),
    "intervals": (
        "2,000 participant-cluster replicates (run_stats draws, seed 20260726; a participant drawn twice counts "
        "twice); in each replicate the targets, the curves, the interpolation and the fold threshold choices are "
        "computed again on the drawn participants, each keeping its fold; percentile 2.5 to 97.5 over the "
        "replicates that reach the target"
    ),
    "reported": "a readout or contrast is reported when its point estimate is read and at least 1,900 of 2,000 replicates reach its target",
    "contrasts": "rule minus reference (P1 or P0) at the same target, paired: both read in the same replicate",
    "transferred_points": (
        "each rule at its copy-spelling per-participant parameters, keyed draws, under both context modes after a "
        "cap; emitted_minus_correct_prefix is the paired participant difference"
    ),
}


# ---------------------------------------------------------------- small helpers


def log(message: str) -> None:
    print(f"[{fc.now_eastern()}] {message}", flush=True)


def _json_sha(value) -> str:
    return hashlib.sha256(json.dumps(fc._jsonable(value), sort_keys=True).encode()).hexdigest()


def _input_name(path: Path) -> str:
    """A file's name in a digest: relative to the project when it lies inside it, else folder/file."""
    path = Path(path)
    try:
        return path.resolve().relative_to(PROJECT.resolve()).as_posix()
    except ValueError:
        return f"{path.resolve().parent.name}/{path.name}"


def _split(value: Optional[str]) -> Tuple[str, ...]:
    return tuple(item for item in (value or "").split(",") if item)


def _tau_key(tau: float) -> str:
    return f"{tau:.2f}"


# ---------------------------------------------------------------- the setup of one prior


@dataclass
class Setup:
    """Everything a replay cell of one prior needs: the static-collection records and their share of the
    conversational assignment, the partial-flash temperatures, each participant's prior temperature, the
    copy-spelling parameters of every rule and each participant's fold."""

    prior: str
    prior_meta: dict
    decoder: str
    records: pd.DataFrame
    assigned: list
    partial: PartialTemperatures
    prior_temperature: Dict[str, float]
    parameters: Dict[str, Dict[str, dict]]
    folds: Dict[str, int]
    inputs: Dict[str, str] = field(default_factory=dict)
    notes: dict = field(default_factory=dict)


def rule_parameters(dynamic: dict, arms: dict, decoder: str, prior: str, participants: Sequence[str]):
    """Each participant's copy-spelling parameters of every rule, its fold, and a consistency record.

    P0, P1, P3v, P2v and P4v come from the dynamic-stopping digest's nested choices
    (``nested.<decoder>.<prior>.choices_true_context.<rule>.by_participant``); P6v from the stopping-arms
    digest's fixed-fold choices (``arms.<prior>.choices_true_context.fixed_folds.P6v.by_fold``), mapped to the
    participants by that digest's folds, which must be the dynamic-stopping folds. The stopping-arms choices
    of the other rules are compared with the dynamic-stopping ones and the result recorded.
    """
    try:
        choices = dynamic["nested"][decoder][prior]["choices_true_context"]
    except KeyError as error:
        raise SystemExit(f"the dynamic-stopping digest has no nested choices of {decoder!r} under {prior!r}") from error
    try:
        arm = arms["arms"][prior]
        arm_folds = arm["folds"]
        fixed = arm["choices_true_context"][ARMS_SCHEME]
    except KeyError as error:
        raise SystemExit(f"the stopping-arms digest has no {ARMS_SCHEME} choices under {prior!r}") from error
    parameters: Dict[str, Dict[str, dict]] = {}
    folds: Dict[str, int] = {}
    for rule in DYNAMIC_STOPPING_RULES:
        if rule not in choices:
            raise SystemExit(f"the dynamic-stopping digest has no nested choice of {rule}")
        by_participant = choices[rule]["by_participant"]
        parameters[rule] = {}
        for participant in participants:
            if participant not in by_participant:
                raise SystemExit(f"no nested choice of {rule} for participant {participant!r}")
            chosen = by_participant[participant]
            entry = {"fold": int(chosen["fold"]), "tau": float(chosen["tau"])}
            if rule in SECOND_PARAMETER:
                name = SECOND_PARAMETER[rule]
                if chosen.get(name) is None:
                    raise SystemExit(f"the nested choice of {rule} for {participant!r} has no {name}")
                entry[name] = float(chosen[name])
            parameters[rule][participant] = entry
            if folds.setdefault(participant, entry["fold"]) != entry["fold"]:
                raise SystemExit(f"participant {participant!r} sits in two folds of the nested choices")
    for participant in participants:
        if participant not in arm_folds or int(arm_folds[participant]) != folds[participant]:
            raise SystemExit(
                f"the stopping-arms digest puts {participant!r} in fold {arm_folds.get(participant)}, the "
                f"dynamic-stopping digest in fold {folds[participant]}"
            )
    for rule in STOPPING_ARMS_RULES:
        if rule not in fixed:
            raise SystemExit(f"the stopping-arms digest has no {ARMS_SCHEME} choice of {rule}")
        by_fold = {int(entry["fold"]): entry for entry in fixed[rule]["by_fold"]}
        name = SECOND_PARAMETER[rule]
        parameters[rule] = {}
        for participant in participants:
            entry = by_fold.get(folds[participant])
            if entry is None or entry.get(name) is None:
                raise SystemExit(f"the stopping-arms digest has no {rule} choice with {name} for fold {folds[participant]}")
            parameters[rule][participant] = {"fold": folds[participant], "tau": float(entry["tau"]), name: float(entry[name])}
    disagreements = []
    for rule in DYNAMIC_STOPPING_RULES:
        if rule not in fixed:
            continue
        by_fold = {int(entry["fold"]): entry for entry in fixed[rule]["by_fold"]}
        for participant in participants:
            entry, wanted = by_fold.get(folds[participant]), parameters[rule][participant]
            if entry is None or any(entry.get(key) is None or float(entry[key]) != value
                                    for key, value in wanted.items() if key != "fold"):
                disagreements.append(f"{rule}:{participant}")
    check = {
        "stopping_arms_scheme": ARMS_SCHEME,
        "stopping_arms_agrees_with_dynamic_stopping": not disagreements,
        "n_disagreements": len(disagreements),
        "disagreements": disagreements[:10],
        "folds_equal": True,
    }
    return parameters, folds, check


def parameter_summary(parameters: Dict[str, Dict[str, dict]]) -> dict:
    """{rule: {parameter: {value: participants}, "by_fold": {fold: {parameter: value}}}}."""
    out = {}
    for rule, by_participant in parameters.items():
        counts: Dict[str, Dict[str, int]] = {}
        by_fold: Dict[str, dict] = {}
        for chosen in by_participant.values():
            for key, value in chosen.items():
                if key == "fold":
                    continue
                counts.setdefault(key, {})
                counts[key][f"{value:g}"] = counts[key].get(f"{value:g}", 0) + 1
            by_fold[str(chosen["fold"])] = {key: value for key, value in chosen.items() if key != "fold"}
        out[rule] = {**{key: dict(sorted(value.items())) for key, value in counts.items()},
                     "by_fold": dict(sorted(by_fold.items()))}
    return out


def _stopping_rule(rule: str, tau: float, chosen: dict) -> StoppingRule:
    base, fallback = (rule[:-1], "neural") if rule.endswith("v") else (rule, "fused")
    extra = {}
    if rule in SECOND_PARAMETER:
        name = SECOND_PARAMETER[rule]
        if chosen.get(name) is None:
            raise SystemExit(f"rule {rule} needs {name}; a participant's choice has none")
        extra[name] = float(chosen[name])
    return StoppingRule(rule=base, tau=float(tau), cap_fallback=fallback, **extra)


def frontier_stopping(parameters: Dict[str, Dict[str, dict]], rule: str, tau: float) -> Dict[str, StoppingRule]:
    """Every participant's rule at threshold ``tau``, its second parameter at its fold's choice."""
    return {participant: _stopping_rule(rule, tau, chosen) for participant, chosen in parameters[rule].items()}


def transferred_stopping(parameters: Dict[str, Dict[str, dict]], rule: str) -> Dict[str, StoppingRule]:
    """Every participant's rule at its fold's copy-spelling parameters."""
    return {participant: _stopping_rule(rule, chosen["tau"], chosen) for participant, chosen in parameters[rule].items()}


def load_setup(arguments, prior_meta: dict) -> Setup:
    """The setup of ``arguments.prior`` from the study files, with its reproduction checks."""
    records = fc._read_records(arguments.flash_records)
    everyone = sorted(records[CLUSTER].unique())
    targets, corpora = fc.load_targets(arguments.corpora, None, [TARGET_SET])
    full = fc.assign(TARGET_SET, targets[TARGET_SET], everyone, fc.CHARACTERS_PER_PARTICIPANT)
    static_records = fc._static(records, STATIC_CELLS)
    static = set(static_records[CLUSTER])
    assigned = [entry for entry in full if entry[0] in static]
    assignment_sha = fc._assignment_digest(assigned)
    if arguments.expect_assignment_sha256 and assignment_sha != arguments.expect_assignment_sha256:
        raise SystemExit(f"the static-collection assignment has SHA-256 {assignment_sha}, not {arguments.expect_assignment_sha256}")
    participants = sorted(static)
    dynamic = json.loads(Path(arguments.dynamic_stopping_digest).read_text(encoding="utf-8"))
    arms = json.loads(Path(arguments.stopping_arms_digest).read_text(encoding="utf-8"))
    parameters, folds, agreement = rule_parameters(dynamic, arms, arguments.decoder, arguments.prior, participants)
    record = (dynamic.get("calibration") or {}).get(arguments.decoder)
    if not record or "fold_temperatures_by_bin" not in record:
        raise SystemExit(f"the dynamic-stopping digest has no partial-flash calibration of {arguments.decoder!r}")
    partial = fc.partial_temperatures_from_record(record)
    temperatures = json.loads(Path(arguments.temperatures).read_text(encoding="utf-8"))
    out_of_fold = fc.out_of_fold_temperature_record(
        arguments.prior, {arguments.decoder: arguments.selections}, arguments.priors, temperatures.get("neural", {})
    )
    missing = sorted(set(participants) - set(out_of_fold["prior"]))
    if missing:
        raise SystemExit(f"no out-of-fold prior temperature for {missing[:5]}")
    prior_temperature = {participant: float(out_of_fold["prior"][participant]) for participant in participants}
    temperature_check = None
    if arguments.check_temperatures_against:
        stored = fc.read_settings(arguments.check_temperatures_against).get("prior_temperature")
        if not isinstance(stored, dict):
            raise SystemExit(f"{arguments.check_temperatures_against} records no per-participant prior temperature")
        difference = max(abs(float(stored[p]) - value) for p, value in prior_temperature.items())
        if difference != 0.0:
            raise SystemExit(f"the out-of-fold prior temperatures differ from the stored strict cells by {difference}")
        temperature_check = {"against": _input_name(arguments.check_temperatures_against), "max_abs_difference": difference,
                             "n_participants": len(prior_temperature)}
    inputs = {_input_name(path): sha256_file(Path(path)) for path in (
        arguments.flash_records, arguments.selections, arguments.priors, arguments.temperatures,
        arguments.dynamic_stopping_digest, arguments.stopping_arms_digest)}
    inputs.update({_input_name(Path(entry["path"])): entry["sha256"] for entry in corpora.values() if "sha256" in entry})
    notes = {
        "records_sha256": sha256_file(Path(arguments.flash_records)),
        "n_participants_in_records": len(everyone),
        "n_participants": len(participants),
        "n_messages": len(assigned),
        "n_characters": int(sum(len(text) for _, _, text in assigned)),
        "assignment_sha256": assignment_sha,
        "full_assignment_sha256": fc._assignment_digest(full),
        "rule_parameter_check": agreement,
        "out_of_fold_temperatures": {
            "values": sorted({round(value, 6) for value in prior_temperature.values()}),
            "source": out_of_fold["source"],
            "check_against_stored_strict_cells": temperature_check,
        },
        "partial_flash_temperatures": {"source": "dynamic-stopping digest, calibration." + arguments.decoder,
                                       "sha256": _json_sha(record)},
    }
    return Setup(prior=arguments.prior, prior_meta=prior_meta, decoder=arguments.decoder, records=static_records,
                 assigned=assigned, partial=partial, prior_temperature=prior_temperature, parameters=parameters,
                 folds=folds, inputs=inputs, notes=notes)


# ---------------------------------------------------------------- projections of the reference prior


def resolve_projection(prior: str, projection: Optional[str]) -> Optional[str]:
    """The projection a run reads: the reference prior's is word-boundary unless first-character is named; the
    5-gram, a character model, has none."""
    if prior == NGRAM_PRIOR:
        if projection is not None:
            raise SystemExit("the 5-gram is a character model; it has no projection")
        return None
    if projection is None:
        return "word_boundary"
    if projection not in PROJECTIONS:
        raise SystemExit(f"projection must be one of {PROJECTIONS}, got {projection!r}")
    return projection


def digest_key(prior: str, projection: Optional[str], context: str = CAP_CONTEXT) -> str:
    """The digest key of a block: the prior's name, with " (first-character)" for that projection and
    " (emitted context)" for a frontier replayed with the emitted text in the context after a cap failure."""
    return (prior + (FIRST_CHARACTER_KEY_SUFFIX if projection == "first_character" else "")
            + (EMITTED_KEY_SUFFIX if context == "emitted" else ""))


def parse_taus(value: str) -> Tuple[float, ...]:
    """Thresholds of the grid named on the command line (a subset for one process); others are refused."""
    taus = []
    for item in _split(value):
        matches = [tau for tau in TAU_GRID if np.isclose(tau, float(item), rtol=0.0, atol=1e-9)]
        if not matches:
            raise SystemExit(f"{item} is not a threshold of the grid {TAU_GRID}")
        taus.append(matches[0])
    return tuple(taus)


def file_tag(prior: str, projection: Optional[str]) -> str:
    return fc.tag(prior) + ("__first_character" if projection == "first_character" else "")


def require_projection(prior_meta: Mapping, prior: str, projection: Optional[str]) -> None:
    """Stop unless the prefix cache was scored with the prior and projection the run names."""
    if prior_meta.get("prior") != prior:
        raise SystemExit(f"the prefix cache holds the prior {prior_meta.get('prior')!r}, not {prior!r}")
    if projection is None:
        return
    word_boundary = bool(prior_meta.get(fc.WORD_BOUNDARY_KEY))
    if word_boundary != (projection == "word_boundary"):
        raise SystemExit(f"the prefix cache was scored with the {'word-boundary' if word_boundary else 'first-character'} "
                         f"projection, not {projection.replace('_', '-')}")


def first_character_prefix_cache(prefixes: Sequence[str], paths: Sequence[Path]) -> Tuple[Dict[str, np.ndarray], dict, dict]:
    """The reference prior of every correct prefix under the first-character projection, from caches only (the
    replay's prior caches and the scores of the prefixes they lack). Every cache must carry one meta without the
    word-boundary key; a prefix with no score is refused. A prefix that does not end in a space has the same
    score under the word-boundary projection (``reference_prefix_cache`` takes it from these caches)."""
    merged: Dict[str, np.ndarray] = {}
    meta: Optional[dict] = None
    for path in paths:
        rows, found = _load_cache_any(path)
        if found.get(fc.WORD_BOUNDARY_KEY):
            raise SystemExit(f"{Path(path).name} is a word-boundary cache; the first-character block takes none")
        if meta is not None and found != meta:
            raise SystemExit(f"{Path(path).name} was scored with {found}, the other caches with {meta}")
        meta = found
        for context, row in rows.items():
            if context in merged and not np.array_equal(merged[context], row):
                raise SystemExit(f"the first-character caches disagree on context {context!r}")
            merged[context] = row
    missing = [context for context in dict.fromkeys(prefixes) if context not in merged]
    if missing:
        raise SystemExit(f"{len(missing)} correct prefixes have no first-character score: {missing[:10]!r}")
    composite = {context: merged[context] for context in dict.fromkeys(prefixes)}
    spaced = sum(context.endswith(" ") for context in composite)
    return composite, meta or {}, {"n_prefixes": len(composite), "n_from_first_character_caches": len(composite),
                                   "n_ending_in_space": int(spaced), "n_missing": 0}


# ---------------------------------------------------------------- prior caches


def _load_cache_any(path: Path) -> Tuple[Dict[str, np.ndarray], dict]:
    """A prior cache and the meta it was scored with."""
    import pyarrow.parquet as pq

    path = Path(path)
    if not path.exists():
        raise SystemExit(f"prior cache {path} not found")
    stored = json.loads((pq.read_schema(path).metadata or {}).get(b"free_composition", b"{}").decode())
    meta = stored.get("prior_meta") or {}
    return fc.load_prior_cache(path, meta), meta


def _save_cache(path: Path, contexts: Mapping[str, np.ndarray], meta: dict) -> None:
    holder = PriorCache(None)
    holder.cache.update({context: np.asarray(row, dtype=float) for context, row in contexts.items()})
    fc.save_prior_cache(path, holder, meta)


def reference_prefix_cache(prefixes: Sequence[str], first_character_paths: Sequence[Path], word_boundary_path: Path,
                           word_boundary_meta: dict) -> Tuple[Dict[str, np.ndarray], dict]:
    """The reference prior of every correct prefix under the word-boundary projection, from caches only.

    A prefix ending in a space comes from the word-boundary cache (scored with ``word_boundary_meta``) and
    from nowhere else; any other prefix comes from the first-character caches (the same meta less the
    word-boundary key), which score it identically. A prefix with no score is refused, never filled in.
    """
    base = {key: value for key, value in word_boundary_meta.items() if key != fc.WORD_BOUNDARY_KEY}
    first: Dict[str, np.ndarray] = {}
    for path in first_character_paths:
        if not Path(path).exists():
            raise SystemExit(f"prior cache {path} not found")
        for context, row in fc.load_prior_cache(Path(path), base).items():
            if context in first and not np.array_equal(first[context], row):
                raise SystemExit(f"the first-character caches disagree on context {context!r}")
            first[context] = row
    if not Path(word_boundary_path).exists():
        raise SystemExit(f"word-boundary cache {word_boundary_path} not found")
    word_boundary = fc.load_prior_cache(Path(word_boundary_path), word_boundary_meta)
    composite: Dict[str, np.ndarray] = {}
    missing: List[str] = []
    for context in dict.fromkeys(prefixes):
        source = word_boundary if context.endswith(" ") else first
        if context in source:
            composite[context] = source[context]
        else:
            missing.append(context)
    if missing:
        raise SystemExit(
            f"{len(missing)} correct prefixes have no score under the word-boundary projection "
            f"(a prefix ending in a space must come from the word-boundary cache): {missing[:10]!r}"
        )
    spaced = sum(context.endswith(" ") for context in composite)
    return composite, {"n_prefixes": len(composite), "n_from_word_boundary_cache": int(spaced),
                       "n_from_first_character_caches": int(len(composite) - spaced), "n_missing": 0}


def prescore(arguments) -> None:
    """Every correct prefix of the conversational assignment in one read-only cache for the replay."""
    started = time.time()
    projection = resolve_projection(arguments.prior, arguments.projection)
    records = pd.read_parquet(arguments.flash_records, columns=["study", CLUSTER, "condition"])
    everyone = sorted(records[CLUSTER].unique())
    static = set(fc._static(records, STATIC_CELLS)[CLUSTER])
    targets, _ = fc.load_targets(arguments.corpora, None, [TARGET_SET])
    full = fc.assign(TARGET_SET, targets[TARGET_SET], everyone, fc.CHARACTERS_PER_PARTICIPANT)
    prefixes = correct_prefixes([text for _, _, text in full])
    static_prefixes = correct_prefixes([text for participant, _, text in full if participant in static])
    out_dir = Path(arguments.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report: dict = {
        "prior": arguments.prior,
        "code_sha": head_commit(),
        "full_assignment_sha256": fc._assignment_digest(full),
        "n_correct_prefixes": len(prefixes),
        "n_correct_prefixes_static_participants": len(static_prefixes),
        "n_ending_in_space": int(sum(prefix.endswith(" ") for prefix in prefixes)),
    }
    if arguments.prior == NGRAM_PRIOR:
        seeded = fc.seed_prior_cache(arguments.seed_prior_cache, NGRAM_META)
        missing = [prefix for prefix in prefixes if prefix not in seeded]
        log(f"{len(prefixes)} correct prefixes; {len(prefixes) - len(missing)} in the seed caches, {len(missing)} to score")
        scorer, meta = fc.ngram_prior_batch_fn()
        if meta != NGRAM_META:
            raise SystemExit(f"the 5-gram scorer's meta {meta} is not {NGRAM_META}")
        # the scorer reproduces what the seed caches hold before it fills anything in
        cached = sorted(prefix for prefix in prefixes if prefix in seeded)
        rng = np.random.default_rng(fc.SAMPLE_SEED)
        sample = sorted(cached[int(k)] for k in rng.choice(len(cached), size=min(RESCORE_SAMPLE, len(cached)), replace=False))
        fresh = np.asarray(scorer(sample), dtype=float)
        largest = float(np.max(np.abs(fresh - np.stack([seeded[context] for context in sample])))) if sample else 0.0
        if largest != 0.0:
            raise SystemExit(f"the 5-gram scorer does not reproduce the seed caches (largest difference {largest})")
        new = dict(zip(missing, np.asarray(scorer(missing), dtype=float))) if missing else {}
        cache = {prefix: (seeded[prefix] if prefix in seeded else new[prefix]) for prefix in prefixes}
        report.update(
            seed_caches=[{"file": _input_name(path), "sha256": sha256_file(Path(path))} for path in arguments.seed_prior_cache],
            n_from_seed_caches=len(prefixes) - len(missing),
            n_scored_now=len(missing),
            n_scored_now_static_participants=int(len(set(missing) & set(static_prefixes))),
            scored_now=missing,
            rescore_check={"n_contexts": len(sample), "max_abs_difference": largest},
        )
        if arguments.compare_with:
            other = pd.read_parquet(arguments.compare_with)
            other_rows = dict(zip(other["context"].astype(str), other["p_lm"]))
            common = sorted(set(other_rows) & set(new))
            report["compared_with"] = {
                "file": _input_name(arguments.compare_with),
                "sha256": sha256_file(Path(arguments.compare_with)),
                "n_contexts": len(other_rows),
                "same_contexts": set(other_rows) == set(new),
                "max_abs_difference": float(max((np.max(np.abs(np.asarray(other_rows[c], dtype=float) - new[c])) for c in common), default=0.0)),
            }
        meta = NGRAM_META
    elif projection == "first_character":
        cache, meta, composite = first_character_prefix_cache(prefixes, arguments.first_character_cache)
        if meta.get("prior") != arguments.prior:
            raise SystemExit(f"the first-character caches hold {meta.get('prior')!r}, not {arguments.prior!r}")
        report.update(composite, projection=projection,
                      first_character_caches=[{"file": _input_name(path), "sha256": sha256_file(Path(path))}
                                              for path in arguments.first_character_cache])
    else:
        if not arguments.word_boundary_cache:
            raise SystemExit("the reference prior's prefixes come from caches only: give --word-boundary-cache and --first-character-cache")
        _, word_boundary_meta = _load_cache_any(arguments.word_boundary_cache)
        if not word_boundary_meta.get(fc.WORD_BOUNDARY_KEY) or word_boundary_meta.get("prior") != arguments.prior:
            raise SystemExit(f"{arguments.word_boundary_cache} is not a word-boundary cache of {arguments.prior!r}")
        cache, composite = reference_prefix_cache(prefixes, arguments.first_character_cache, arguments.word_boundary_cache,
                                                  word_boundary_meta)
        report.update(composite, projection=projection, word_boundary_cache={"file": _input_name(arguments.word_boundary_cache),
                                                      "sha256": sha256_file(Path(arguments.word_boundary_cache))},
                      first_character_caches=[{"file": _input_name(path), "sha256": sha256_file(Path(path))}
                                              for path in arguments.first_character_cache])
        meta = word_boundary_meta
    path = out_dir / f"prefix_cache__{file_tag(arguments.prior, projection)}.parquet"
    _save_cache(path, cache, meta)
    report.update(prior_meta=meta, cache={"file": path.name, "sha256": sha256_file(path), "n_contexts": len(cache)},
                  finished=fc.now_eastern(), seconds=round(time.time() - started, 1))
    fc._write_json(out_dir / f"prescore__{file_tag(arguments.prior, projection)}.json", report)
    log(f"{path.name}: {len(cache)} correct prefixes")


# ---------------------------------------------------------------- the replay


def replay_cell(setup: Setup, stopping, pass_index: int, cache, cap_context: str = CAP_CONTEXT,
                max_attempts: int = MAX_ATTEMPTS) -> pd.DataFrame:
    """One pass of one cell: immediate correction, keyed draws, out-of-fold prior temperatures."""
    return fc._replay_cell(
        assigned=setup.assigned, records=setup.records, target_set=TARGET_SET, policy=POLICY, pass_index=pass_index,
        cache=cache, neural_temperature=None, prior_temperature=setup.prior_temperature, max_attempts=max_attempts,
        stopping=stopping, partial_temperatures=setup.partial, temperature_mode=TEMPERATURE_MODE,
        draw_keying=DRAW_KEYING, cap_context=cap_context,
    )


def compact(rows: pd.DataFrame) -> pd.DataFrame:
    return rows[COMPACT_COLUMNS].reset_index(drop=True)


def cell_path(out_dir: Path, part: str, rule: str, pass_index: int, tau: Optional[float] = None,
              mode: Optional[str] = None) -> Path:
    if part == "frontier":
        folder = "frontier_emitted" if mode == "emitted" else "frontier"
        return Path(out_dir) / folder / f"{rule}__tau{_tau_key(tau)}__pass{pass_index:02d}.parquet"
    return Path(out_dir) / "transferred" / f"{rule}__{mode}__pass{pass_index:02d}.parquet"


def cell_settings(setup: Setup, part: str, rule: str, pass_index: int, tau: Optional[float], mode: str) -> dict:
    return {
        "part": part, "prior": setup.prior, "prior_meta": setup.prior_meta, "decoder": setup.decoder, "rule": rule,
        "tau": tau, "context_mode": mode, "pass_index": int(pass_index), "policy": POLICY,
        "draw_keying": DRAW_KEYING, "temperature_mode": TEMPERATURE_MODE, "max_attempts": MAX_ATTEMPTS,
        "rule_parameters_sha256": _json_sha(setup.parameters[rule]),
        "assignment_sha256": setup.notes.get("assignment_sha256"),
        "prior_temperature_sha256": _json_sha(setup.prior_temperature),
        "partial_temperatures_sha256": (setup.notes.get("partial_flash_temperatures") or {}).get("sha256"),
        "inputs": setup.inputs,
    }


def _comparable(settings: dict) -> dict:
    return {key: value for key, value in settings.items() if key not in PASS_SPECIFIC}


def write_cell(path: Path, rows: pd.DataFrame, settings: dict) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pa.Table.from_pandas(rows, preserve_index=False)
    metadata = dict(table.schema.metadata or {})
    metadata[METADATA_KEY] = json.dumps(fc._jsonable(settings), sort_keys=True).encode()
    temporary = path.with_name(path.name + ".partial")
    pq.write_table(table.replace_schema_metadata(metadata), temporary)
    temporary.replace(path)


def read_cell_settings(path: Path) -> dict:
    import pyarrow.parquet as pq

    return json.loads((pq.read_schema(path).metadata or {})[METADATA_KEY].decode())


def _present(path: Path, settings: dict) -> bool:
    """True when the cell is written with these settings; a cell written with other settings is refused."""
    if not path.exists():
        return False
    stored = _comparable(read_cell_settings(path))
    if stored != json.loads(json.dumps(fc._jsonable(_comparable(settings)), sort_keys=True)):
        raise SystemExit(f"{path.name} was written with other settings; move it aside to rerun")
    return True


def reproduce_stored(setup: Setup, path: Path, cache_paths: Sequence[Path]) -> dict:
    """Replay one stored secondary pass of this prior and decoder (stream draws, its pooled temperature and
    its rule as stored) on this setup's records, assignment and partial-flash temperatures, and stop unless
    every stored column is reproduced exactly."""
    settings = fc.read_settings(path)
    stored = pd.read_parquet(path)
    if (settings.get("decoder"), settings.get("prior"), settings.get("target_set"), settings.get("policy")) != (
            setup.decoder, setup.prior, TARGET_SET, POLICY):
        raise SystemExit(f"{path.name} is not a stored {setup.prior}/{setup.decoder} conversational stopping pass")
    if settings["assignment_sha256"] != setup.notes["assignment_sha256"]:
        raise SystemExit(f"{path.name} was replayed on another assignment")
    if settings["decoder_records"]["sha256"] != setup.notes["records_sha256"]:
        raise SystemExit(f"{path.name} was replayed on other decoder records")
    stored_rule = settings["stopping_rule"]
    decision = settings["decision"]
    rule = fc._stopping_rules({decision: {"by_participant": stored_rule["by_participant"]}})[decision]
    cache: Dict[str, np.ndarray] = {}
    for cache_path in cache_paths:
        cache.update(_load_cache_any(cache_path)[0])
    rows = fc._replay_cell(
        assigned=setup.assigned, records=setup.records, target_set=TARGET_SET, policy=POLICY,
        pass_index=int(settings["pass_index"]), cache=PriorCache(None, initial=cache), neural_temperature=None,
        prior_temperature=settings["prior_temperature"], max_attempts=settings["max_attempts"], stopping=rule,
        partial_temperatures=setup.partial,
    )
    for column, value in (("policy", settings["policy"]), ("decoder", settings["decoder"]),
                          ("prior", settings["prior"]), ("target_set", settings["target_set"])):
        rows.insert(0, column, value)
    try:
        pd.testing.assert_frame_equal(rows[list(stored.columns)], stored, check_exact=True)
    except (AssertionError, KeyError) as error:
        raise SystemExit(f"{path.name}: this setup does not reproduce the stored rows: {error}") from error
    return {"file": _input_name(path), "sha256": sha256_file(path), "decision": decision,
            "pass_index": int(settings["pass_index"]), "n_rows": int(len(stored)), "identical": True}


def run_replay(arguments) -> None:
    projection = resolve_projection(arguments.prior, arguments.projection)
    prefix, prior_meta = _merged_caches(arguments.prior_cache)
    require_projection(prior_meta, arguments.prior, projection)
    setup = load_setup(arguments, prior_meta)
    out_dir = Path(arguments.out_dir)
    for folder in ("frontier", "frontier_emitted", "transferred"):
        (out_dir / folder).mkdir(parents=True, exist_ok=True)
    rules = _split(arguments.rules) or RULES
    unknown = [rule for rule in rules if rule not in RULES]
    if unknown:
        raise SystemExit(f"unknown rules {unknown}")
    taus = parse_taus(arguments.taus) if arguments.taus else TAU_GRID
    frontier_mode = arguments.frontier_context
    part_name = arguments.part + ("_emitted" if arguments.part == "frontier" and frontier_mode == "emitted" else "")
    subset = "" if taus == TAU_GRID else "__tau" + "_".join(_tau_key(tau) for tau in taus)
    # one checks file per process (its part, rules and thresholds), so processes side by side never share one
    checks_path = out_dir / f"replay_checks__{part_name}__{'_'.join(rules)}{subset}.json"
    checks = json.loads(checks_path.read_text(encoding="utf-8")) if checks_path.exists() else {}
    checks["setup"] = setup.notes
    if arguments.reproduce_stored:
        checks["reproduced_stored"] = reproduce_stored(setup, arguments.reproduce_stored, arguments.reproduce_cache)
        log(f"{Path(arguments.reproduce_stored).name}: reproduced on this setup")
    fc._write_json(checks_path, checks)
    readonly = PriorCache(None, initial=prefix)
    passes = range(int(arguments.passes))

    def one(path: Path, settings: dict, stopping, pass_index: int, cache, mode: str) -> None:
        if _present(path, settings):
            log(f"{path.name}: present, skipped")
            return
        started = time.time()
        scored = getattr(cache, "n_scored", 0)
        rows = replay_cell(setup, stopping, pass_index, cache, cap_context=mode)
        if mode == CAP_CONTEXT and not rows["context_correct"].all():
            raise SystemExit(f"{path.name}: a context that is not a correct prefix under {CAP_CONTEXT}")
        settings = dict(settings, code_sha=head_commit(), finished=fc.now_eastern(), seconds=round(time.time() - started, 1),
                        n_rows=int(len(rows)), cap_failures=int(rows["correction_capped"].sum()),
                        new_contexts=int(getattr(cache, "n_scored", 0) - scored))
        write_cell(path, compact(rows), settings)
        log(f"{path.name}: {len(rows)} attempts, {settings['cap_failures']} cap failures, "
            f"{settings['new_contexts']} new contexts, {settings['seconds']:.0f} s")

    if arguments.part == "frontier":
        cache, base, own = readonly, set(), None
        if frontier_mode == "emitted":
            own = out_dir / "frontier_emitted" / f"prior_cache__{file_tag(arguments.prior, projection)}__{'_'.join(rules)}{subset}.parquet"
            cache, base = emitted_cache(arguments.prior, prefix, setup.prior_meta, arguments.seed_prior_cache, own,
                                        {"model": arguments.model, "revision": arguments.revision,
                                         "device": arguments.device, "dtype": arguments.dtype})
        for rule in rules:
            for pass_index in passes:
                for tau in taus:
                    settings = cell_settings(setup, "frontier", rule, pass_index, tau, frontier_mode)
                    scored = cache.n_scored
                    one(cell_path(out_dir, "frontier", rule, pass_index, tau=tau, mode=frontier_mode), settings,
                        frontier_stopping(setup.parameters, rule, tau), pass_index, cache, frontier_mode)
                    if own is not None and cache.n_scored > scored:
                        _save_cache(own, {c: row for c, row in cache.cache.items() if c not in base}, setup.prior_meta)
        return
    modes = _split(arguments.context_modes) or CONTEXT_MODES
    for mode in modes:
        if mode not in CONTEXT_MODES:
            raise SystemExit(f"unknown context mode {mode!r}")
        cache = readonly
        cache_path = out_dir / "transferred" / f"prior_cache__{file_tag(arguments.prior, projection)}.parquet"
        if mode == "emitted":
            cache, base = emitted_cache(arguments.prior, prefix, setup.prior_meta, arguments.seed_prior_cache, cache_path,
                                        {"model": arguments.model, "revision": arguments.revision,
                                         "device": arguments.device, "dtype": arguments.dtype})
        for rule in rules:
            for pass_index in passes:
                settings = cell_settings(setup, "transferred", rule, pass_index, None, mode)
                one(cell_path(out_dir, "transferred", rule, pass_index, mode=mode), settings,
                    transferred_stopping(setup.parameters, rule), pass_index, cache, mode)
                if mode == "emitted" and cache.n_scored:
                    _save_cache(cache_path, {c: row for c, row in cache.cache.items() if c not in base}, setup.prior_meta)


def emitted_cache(prior: str, prefix: Mapping[str, np.ndarray], prior_meta: dict, seed_paths: Sequence[Path],
                  own_cache_path: Path, scorer_options: Mapping) -> Tuple[PriorCache, set]:
    """The cache of the emitted-context replay: the prefix cache, the seed caches and this part's own saved
    scores, with the prior's scorer behind it for every miss.

    The 5-gram scores on the CPU. The reference prior scores on its GPU with
    ``free_composition.reference_prior_batch_fn`` under the prefix cache's projection (word-boundary when its meta
    says so); without the scorer's ``revision`` it is refused. The scorer's meta must be the prefix cache's. A
    seed cache scored with that meta gives every context; one scored with the same meta less the word-boundary
    key gives only the contexts that do not end in a space (scored the same way under both projections); any
    other seed cache is refused. Returns the cache and the contexts it held before this part scored any.
    """
    if prior == NGRAM_PRIOR:
        scorer, meta = fc.ngram_prior_batch_fn()
    else:
        if not scorer_options.get("revision"):
            raise SystemExit(
                "the emitted context after a cap reaches contexts that are not correct prefixes, which the reference "
                "prior scores only on its GPU: run this mode in a GPU session with --revision (and --model, --device, "
                "--dtype)"
            )
        scorer, meta = fc.reference_prior_batch_fn(
            scorer_options.get("model") or prior, scorer_options["revision"], scorer_options.get("device") or "mps",
            scorer_options.get("dtype") or "float16", word_boundary_aware=bool(prior_meta.get(fc.WORD_BOUNDARY_KEY)))
    if meta != prior_meta:
        raise SystemExit(f"the scorer's meta {meta} is not the prefix cache's {prior_meta}")
    base_meta = {key: value for key, value in prior_meta.items() if key != fc.WORD_BOUNDARY_KEY}
    seeded = dict(prefix)
    for path in seed_paths:
        rows, found = _load_cache_any(path)
        if found == prior_meta:
            kept = rows
        elif prior_meta.get(fc.WORD_BOUNDARY_KEY) and found == base_meta:
            kept = {context: row for context, row in rows.items() if not context.endswith(" ")}
        else:
            raise SystemExit(f"{Path(path).name} was scored with {found}, not {prior_meta}")
        for context, row in kept.items():
            if context in seeded and not np.array_equal(seeded[context], row):
                raise SystemExit(f"{Path(path).name} disagrees with the other caches on {context!r}")
            seeded.setdefault(context, row)
    base = set(seeded)
    if Path(own_cache_path).exists():
        seeded.update(fc.load_prior_cache(Path(own_cache_path), meta))
    return PriorCache(scorer, initial=seeded), base


def _merged_caches(paths: Sequence[Path]) -> Tuple[Dict[str, np.ndarray], dict]:
    if not paths:
        raise SystemExit("give the prefix cache of this prior (--prior-cache)")
    merged: Dict[str, np.ndarray] = {}
    meta: Optional[dict] = None
    for path in paths:
        rows, found = _load_cache_any(path)
        if meta is not None and found != meta:
            raise SystemExit(f"{path} was scored with {found}, the other caches with {meta}")
        meta = found
        for context, row in rows.items():
            if context in merged and not np.array_equal(merged[context], row):
                raise SystemExit(f"the prefix caches disagree on context {context!r}")
            merged[context] = row
    return merged, meta or {}


# ---------------------------------------------------------------- per-participant values


def participant_values(rows: pd.DataFrame) -> pd.DataFrame:
    """One row per participant (its rows over every pass): flashes and accuracy per attempt, seconds per
    delivered character (mean over its messages), delivered accuracy, cap failures and counts."""
    frame = rows.assign(_seconds=fc._seconds(rows), _final_correct=rows["final"] & rows["correct"])
    per = frame.groupby("participant", sort=True)
    messages = frame.groupby(["participant", "pass_index", "message_id"], sort=True).agg(
        seconds=("_seconds", "sum"), delivered=("final", "sum"), length=("message_length", "first"),
        delivered_correct=("_final_correct", "sum"))
    if (messages["delivered"] != messages["length"]).any():
        raise RuntimeError("a message was not delivered character by character exactly once")
    messages["seconds_per_character"] = messages["seconds"] / messages["delivered"]
    by_participant = messages.groupby(level="participant")
    values = pd.DataFrame({
        "flashes_per_attempt": per["n_flashes"].mean().astype(float),
        "accuracy_per_attempt": per["correct"].mean().astype(float),
        "seconds_per_delivered_character": by_participant["seconds_per_character"].mean().astype(float),
        "delivered_accuracy": (by_participant["delivered_correct"].sum() / by_participant["delivered"].sum()).astype(float),
        "cap_failures": per["correction_capped"].sum().astype(int),
        "n_emissions": per.size().astype(int),
        "n_characters": per["final"].sum().astype(int),
        "n_messages": by_participant.size().astype(int),
    })
    values.index.name = "participant"
    return values


def curve_point(tau: float, values: pd.DataFrame, weights: Optional[np.ndarray] = None) -> dict:
    point = {
        "tau": float(tau),
        **{column: float(values[column].mean()) for column in (*VALUE_COLUMNS, "delivered_accuracy") if column in values},
        "cap_failures": int(values["cap_failures"].sum()),
        "n_emissions": int(values["n_emissions"].sum()),
        "n_participants": int(len(values)),
    }
    if weights is not None:
        n = len(values)
        for column in ("flashes_per_attempt", "accuracy_per_attempt"):
            replicates = replicate_means(weights, values[column].to_numpy(dtype=float))
            point[f"{column}_ci"] = [float(np.percentile(replicates, 2.5)), float(np.percentile(replicates, 97.5))]
    return point


# ---------------------------------------------------------------- statistics


def replicate_means(weights: np.ndarray, values: np.ndarray) -> np.ndarray:
    """The weighted mean of one participant vector in every replicate, by elementwise sums (no BLAS call,
    so the same vector always gives the same bits)."""
    values = np.asarray(values, dtype=float)
    return (weights * values[None, :]).sum(axis=1) / len(values)


def bootstrap_weights(n: int, n_replicates: int = N_BOOTSTRAP, seed: int = SEED) -> np.ndarray:
    """(replicates, n) draw counts of participants: the sequence of ``free_composition.participant_bootstrap``
    and ``run_stats.cluster_bootstrap`` (one generator, ``choice(n, n)`` per replicate)."""
    rng = np.random.default_rng(seed)
    weights = np.zeros((n_replicates, n))
    for replicate in range(n_replicates):
        np.add.at(weights[replicate], rng.choice(n, size=n, replace=True), 1.0)
    return weights


def read_curve(x, y, target: float) -> Tuple[float, str]:
    """``y`` at ``x == target`` along a curve given in threshold order, never extrapolated.

    The first point equal to the target is read as it is; otherwise the first pair of consecutive points
    whose ``x`` bracket the target, linearly. A point with a missing value brackets nothing. Returns
    ``(value, "reached")`` or ``(nan, reason)``.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if not np.isfinite(target):
        return float("nan"), "not reached: no target"
    finite = np.isfinite(x) & np.isfinite(y)
    for i in range(len(x)):
        if finite[i] and x[i] == target:
            return float(y[i]), "reached"
        if i + 1 < len(x) and finite[i] and finite[i + 1] and (x[i] - target) * (x[i + 1] - target) < 0:
            weight = (target - x[i]) / (x[i + 1] - x[i])
            return float(y[i] + weight * (y[i + 1] - y[i])), "reached"
    if not finite.any():
        return float("nan"), "not reached: the curve has no point"
    if target < np.min(x[finite]):
        return float("nan"), "not reached: the target lies below the curve's range"
    if target > np.max(x[finite]):
        return float("nan"), "not reached: the target lies above the curve's range"
    return float("nan"), "not reached: a missing point of the curve lies at the target"


def readout_block(point: Optional[float], replicates, *, min_reaching: Optional[int] = None,
                  reach: Optional[str] = None) -> dict:
    """A CI block that is reported only when the point estimate is read and at least ``min_reaching``
    (1,900 of 2,000) replicates reach the target; otherwise its estimate and interval are null."""
    replicates = np.asarray(replicates, dtype=float)
    min_reaching = MIN_REPLICATES_REACHING if min_reaching is None else int(min_reaching)
    finite = replicates[np.isfinite(replicates)]
    read = point is not None and bool(np.isfinite(point))
    reported = bool(read and len(finite) >= min_reaching)
    return {
        "estimate": float(point) if reported else None,
        "ci_low": float(np.percentile(finite, 2.5)) if reported else None,
        "ci_high": float(np.percentile(finite, 97.5)) if reported else None,
        "bootstrap_replicates": int(len(replicates)),
        "replicates_reaching": int(len(finite)),
        "min_replicates_reaching": min_reaching,
        "reported": reported,
        "reach": reach if reach is not None else ("reached" if read else "not reached"),
    }


def mean_block(values: np.ndarray, weights: np.ndarray) -> dict:
    """Participant-weighted mean with its participant-cluster interval (every replicate reaches it)."""
    values = np.asarray(values, dtype=float)
    replicates = replicate_means(weights, values)
    return {"estimate": float(values.mean()), "ci_low": float(np.percentile(replicates, 2.5)),
            "ci_high": float(np.percentile(replicates, 97.5)), "bootstrap_replicates": int(len(replicates)),
            "n_participants": int(len(values))}


def choose_tau_by_fold(seconds: np.ndarray, folds: np.ndarray, weights: np.ndarray) -> Dict[int, int]:
    """For every fold with a drawn participant, the threshold index with the lowest weighted mean seconds per
    delivered character over the drawn participants of the other folds (the lower threshold on a tie). A
    fold's own participants never enter its choice; a fold whose other folds hold no drawn participant gets
    none."""
    seconds = np.asarray(seconds, dtype=float)
    folds = np.asarray(folds)
    weights = np.asarray(weights, dtype=float)
    if not np.isfinite(seconds).all():
        raise ValueError("seconds per delivered character must be finite")
    choice: Dict[int, int] = {}
    for fold in np.unique(folds):
        if weights[folds == fold].sum() <= 0:
            continue
        training = np.where(folds != fold, weights, 0.0)
        if training.sum() <= 0:
            continue
        choice[int(fold)] = int(np.argmin(seconds @ training / training.sum()))
    return choice


def min_seconds_reading(seconds: np.ndarray, folds: np.ndarray, weights: np.ndarray) -> Tuple[float, Dict[int, int]]:
    """The weighted mean over drawn participants of each one's seconds at its own fold's threshold, chosen by
    ``choose_tau_by_fold``; NaN when a drawn participant's fold has no choice."""
    seconds = np.asarray(seconds, dtype=float)
    folds = np.asarray(folds)
    weights = np.asarray(weights, dtype=float)
    choice = choose_tau_by_fold(seconds, folds, weights)
    drawn = np.flatnonzero(weights > 0)
    if any(int(folds[p]) not in choice for p in drawn):
        return float("nan"), choice
    read = np.array([seconds[choice[int(folds[p])], p] for p in drawn])
    return float((weights[drawn] * read).sum() / weights[drawn].sum()), choice


def grid_floor_fields(readout: Mapping) -> dict:
    """How often readout (c)'s threshold fell on the lowest grid value, from the readout's own stored choices:
    the share of all fold choices over the replicates (``tau_choices_over_replicates``) and the number of folds
    whose point-estimate choice (``tau_by_fold``) did."""
    floor = TAU_GRID[0]
    counts = readout.get("tau_choices_over_replicates") or {}
    total = sum(int(n) for by_tau in counts.values() for n in by_tau.values())
    at_floor = sum(int(n) for by_tau in counts.values() for key, n in by_tau.items() if np.isclose(float(key), floor))
    point = readout.get("tau_by_fold") or {}
    return {
        "grid_floor": floor,
        "tau_at_grid_floor_share": (at_floor / total) if total else None,
        "tau_at_grid_floor_folds_point": int(sum(np.isclose(float(value), floor) for value in point.values())),
        "n_folds": len(point),
    }


def _difference_block(a: Tuple[float, np.ndarray, str], b: Tuple[float, np.ndarray, str], min_reaching) -> dict:
    point = a[0] - b[0] if np.isfinite(a[0]) and np.isfinite(b[0]) else float("nan")
    reach = "reached" if np.isfinite(point) else f"not reached: rule {a[2]}; reference {b[2]}"
    return readout_block(point, a[1] - b[1], min_reaching=min_reaching, reach=reach)


def _monotone(values: np.ndarray) -> bool:
    finite = values[np.isfinite(values)]
    return bool((np.diff(finite) >= 0).all())


def prior_block(frontier: Dict[str, Dict[float, pd.DataFrame]], transferred: Dict[str, Dict[str, pd.DataFrame]],
                folds: Mapping[str, int], *, n_replicates: int = N_BOOTSTRAP, seed: int = SEED,
                min_reaching: Optional[int] = None, target_mode: str = CAP_CONTEXT) -> dict:
    """Curves, targets, readouts, contrasts, transferred points and curve shapes of one prior.

    ``frontier[rule][tau]`` and ``transferred[rule][mode]`` are ``participant_values`` frames; every frame
    holds the participants of ``folds``. The targets are P1's mean flashes per attempt and P0's accuracy per
    attempt at their transferred points under the correct prefix. Every replicate draws participants once
    (``bootstrap_weights``) and computes the targets, the curves and the fold choices again on them.
    """
    participants = sorted(folds)
    n = len(participants)
    fold_array = np.array([int(folds[p]) for p in participants])
    weights = bootstrap_weights(n, n_replicates, seed)
    ones = np.ones(n)
    rules = [rule for rule in RULES if rule in frontier]
    for rule in rules:
        for tau, values in frontier[rule].items():
            if sorted(values.index) != participants:
                raise SystemExit(f"{rule} at {tau}: the participants differ from the folds'")

    def vector(values: pd.DataFrame, column: str) -> np.ndarray:
        return values.loc[participants, column].to_numpy(dtype=float)

    taus = {rule: sorted(frontier[rule]) for rule in rules}
    stacked = {rule: {column: np.vstack([vector(frontier[rule][tau], column) for tau in taus[rule]])
                      for column in VALUE_COLUMNS} for rule in rules}
    # each curve point is computed exactly as a target is (the mean of one participant vector, and one
    # replicate's draws times that vector), so a target taken at a curve point equals it bit for bit
    point_curve = {rule: {column: np.array([row.mean() for row in array]) for column, array in columns.items()}
                   for rule, columns in stacked.items()}
    replicate_curve = {rule: {column: np.stack([replicate_means(weights, row) for row in array]) for column, array in columns.items()}
                       for rule, columns in stacked.items()}

    block: dict = {"participants": participants, "folds": {p: int(folds[p]) for p in participants},
                   "curves": {rule: [curve_point(tau, frontier[rule][tau], weights) for tau in taus[rule]] for rule in rules}}
    target_values = {
        "P1_flashes_per_attempt": vector(transferred["P1"][target_mode], "flashes_per_attempt"),
        "P0_accuracy_per_attempt": vector(transferred["P0"][target_mode], "accuracy_per_attempt"),
    }
    targets = {name: (values.mean(), replicate_means(weights, values)) for name, values in target_values.items()}
    block["targets"] = {name: mean_block(values, weights) for name, values in target_values.items()}

    readings: Dict[str, Dict[str, Tuple[float, np.ndarray, str]]] = {}
    choices: Dict[str, dict] = {}
    for rule in rules:
        readings[rule] = {}
        for readout, (x_column, y_column, target) in {
            "accuracy_at_P1_flashes": ("flashes_per_attempt", "accuracy_per_attempt", "P1_flashes_per_attempt"),
            "flashes_at_P0_accuracy": ("accuracy_per_attempt", "flashes_per_attempt", "P0_accuracy_per_attempt"),
        }.items():
            point, status = read_curve(point_curve[rule][x_column], point_curve[rule][y_column], targets[target][0])
            replicate = np.array([
                read_curve(replicate_curve[rule][x_column][:, r], replicate_curve[rule][y_column][:, r], targets[target][1][r])[0]
                for r in range(n_replicates)
            ])
            readings[rule][readout] = (point, replicate, status)
        seconds = stacked[rule]["seconds_per_delivered_character"]
        point, chosen = min_seconds_reading(seconds, fold_array, ones)
        replicate = np.empty(n_replicates)
        counts: Dict[int, Dict[str, int]] = {}
        for r in range(n_replicates):
            replicate[r], drawn_choice = min_seconds_reading(seconds, fold_array, weights[r])
            for fold, index in drawn_choice.items():
                counts.setdefault(fold, {})
                counts[fold][_tau_key(taus[rule][index])] = counts[fold].get(_tau_key(taus[rule][index]), 0) + 1
        readings[rule]["min_seconds_per_character"] = (point, replicate, "reached" if np.isfinite(point) else "not reached")
        choices[rule] = {"tau_by_fold": {str(fold): taus[rule][index] for fold, index in sorted(chosen.items())},
                         "tau_choices_over_replicates": {str(fold): dict(sorted(value.items())) for fold, value in sorted(counts.items())}}
    block["readouts"] = {}
    for rule in rules:
        block["readouts"][rule] = {}
        for readout in READOUTS:
            point, replicate, status = readings[rule][readout]
            block["readouts"][rule][readout] = readout_block(point, replicate, min_reaching=min_reaching, reach=status)
        block["readouts"][rule]["min_seconds_per_character"].update(choices[rule])
        block["readouts"][rule]["min_seconds_per_character"].update(
            grid_floor_fields(block["readouts"][rule]["min_seconds_per_character"]))
    block["contrasts"] = {}
    for reference in REFERENCES:
        if reference not in rules:
            continue
        for rule in rules:
            if rule == reference:
                continue
            block["contrasts"][f"{rule}_minus_{reference}"] = {
                readout: _difference_block(readings[rule][readout], readings[reference][readout], min_reaching)
                for readout in READOUTS
            }
    block["transferred_points"] = {}
    for rule, modes in transferred.items():
        entry = {}
        for mode, values in modes.items():
            entry[mode] = {column: mean_block(vector(values, column), weights)
                           for column in (*VALUE_COLUMNS, "delivered_accuracy") if column in values}
            entry[mode].update(cap_failures=int(values["cap_failures"].sum()), n_emissions=int(values["n_emissions"].sum()))
        if all(mode in modes for mode in CONTEXT_MODES):
            entry["emitted_minus_correct_prefix"] = {
                column: mean_block(vector(modes["emitted"], column) - vector(modes["correct_prefix"], column), weights)
                for column in (*VALUE_COLUMNS, "delivered_accuracy") if column in modes["emitted"]
            }
            entry["emitted_minus_correct_prefix"]["cap_failures"] = int(
                modes["emitted"]["cap_failures"].sum() - modes["correct_prefix"]["cap_failures"].sum())
        block["transferred_points"][rule] = entry
    block["curve_shape"] = {
        rule: {column: {"non_decreasing_in_tau": _monotone(point_curve[rule][column]),
                        "replicates_decreasing_somewhere": int(sum(not _monotone(replicate_curve[rule][column][:, r])
                                                                   for r in range(n_replicates)))}
               for column in ("flashes_per_attempt", "accuracy_per_attempt")}
        for rule in rules
    }
    return block


NO_PRIOR = "none: rule P0 reads no prior"


def projection_of(meta: Mapping) -> str:
    """The projection a prior cache or cell was scored with, in words."""
    if fc.NEURAL_ONLY_META_KEY in meta:
        return NO_PRIOR
    if meta.get("prior") == NGRAM_PRIOR:
        return "none: character-level 5-gram"
    return "word-boundary" if meta.get(fc.WORD_BOUNDARY_KEY) else "first-character"


def _temperature_words(value) -> str:
    if isinstance(value, Mapping):
        return "each participant's own prior temperature"
    if value is None:
        return "no prior temperature recorded"
    return f"the pooled prior temperature {float(value):.4f}"


def stream_note(stored_projection: str, keyed_projection: str, stored_temperature) -> str:
    """What the keyed-minus-stored difference of one prior and rule mixes, in words."""
    note = (
        "level of the keyed transferred points beside the stored stream-draw cell of the same rule at its "
        f"copy-spelling thresholds. Stored cell: stream draws, {_temperature_words(stored_temperature)}, the emitted "
        f"context after a cap, projection {stored_projection}. Keyed points: draws keyed by attempt (with replacement "
        "across characters), each participant's out-of-fold prior temperature, projection "
        f"{keyed_projection}. The participants are the same, so the difference is taken per participant, but it is "
        "unpaired by draw: the two schemes hand out different recordings, and under immediate correction keyed draws "
        "raise per-attempt accuracy because a retry does not use up a good recording"
    )
    if stored_projection != keyed_projection:
        note += (
            f". The projections differ ({stored_projection} in the stored cell, {keyed_projection} in the keyed "
            "points), so the difference mixes the projection with the draw scheme, the prior temperature and, for "
            "the correct-prefix points, the context after a cap; it is not the effect of any one of them"
        )
    return note


def stream_reference_block(stored: pd.DataFrame, keyed: Mapping[str, pd.DataFrame], participants: Sequence[str],
                           n_replicates: int = N_BOOTSTRAP, seed: int = SEED, *, stored_meta: Optional[Mapping] = None,
                           keyed_meta: Optional[Mapping] = None, stored_temperature=None, rule: Optional[str] = None) -> dict:
    """The stored stream cell's participant values beside each keyed transferred mode, as levels and as
    per-participant differences (unpaired by draw), with the projection of each side and a note that says
    what the difference mixes. P0 reads no prior, so for it neither side has a projection."""
    stored_projection = NO_PRIOR if rule == "P0" else projection_of(stored_meta or {})
    keyed_projection = NO_PRIOR if rule == "P0" else projection_of(keyed_meta or {})
    participants = list(participants)
    weights = bootstrap_weights(len(participants), n_replicates, seed)
    columns = [column for column in (*VALUE_COLUMNS, "delivered_accuracy") if column in stored]

    def vector(values: pd.DataFrame, column: str) -> np.ndarray:
        if sorted(values.index) != sorted(participants):
            raise SystemExit("the stored stream cell and the keyed cells hold different participants")
        return values.loc[participants, column].to_numpy(dtype=float)

    block = {"note": stream_note(stored_projection, keyed_projection, stored_temperature),
             "stored_stream_projection": stored_projection,
             "keyed_projection": keyed_projection,
             "same_projection": stored_projection == keyed_projection,
             "stored_prior_temperature": (dict(stored_temperature) if isinstance(stored_temperature, Mapping)
                                          else stored_temperature),
             "stored_stream": {column: mean_block(vector(stored, column), weights) for column in columns},
             "stored_stream_cap_failures": int(stored["cap_failures"].sum())}
    for mode, values in keyed.items():
        block[f"keyed_{mode}_minus_stored_stream"] = {
            column: mean_block(vector(values, column) - vector(stored, column), weights) for column in columns}
    return block


# ---------------------------------------------------------------- checks


class DrawLedger:
    """The distinct (key, recording) pairs of every frame added, kept as they come."""

    def __init__(self):
        self.table: Optional[pd.DataFrame] = None
        self.n_rows = 0

    def add(self, rows: pd.DataFrame) -> None:
        self.n_rows += len(rows)
        part = rows[["draw_key", *RECORDING]].drop_duplicates()
        self.table = part if self.table is None else pd.concat([self.table, part], ignore_index=True).drop_duplicates()

    def check(self) -> dict:
        if self.table is None:
            return {"n_rows_compared": 0, "n_keys": 0, "n_keys_with_more_than_one_recording": 0, "examples": []}
        per_key = self.table.groupby("draw_key").size()
        clashing = per_key[per_key > 1]
        return {"n_rows_compared": int(self.n_rows), "n_keys": int(len(per_key)),
                "n_keys_with_more_than_one_recording": int(len(clashing)),
                "examples": [str(key) for key in clashing.index[:5]]}


def same_draws_check(frames: Iterable[pd.DataFrame]) -> dict:
    """Whether every key (pass|participant|message|position|attempt) got one recording in every frame."""
    ledger = DrawLedger()
    for rows in frames:
        ledger.add(rows)
    return ledger.check()


def require_same_draws(check: dict) -> None:
    if check["n_keys_with_more_than_one_recording"]:
        raise SystemExit(f"{check['n_keys_with_more_than_one_recording']} draw keys got different recordings: {check['examples']}")


def transferred_equals_frontier(transferred: pd.DataFrame, frontier: Mapping[float, pd.DataFrame],
                                chosen: Mapping[str, dict]) -> dict:
    """Each participant's transferred rows (correct prefix) against its frontier rows at its own threshold,
    for every participant whose threshold is on the grid replayed."""
    compared, identical, differing = 0, 0, []
    for participant, parameters in sorted(chosen.items()):
        matches = [tau for tau in frontier if np.isclose(tau, parameters["tau"], rtol=0.0, atol=1e-12)]
        if not matches:
            continue
        mine = transferred[transferred["participant"] == participant].reset_index(drop=True)
        theirs = frontier[matches[0]]
        theirs = theirs[theirs["participant"] == participant].reset_index(drop=True)
        compared += 1
        if mine.equals(theirs[mine.columns]):
            identical += 1
        else:
            differing.append(participant)
    return {"n_participants_compared": compared, "n_identical": identical, "participants_differing": differing}


# ---------------------------------------------------------------- the digest


TOP_LEVEL_PROVENANCE = ("code_sha", "code_dirty", "code_files_sha256", "environment")


def merge_digest(existing: Optional[dict], prior: str, block: dict, run: dict) -> dict:
    """``existing`` with ``prior``'s block and run put in (or replaced); every other prior's blocks and run
    are kept as they are. An input shared with another prior's run must carry the same SHA-256."""
    if existing is None:
        digest = {"kind": KIND, "description": DESCRIPTION, "definitions": DEFINITIONS, "priors": [], "runs": {},
                  "inputs_sha256": {}}
    else:
        if existing.get("kind") != KIND:
            raise SystemExit("the existing file is not a conversational frontier digest; refusing to merge into it")
        digest = json.loads(json.dumps(existing))
    # the fixed text describes every prior's block, so it is always the current code's
    digest["description"], digest["definitions"] = DESCRIPTION, DEFINITIONS
    for other, other_run in digest["runs"].items():
        if other == prior:
            continue
        for name, sha in (run.get("inputs_sha256") or {}).items():
            theirs = (other_run.get("inputs_sha256") or {}).get(name)
            if theirs is not None and theirs != sha:
                raise SystemExit(f"{name} has SHA-256 {sha} here and {theirs} in the {other} run")
    for section, value in block.items():
        digest.setdefault(section, {})[prior] = value
    digest["runs"][prior] = run
    digest["priors"] = sorted(set(digest["priors"]) | {prior})
    inputs: Dict[str, str] = {}
    for other_run in digest["runs"].values():
        inputs.update(other_run.get("inputs_sha256") or {})
    digest["inputs_sha256"] = dict(sorted(inputs.items()))
    # the top level carries the full provenance of the run that wrote the latest block; every block keeps its
    # own run record under runs.<key>
    for field in TOP_LEVEL_PROVENANCE:
        digest[field] = run.get(field)
    pending = {
        REFERENCE_PRIOR: "word-boundary projection: waits for the word-boundary scores of the correct prefixes ending in a space",
        digest_key(REFERENCE_PRIOR, "first_character"): (
            "first-character projection: waits for the first-character scores of the correct prefixes the replay's caches lack"),
    }
    digest["pending_priors"] = {name: text for name, text in pending.items() if name not in digest["priors"]}
    return digest


ANNOTATION_KEYS = {
    "min_seconds_per_character": ("grid_floor", "tau_at_grid_floor_share", "tau_at_grid_floor_folds_point", "n_folds"),
    "stream_reference": ("stored_stream_projection", "keyed_projection", "same_projection"),
}


def _without_annotations(digest: dict) -> dict:
    """The digest less its fixed text, its annotation record and every field ``refresh_digest`` may add."""
    copy = json.loads(json.dumps(digest))
    for key in ("description", "definitions", "annotations"):
        copy.pop(key, None)
    for by_rule in (copy.get("readouts") or {}).values():
        for readouts in by_rule.values():
            for key in ANNOTATION_KEYS["min_seconds_per_character"]:
                readouts.get("min_seconds_per_character", {}).pop(key, None)
    for by_rule in (copy.get("stream_reference") or {}).values():
        for entry in by_rule.values():
            for key in ANNOTATION_KEYS["stream_reference"]:
                entry.pop(key, None)
    return copy


def _first_difference(a, b, path: str = "") -> Optional[str]:
    if isinstance(a, dict) and isinstance(b, dict):
        for key in sorted(set(a) | set(b)):
            if key not in a or key not in b:
                return f"{path}.{key}"
            found = _first_difference(a[key], b[key], f"{path}.{key}")
            if found:
                return found
        return None
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return path
        for index, (x, y) in enumerate(zip(a, b)):
            found = _first_difference(x, y, f"{path}[{index}]")
            if found:
                return found
        return None
    return None if a == b else path


def _run_of_top_level(digest: Mapping) -> Optional[dict]:
    """The run record whose commit the digest's top level names."""
    matches = [run for run in (digest.get("runs") or {}).values() if run.get("code_sha") == digest.get("code_sha")]
    return matches[0] if matches else None


def require_only_annotations(old: dict, new: dict) -> None:
    """Stop unless ``new`` equals ``old`` everywhere but the fixed text, the annotation record and the added fields.
    A top-level provenance field the old digest lacked must be the one of the run whose commit it names."""
    new = json.loads(json.dumps(new))
    run = _run_of_top_level(new) or {}
    for field in TOP_LEVEL_PROVENANCE:
        if field not in old and field in new:
            if json.dumps(new[field], sort_keys=True) != json.dumps(run.get(field), sort_keys=True):
                raise SystemExit(f"the added top-level {field} is not that of the run of commit {new.get('code_sha')}")
            del new[field]
    found = _first_difference(_without_annotations(old), _without_annotations(new))
    if found:
        raise SystemExit(f"the refreshed digest differs from the stored one at {found.lstrip('.')}; nothing was written")


def refresh_digest(stored: dict, run: Mapping) -> dict:
    """The stored digest with the current fixed text and, for every prior, the grid-floor fields of readout (c)
    computed from its own stored fold choices, and the projections of the stream reference (a stored 5-gram
    entry: the 5-gram on both sides, none for P0). Every stored estimate is left as it is, which is checked."""
    if stored.get("kind") != KIND:
        raise SystemExit("not a conversational frontier digest")
    digest = json.loads(json.dumps(stored))
    digest["description"], digest["definitions"] = DESCRIPTION, DEFINITIONS
    added = []
    missing = [field for field in TOP_LEVEL_PROVENANCE if field not in digest]
    if missing:
        named = _run_of_top_level(digest)
        if named is None:
            raise SystemExit(f"the top level names commit {digest.get('code_sha')}, which no run of the digest records")
        for field in missing:
            digest[field] = named.get(field)
        added.append("top level: " + ", ".join(missing) + " of the run of commit " + str(digest.get("code_sha")))
    for prior, by_rule in (digest.get("readouts") or {}).items():
        for rule, readouts in by_rule.items():
            readout = readouts.get("min_seconds_per_character")
            if readout is not None and "tau_at_grid_floor_share" not in readout:
                readout.update(grid_floor_fields(readout))
                added.append(f"readouts.{prior}.{rule}.min_seconds_per_character: grid floor")
    for prior, by_rule in (digest.get("stream_reference") or {}).items():
        meta = ((digest.get("settings") or {}).get(prior) or {}).get("prior_meta") or {}
        for rule, entry in by_rule.items():
            if "keyed_projection" in entry:
                continue
            if projection_of(meta) != "none: character-level 5-gram":
                raise SystemExit(f"the stored stream reference of {prior} has no projections and is not the 5-gram's; rebuild it")
            projection = NO_PRIOR if rule == "P0" else projection_of(meta)
            entry.update(stored_stream_projection=projection, keyed_projection=projection, same_projection=True)
            added.append(f"stream_reference.{prior}.{rule}: projections")
    digest.setdefault("annotations", []).append({**dict(run), "added": added,
                                                 "fixed_text": "description and definitions of the current code"})
    require_only_annotations(stored, digest)
    return digest


MAY_CHANGE_ON_MERGE = ("code_sha", "code_dirty", "code_files_sha256", "environment", "definitions", "description",
                       "pending_priors")


def require_other_blocks_unchanged(old: dict, new: dict, key: str) -> None:
    """Stop unless ``new`` holds every value of ``old`` outside block ``key``: every other prior's entry of every
    section, the annotations and the kind as they were; ``priors`` only grown, and every input of the other
    blocks' runs kept with its SHA-256. The fixed text, the pending list and the latest run's code SHA and
    environment may change."""
    priors = set(old.get("priors") or [])
    for section, value in old.items():
        if section in MAY_CHANGE_ON_MERGE:
            continue
        if section == "priors":
            if not priors <= set(new.get("priors") or []):
                raise SystemExit("a prior's block was dropped by the merge")
            continue
        if section == "inputs_sha256":
            # the inputs of every other block's run must stay; those of the block written may be replaced
            kept: Dict[str, str] = {}
            for prior, run in (old.get("runs") or {}).items():
                if prior != key:
                    kept.update(run.get("inputs_sha256") or {})
            for name, sha in kept.items():
                if (new.get(section) or {}).get(name) != sha:
                    raise SystemExit(f"inputs_sha256.{name} changed in the merge")
            continue
        if isinstance(value, dict) and value and set(value) <= priors | {key}:
            for prior, entry in value.items():
                if prior == key:
                    continue
                if json.dumps(entry, sort_keys=True) != json.dumps((new.get(section) or {}).get(prior), sort_keys=True):
                    raise SystemExit(f"{section}.{prior} changed in the merge; nothing was written")
            continue
        if json.dumps(value, sort_keys=True) != json.dumps(new.get(section), sort_keys=True):
            raise SystemExit(f"{section} changed in the merge; nothing was written")


def write_digest(path: Path, digest: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(json.dumps(fc._jsonable(digest), indent=1, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _read_cells(paths: Sequence[Path], setup: Setup, expected: Sequence[dict]) -> Tuple[pd.DataFrame, List[dict]]:
    frames, settings = [], []
    for path, wanted in zip(paths, expected):
        if not path.exists():
            raise SystemExit(f"{path.name} is missing: the replay is not complete")
        stored = read_cell_settings(path)
        if _comparable(stored) != json.loads(json.dumps(fc._jsonable(_comparable(wanted)), sort_keys=True)):
            raise SystemExit(f"{path.name} was written with other settings than this digest's setup")
        frames.append(pd.read_parquet(path))
        settings.append(stored)
    return pd.concat(frames, ignore_index=True), settings


def prescore_inputs(report: Mapping) -> Dict[str, str]:
    """``{file: sha256}`` of the caches a prescore report built its prefix cache from (seed caches for the 5-gram;
    the word-boundary and first-character caches for the reference prior). A file it was only compared with is
    not an input."""
    entries = list(report.get("seed_caches") or []) + list(report.get("first_character_caches") or [])
    if report.get("word_boundary_cache"):
        entries.insert(0, report["word_boundary_cache"])
    return {entry["file"]: entry["sha256"] for entry in entries}


def run_digest(arguments) -> None:
    started = time.time()
    pinned = require_pinned_environment(allow=arguments.allow_unpinned_environment)
    projection = resolve_projection(arguments.prior, arguments.projection)
    prefix, prior_meta = _merged_caches(arguments.prior_cache)
    del prefix
    require_projection(prior_meta, arguments.prior, projection)
    setup = load_setup(arguments, prior_meta)
    out_dir = Path(arguments.out_dir)
    passes = list(range(int(arguments.passes)))
    modes = _split(arguments.context_modes) or CONTEXT_MODES
    frontier_values: Dict[str, Dict[float, pd.DataFrame]] = {}
    transferred_values: Dict[str, Dict[str, pd.DataFrame]] = {}
    rows_sha: Dict[str, str] = {}
    code_shas, seconds, caps_by_pass = set(), 0.0, {}
    draws_by_pass: Dict[int, DrawLedger] = {p: DrawLedger() for p in passes}
    equality: Dict[str, dict] = {}
    contexts_correct = {"n_rows": 0, "n_not_correct_prefix": 0}
    frontier_mode = arguments.frontier_context
    if frontier_mode not in modes:
        raise SystemExit(f"the {frontier_mode} frontier takes its targets from the transferred points of that context: "
                         f"add it to --context-modes")
    key = digest_key(arguments.prior, projection, frontier_mode)
    for rule in RULES:
        frontier_values[rule] = {}
        frontier_rows: Dict[int, Dict[float, pd.DataFrame]] = {p: {} for p in passes}
        for tau in TAU_GRID:
            paths = [cell_path(out_dir, "frontier", rule, p, tau=tau, mode=frontier_mode) for p in passes]
            expected = [cell_settings(setup, "frontier", rule, p, tau, frontier_mode) for p in passes]
            rows, settings = _read_cells(paths, setup, expected)
            contexts_correct["n_rows"] += int(len(rows))
            contexts_correct["n_not_correct_prefix"] += int((~rows["context_correct"]).sum())
            frontier_values[rule][tau] = participant_values(rows)
            caps_by_pass[f"{rule}|{_tau_key(tau)}"] = [int(s["cap_failures"]) for s in settings]
            for path, stored in zip(paths, settings):
                rows_sha[path.relative_to(out_dir).as_posix()] = sha256_file(path)
                code_shas.add(stored["code_sha"])
                seconds += float(stored["seconds"])
            for p in passes:
                part = rows[rows["pass_index"] == p]
                draws_by_pass[p].add(part)
                frontier_rows[p][tau] = part
        transferred_values[rule] = {}
        for mode in modes:
            paths = [cell_path(out_dir, "transferred", rule, p, mode=mode) for p in passes]
            expected = [cell_settings(setup, "transferred", rule, p, None, mode) for p in passes]
            rows, settings = _read_cells(paths, setup, expected)
            transferred_values[rule][mode] = participant_values(rows)
            for path, stored in zip(paths, settings):
                rows_sha[path.relative_to(out_dir).as_posix()] = sha256_file(path)
                code_shas.add(stored["code_sha"])
                seconds += float(stored["seconds"])
            for p in passes:
                part = rows[rows["pass_index"] == p]
                draws_by_pass[p].add(part)
                if mode == frontier_mode:
                    check = transferred_equals_frontier(part.reset_index(drop=True), frontier_rows[p], setup.parameters[rule])
                    entry = equality.setdefault(rule, {"n_participant_passes_compared": 0, "n_identical": 0, "differing": []})
                    entry["n_participant_passes_compared"] += check["n_participants_compared"]
                    entry["n_identical"] += check["n_identical"]
                    entry["differing"] += [f"{p}|{participant}" for participant in check["participants_differing"]]
        log(f"{rule}: cells read")
    if frontier_mode == CAP_CONTEXT and contexts_correct["n_not_correct_prefix"]:
        raise SystemExit(f"{contexts_correct['n_not_correct_prefix']} frontier rows saw a context that is not a correct prefix")
    same_draws = {}
    for p in passes:
        same_draws[str(p)] = draws_by_pass[p].check()
        require_same_draws(same_draws[str(p)])
    for rule, entry in equality.items():
        if entry["n_identical"] != entry["n_participant_passes_compared"]:
            raise SystemExit(f"{rule}: the transferred rows differ from the frontier rows at the participants' thresholds: {entry['differing'][:5]}")
    log("checks passed; bootstrap")
    block = prior_block(frontier_values, transferred_values, setup.folds, target_mode=frontier_mode)
    block["settings"] = {
        "decoder": setup.decoder, "prior_meta": setup.prior_meta, "tau_grid": list(TAU_GRID), "rules": list(RULES),
        "passes": len(passes), "policy": POLICY, "draw_keying": DRAW_KEYING, "draws_with_replacement_across_characters": True,
        "cap_context": frontier_mode, "frontier_context": frontier_mode, "transferred_context_modes": list(modes),
        "temperature_mode": TEMPERATURE_MODE,
        "max_attempts": MAX_ATTEMPTS, "seconds_per_flash": fc.SECONDS_PER_FLASH, "pause_seconds": fc.PAUSE_SECONDS,
        "bootstrap_replicates": N_BOOTSTRAP, "bootstrap_seed": SEED, "min_replicates_reaching": MIN_REPLICATES_REACHING,
        "static_cells": [list(cell) for cell in STATIC_CELLS], **setup.notes,
    }
    block["rule_parameters"] = parameter_summary(setup.parameters)
    stored_stream: Dict[str, List[Path]] = {}
    for spec in arguments.stored_stream:
        rule, _, path = spec.partition("=")
        if rule not in RULES or not path:
            raise SystemExit(f"--stored-stream takes RULE=PATH, got {spec!r}")
        stored_stream.setdefault(rule, []).append(Path(path))
    if stored_stream:
        block["stream_reference"] = {}
        for rule, paths in sorted(stored_stream.items()):
            frames, metas, temperatures = [], [], []
            for path in paths:
                stored_settings = fc.read_settings(path)
                metas.append(stored_settings.get("prior_meta") or {})
                temperatures.append(stored_settings.get("prior_temperature"))
                if (stored_settings.get("decision"), stored_settings.get("decoder"), stored_settings.get("prior"),
                        stored_settings.get("policy"), stored_settings.get("assignment_sha256")) != (
                        rule, setup.decoder, setup.prior, POLICY, setup.notes["assignment_sha256"]):
                    raise SystemExit(f"{path.name} is not the stored {rule} cell of this setup")
                frames.append(pd.read_parquet(path))
                setup.inputs[_input_name(path)] = sha256_file(path)
            stored_rows = pd.concat(frames, ignore_index=True)
            if stored_rows["pass_index"].nunique() != len(paths):
                raise SystemExit(f"the stored {rule} files do not hold one pass each")
            if any(meta != metas[0] for meta in metas) or any(t != temperatures[0] for t in temperatures):
                raise SystemExit(f"the stored {rule} passes were scored with different priors or temperatures")
            block["stream_reference"][rule] = stream_reference_block(
                participant_values(stored_rows), transferred_values[rule], sorted(setup.folds), stored_meta=metas[0],
                keyed_meta=setup.prior_meta, stored_temperature=temperatures[0], rule=rule)
            block["stream_reference"][rule]["stored_passes"] = sorted(int(p) for p in stored_rows["pass_index"].unique())
    block["checks"] = {
        "same_draws_across_rules_by_pass": same_draws,
        f"transferred_{frontier_mode}_equals_frontier_at_participant_threshold": equality,
        "frontier_contexts": contexts_correct,
        "cap_failures_by_pass": caps_by_pass,
        "rows_code_sha": sorted(code_shas),
        "replay_seconds": round(seconds, 1),
    }
    prescored = out_dir / f"prescore__{file_tag(setup.prior, projection)}.json"
    if prescored.exists():
        block["checks"]["prescore"] = json.loads(prescored.read_text(encoding="utf-8"))
    block["checks"]["replay"] = {
        path.stem: json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(out_dir.glob("replay_checks__*.json"))
        if not path.name.startswith("._") and (path.stem.startswith("replay_checks__frontier_emitted") == (frontier_mode == "emitted")
                                               or path.stem.startswith("replay_checks__transferred"))
    }
    inputs = dict(setup.inputs)
    inputs.update({_input_name(path): sha256_file(Path(path)) for path in arguments.prior_cache})
    # the caches the prefix cache was built from
    inputs.update(prescore_inputs(block["checks"].get("prescore") or {}))
    run = {
        **code_provenance(),
        "environment": environment(),
        "pinned_environment": pinned,
        "inputs_sha256": dict(sorted(inputs.items())),
        "rows_files_sha256": dict(sorted(rows_sha.items())),
        "finished": fc.now_eastern(),
        "digest_seconds": round(time.time() - started, 1),
    }
    existing = json.loads(Path(arguments.digest).read_text(encoding="utf-8")) if Path(arguments.digest).exists() else None
    block["settings"]["projection"] = projection
    merged = merge_digest(existing, key, block, run)
    if existing is not None:
        require_other_blocks_unchanged(existing, merged, key)
    write_digest(arguments.digest, merged)
    log(f"{arguments.digest}: {key} block written")


# ---------------------------------------------------------------- command line


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--prior", required=True, choices=(NGRAM_PRIOR, REFERENCE_PRIOR))
        p.add_argument("--projection", choices=PROJECTIONS,
                       help="reference prior: word_boundary (default, digest key the model name) or first_character "
                            "(digest key '<model> (first-character)'); none for the 5-gram")
        p.add_argument("--decoder", default=DECODER)
        p.add_argument("--flash-records", type=Path, default=PROJECT / "output/intermediate/flash_swlda8.parquet")
        p.add_argument("--corpora", type=Path, default=PROJECT / "data/replay_corpora")
        p.add_argument("--out-dir", type=Path, required=True)

    def setup_inputs(p: argparse.ArgumentParser) -> None:
        p.add_argument("--selections", type=Path, default=PROJECT / "output/intermediate/selections_swlda8.parquet")
        p.add_argument("--priors", type=Path, default=PROJECT / "output/intermediate/priors.parquet")
        p.add_argument("--temperatures", type=Path, required=True, help="the replay's temperatures JSON (neural per participant)")
        p.add_argument("--dynamic-stopping-digest", type=Path, default=PROJECT / "results/digests/dynamic_stopping_digest.json")
        p.add_argument("--stopping-arms-digest", type=Path, default=PROJECT / "results/digests/stopping_arms_digest.json")
        p.add_argument("--expect-assignment-sha256", default=STORED_STOPPING_ASSIGNMENT_SHA256)
        p.add_argument("--check-temperatures-against", type=Path,
                       help="a strict-temperature rows file whose per-participant prior temperatures must be reproduced")
        p.add_argument("--prior-cache", type=Path, action="append", default=[], help="the prior's prefix cache (prescore)")
        p.add_argument("--passes", type=int, required=True)
        p.add_argument("--context-modes", default=",".join(CONTEXT_MODES))
        p.add_argument("--frontier-context", choices=CONTEXT_MODES, default=CAP_CONTEXT,
                       help="the context after a cap failure on the frontier (emitted: its own block, misses scored)")

    p = sub.add_parser("prescore", help="every correct prefix of the conversational assignment in one cache")
    common(p)
    p.add_argument("--temperatures", type=Path, help="not used; accepted so the common arguments can be shared")
    p.add_argument("--seed-prior-cache", type=Path, action="append", default=[], help="5-gram caches already scored")
    p.add_argument("--compare-with", type=Path, help="5-gram scores of the missing prefixes made elsewhere, compared")
    p.add_argument("--word-boundary-cache", type=Path, help="reference prior: word-boundary scores of prefixes ending in a space")
    p.add_argument("--first-character-cache", type=Path, action="append", default=[], help="reference prior: first-character caches")

    p = sub.add_parser("replay", help="frontier or transferred cells")
    common(p)
    setup_inputs(p)
    p.add_argument("--part", required=True, choices=("frontier", "transferred"))
    p.add_argument("--rules", help="comma-separated rules (default: all)")
    p.add_argument("--taus", help="comma-separated thresholds of the grid for this process (default: all)")
    p.add_argument("--seed-prior-cache", type=Path, action="append", default=[], help="emitted mode: caches to start from")
    p.add_argument("--reproduce-stored", type=Path, help="a stored secondary stopping pass this setup must reproduce first")
    p.add_argument("--reproduce-cache", type=Path, action="append", default=[], help="the stored pass's prior cache")
    p.add_argument("--model", default=REFERENCE_PRIOR, help="emitted mode, reference prior: the model to score misses with")
    p.add_argument("--revision", help="emitted mode, reference prior: the pinned snapshot (GPU session only)")
    p.add_argument("--device", default="mps")
    p.add_argument("--dtype", default="float16")

    p = sub.add_parser("refresh", help="current fixed text and the grid-floor and projection fields, on a stored digest")
    p.add_argument("--digest", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)

    p = sub.add_parser("digest", help="curves, readouts, contrasts and transferred points of one prior")
    common(p)
    setup_inputs(p)
    p.add_argument("--digest", type=Path, required=True)
    p.add_argument("--stored-stream", action="append", default=[],
                   help="RULE=PATH of a stored stream-draw pass of that rule (repeat per pass), set beside the keyed level")
    p.add_argument(OVERRIDE_FLAG, dest="allow_unpinned_environment", action="store_true")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    arguments = build_parser().parse_args(argv)
    if arguments.command == "refresh":
        stored = json.loads(Path(arguments.digest).read_text(encoding="utf-8"))
        run = {**code_provenance(), "environment": environment(), "finished": fc.now_eastern(),
               "source": {"file": _input_name(arguments.digest), "sha256": sha256_file(Path(arguments.digest))}}
        write_digest(arguments.out, refresh_digest(stored, run))
        log(f"{arguments.out}: refreshed; every stored estimate unchanged")
    elif arguments.command == "prescore":
        prescore(arguments)
    elif arguments.command == "replay":
        run_replay(arguments)
    else:
        run_digest(arguments)


if __name__ == "__main__":
    main()
