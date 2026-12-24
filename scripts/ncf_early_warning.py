"""Temporal NCF early warning on study data (authorship/early_warning.py): does the NCF arm's warning policy beat
the baseline arm's at the speed of P3v?

Every attempt of language-prior stopping (P1) is labelled by the hand-off to neural-only stopping (P0) from P1's
commit flash on the same flash sequence (harm, benefit or neutral). For each outer fold, an L2 multinomial logistic
model of the fold's training participants' attempts scores the fold's held-out participants (C chosen by an inner
participant-grouped cross-validation, the same search for every arm); a policy hands every attempt whose score
p(harm) - p(benefit) reaches a threshold to P0. Each arm's threshold sweep is read on the held-out participants at
the mean flashes per attempt of P3v, by interpolation and never beyond the curve's ends. The endpoint is the NCF
arm's accuracy per attempt minus the baseline arm's there. Intervals: participant-cluster bootstrap with every fold
model fitted again on the drawn participants, at the C its fold chose for the point estimate, in each of 200
replicates (the first 200 participant draws of run_stats' 2,000); a drawn participant keeps its folds and weighs its
multiplicity. Temperatures, thresholds and C are not chosen again within replicates. P1 and P2v are read at the same
speed along their threshold sweeps on the same attempts, and each arm's margin over the best of them and P3v (the
best simple rule at that speed) is read from the same draws.

One partition throughout: the outer folds are the nested folds of the dynamic-stopping analysis (participants
sorted and dealt with seed 0). For outer fold k the neural partial-flash temperatures and the prior temperature
are fitted on the fold's training participants only, a training participant's own rows with an inner cross-fit
(dynamic_stopping.strict_fold_inputs), and the inner folds of that cross-fit are the inner folds that choose C.
The thresholds of P1, P0, P2v and P3v of fold k are nested choices for fold k (nested.swlda8.<prior>.
choices_true_context.<rule>.by_fold), chosen on fold k's training participants, and apply to every participant in
fold k's version of the attempts: for copy-spelling the stored ones (dynamic_stopping_digest.json), for the primary
the strictly nested ones (dynamic_stopping_strict_digest.json), made under the same strict calibration as its
attempts. A complete copy-spelling run must reproduce every value of the stored copy-spelling blocks exactly, or it
writes nothing.

Parts:

* ``copy_spelling`` (secondary): the 2,196 static-collection selections of 39 participants with SWLDA, under the
  correct context and under the first 20 stored stratified permuted contexts (seeds 0 to 19; each draw one
  attempt), for the reference prior and the 5-gram; the model is fitted and read within each context.
* ``primary``: the conversational closed-loop replay under immediate correction with keyed draws, the context
  continued from the correct prefix after a cap, SWLDA, the reference prior under the word-boundary projection
  (or the first-character projection, recorded in ``projection_used``), passes 0 and 1 pooled, the stored
  conversational message assignment of the static-collection participants. P0, P2v and P3v are committed on the
  recordings of P1's own attempts, the attempts the policies are read on; each rule's own closed-loop attempts are
  kept beside them. Secondary readouts of this setting: harms averted and benefits lost, AUROC, the divergence arm,
  gradient boosting and leave-one-study-out.

Each part writes its blocks into output/ncf_early_warning_digest.json (copied to results/digests/ for a complete
run) and keeps the other part's blocks of the stored digest; a smoke run (a participant subset or fewer
replicates) starts from the empty digest and writes to another --output.

Usage:
  python scripts/ncf_early_warning.py --part copy_spelling [--workers 2] [--refit-replicates 200]
  python scripts/ncf_early_warning.py --part primary --projection word_boundary \\
      --word-boundary-cache output/g1/prior_cache_wb.parquet \\
      --first-character-cache output/free_composition/cells/prior_cache__Qwen_Qwen2.5-32B.parquet \\
      --first-character-cache output/free_composition/cells_secondary/prior_cache__Qwen_Qwen2.5-32B.parquet \\
      --first-character-cache output/g1/prior_cache_fc_missing.parquet [--workers 2]
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "scripts"))

import dynamic_stopping as ds  # noqa: E402
from authorship import early_warning as ew  # noqa: E402
from authorship.measures import replicate_draws  # noqa: E402
from authorship.provenance import (  # noqa: E402
    OVERRIDE_FLAG,
    code_provenance,
    environment,
    require_pinned_environment,
    sha256_file,
)
from authorship.sequential import fit_partial_temperatures, replay_selection  # noqa: E402
from authorship.strict_calibration import nested_temperatures  # noqa: E402
from run_stats import CLUSTER, INTERMEDIATE, OUTPUT, PRIMARY_PRIOR, SEED, full_prior_frame  # noqa: E402

DIGEST = OUTPUT / "ncf_early_warning_digest.json"
STORED_DIGEST = PROJECT / "results" / "digests" / "ncf_early_warning_digest.json"
# Thresholds of P1, P0, P2v and P3v: copy-spelling keeps the stored nested choices; the conversational primary takes
# the strictly nested choices, made under the same strict calibration as its attempts.
CHOICES_DIGESTS = {
    "copy_spelling": PROJECT / "results" / "digests" / "dynamic_stopping_digest.json",
    "primary": PROJECT / "results" / "digests" / "dynamic_stopping_strict_digest.json",
}
# Fields of the stored digest a rerun is not expected to reproduce
UNCOMPARED_KEYS = ("seconds",)
VARIANT = "swlda8"
PRIORS = (PRIMARY_PRIOR, ds.KN_PRIOR)
CONTEXTS = ("true", "permuted")
PARTS = ("copy_spelling", "primary")
PROJECTIONS = ("word_boundary", "first_character")
N_FOLDS = ds.N_FOLDS
CHOICE_RULES = {"p1": "P1", "p0": "P0", "p2v": "P2v", "p3v": "P3v"}
PASSES = (0, 1)
ENGINE_CHECK_SELECTIONS = ds.REPLAY_CHECK_SELECTIONS
SECONDARY_KEYS = ("harms_averted", "benefits_lost", "auroc", "divergence_arm", "gradient_boosting",
                  "leave_one_study_out")
BOOSTING_ARMS = ("baseline", "ncf")

DEFINITIONS = {
    "unit": "one emission attempt of language-prior stopping (P1, fused top probability at least tau), read at the "
            "flash t where P1 commits (the last recorded flash when it never reaches tau)",
    "handoff": "neural-only stopping (P0) from flash t on the same flash sequence: commit at the first flash s >= t "
               "whose neural top probability reaches P0's threshold, else at the last recorded flash, emitting the "
               "neural argmax",
    "label": "harm: P1 wrong and the hand-off right; benefit: P1 right and the hand-off wrong; neutral: otherwise",
    "identity": "accuracy per attempt of a warning policy minus P1's = harms averted - benefits lost, exactly, at "
                "every threshold and at every interpolated reading (participant-weighted shares of attempts)",
    "warning_score": "p(harm) - p(benefit) of the fold's model; a policy hands every attempt whose score reaches a "
                     "threshold to P0",
    "arms": {"baseline": list(ew.BASELINE_COLUMNS), "ncf": list(ew.ARM_COLUMNS["ncf"]),
             "divergence": list(ew.ARM_COLUMNS["divergence"])},
    "features": "read at flash t from flashes 1..t and the previous three characters (authorship.early_warning "
                "docstring); the change over the last flash sequence is the value at t minus the value at flash "
                "t - L (L the flashes of one sequence of the recording, 12 or 18 or 20), or at flash 1 when t <= L; "
                "the position class reads the character P1 is about to emit (space) and the context (word start "
                "when it is empty or ends in a space), never the target; an undefined prior share is entered as 0 "
                "with prior_share_missing set",
    "model": "L2 multinomial logistic regression on standardised features, fitted to its optimum by Newton's method "
             "(newton-cholesky, tolerance 1e-10), C in {0.01, 0.1, 1, 10} with the lowest weighted held-out log "
             "loss over the inner folds (the smaller C on a tie), the same search for every arm; gradient boosting (HistGradientBoostingClassifier, 100 iterations, learning rate 0.1, no early "
             "stopping, seed 0) is the learner sensitivity",
    "partition": "outer folds: the nested folds of the dynamic-stopping analysis (participants sorted, dealt with "
                 "seed 0); fold k's temperatures are fitted on its training participants only, training "
                 "participants' own rows with an inner cross-fit; the inner folds of the neural partial-flash "
                 "cross-fit also choose C, and the prior temperature's inner cross-fit uses its own participant-"
                 "grouped split of the full prior frame",
    "thresholds": {
        "copy_spelling": "P1, P0, P2v and P3v thresholds of fold k: the stored nested choice for fold k "
                         "(dynamic_stopping_digest.json, nested.swlda8.<prior>.choices_true_context.<rule>.by_fold), "
                         "made by BCI-Utility on fold k's training participants under the stored calibration "
                         "(temperatures cross-fitted once on the whole cohort, so a training participant's paths in "
                         "that choice were calibrated with temperatures that saw fold k's participants), applied to "
                         "every participant in fold k's version of the attempts",
        "primary": "P1, P0, P2v and P3v thresholds of fold k: the strictly nested choice for fold k "
                   "(dynamic_stopping_strict_digest.json, nested.swlda8.Qwen/Qwen2.5-32B.choices_true_context.<rule>."
                   "by_fold), made by BCI-Utility on fold k's training participants under fold k's strict "
                   "calibration, the calibration of the attempts, applied to every participant in fold k's version",
    },
    "not_rechosen_within_replicates": "intervals are 95% percentile intervals from 200 participant-cluster bootstrap "
                                      "replicates, paired across arms and rules; in each replicate every fold's model "
                                      "was refitted on the resampled training participants at the regularisation "
                                      "strength C its fold had chosen by inner cross-validation for the point "
                                      "estimate; temperatures, stopping thresholds and C were not re-chosen within "
                                      "replicates, so the intervals do not include the variability of those choices",
    "best_simple_rule": "the most accurate of P1 and P2v read at the target speed (P3v's mean flashes per attempt) "
                        "by linear interpolation along their threshold sweeps (tau 0.50, 0.55, ..., 0.95, 0.97, "
                        "0.99; P2v's tau_n at its fold's choice), and P3v at its own threshold, all on the same "
                        "held-out attempts and participant weights; a sweep that does not reach the target is not "
                        "read; each replicate takes its own maximum, so the margin over it is paired",
    "endpoint": "accuracy per attempt, NCF-arm policy minus baseline-arm policy, both read at the mean flashes per "
                "attempt of P3v on the same held-out participants (linear interpolation along each arm's threshold "
                "sweep, never beyond its ends); participant-weighted (mean of participant means)",
    "interval": "participant-cluster bootstrap, the first replicates of run_stats' draws (seed 20260726), every fold "
                "model fitted again on the drawn training participants at the C its fold chose for the point "
                "estimate, a drawn participant keeping its folds and weighing its multiplicity; percentile interval over the replicates in which the "
                "reading exists, with their number (replicates_reaching)",
    "auroc": "pooled over held-out attempts: harm against every other attempt, and harm against benefit",
    "copy_spelling": "static-collection selections with SWLDA; correct context, or the first 20 stored stratified "
                     "permuted contexts as 20 attempts of each selection; the model is fitted and read within the "
                     "context",
    "primary": "conversational closed-loop replay, immediate correction, keyed draws, context continued from the "
               "correct prefix after a cap, SWLDA, reference prior, correct context, passes 0 and 1 pooled; the "
               "comparators P0, P2v and P3v (and the P1 and P2v sweeps) are committed on the recordings of P1's own "
               "attempts, the attempts the warning policies are read on; each rule's own closed-loop attempts are "
               "kept beside them as closed_loop_<rule>",
    "leave_one_study_out": "each study's participants held out in turn, temperatures and models fitted on the other "
                           "studies; the thresholds are each participant's strictly nested 5-fold choice, made with "
                           "the held-out study's participants among the training participants, so the thresholds are "
                           "not study-held-out",
    "position_space_in_copy_spelling": "no copy-spelling target is a space, so a copy-spelling attempt in the space "
                                       "class (P1 about to emit a space) is a certain P1 error; both arms share the "
                                       "column; event_counts give how many attempts it marks",
}


def _log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


# ---------------------------------------------------------------- thresholds and folds


def _thresholds(entries: dict) -> ew.Thresholds:
    return ew.Thresholds(p1=float(entries["p1"]["tau"]), p0=float(entries["p0"]["tau"]),
                         p2v=float(entries["p2v"]["tau"]), p2v_tau_n=float(entries["p2v"]["tau_n"]),
                         p3v=float(entries["p3v"]["tau"]))


def stored_choices(digest: dict, prior: str, decoder: str = VARIANT) -> dict:
    """Thresholds by fold and by participant, and each participant's fold, from the stored nested choices."""
    choices = digest["nested"][decoder][prior]["choices_true_context"]
    by_fold = {}
    for k in range(N_FOLDS):
        entries = {}
        for field_name, rule in CHOICE_RULES.items():
            matches = [entry for entry in choices[rule]["by_fold"] if int(entry["fold"]) == k]
            if len(matches) != 1:
                raise SystemExit(f"{rule} has no single stored choice for fold {k}")
            entries[field_name] = matches[0]
        by_fold[k] = _thresholds(entries)
    participants = sorted(choices["P1"]["by_participant"])
    by_participant, folds = {}, {}
    for p in participants:
        entries = {name: choices[rule]["by_participant"][p] for name, rule in CHOICE_RULES.items()}
        fold_values = {int(entry["fold"]) for entry in entries.values()}
        if len(fold_values) != 1:
            raise SystemExit(f"the stored choices place {p} in more than one fold")
        folds[p] = fold_values.pop()
        by_participant[p] = _thresholds(entries)
        if by_participant[p] != by_fold[folds[p]]:
            raise SystemExit(f"{p}'s stored choice is not its fold's")
    return {"by_fold": by_fold, "by_participant": by_participant, "folds": folds}


# ---------------------------------------------------------------- bootstrap with refitted models

_WORKER: dict = {}


def _init_worker(state: dict) -> None:
    _WORKER.clear()
    _WORKER.update(state)


def _replicates(indices) -> list:
    state = _WORKER
    out = []
    for r in indices:
        multiplicity = np.bincount(state["draws"][r], minlength=len(state["prep"].participants))
        result = ew.evaluate(state["prep"], multiplicity, arms=state["arms"], learner=state["learner"],
                             fixed_c=state["fixed_c"])
        out.append((int(r), result["values"]))
    return out


def run_setting(prep: ew.Prepared, *, arms, learner: str, n_refit: int, workers: int, label: str,
                keep_curves: bool = False) -> dict:
    """The point estimate (models and choices kept; with ``keep_curves`` each arm's whole threshold sweep on the
    held-out participants) and ``n_refit`` replicates with every fold model refitted on the drawn participants, the
    logistic models at the C their fold chose for the point estimate."""
    started = time.time()
    point = ew.evaluate(prep, np.ones(len(prep.participants)), arms=arms, learner=learner, keep_models=True,
                        keep_curves=keep_curves)
    _log(f"{label}: point estimate ({time.time() - started:.0f} s)")
    fixed_c = ew.chosen_c(point["models"]) if learner == "logistic" else None
    draws = replicate_draws(list(prep.participants), n_refit, SEED)[1] if n_refit else np.empty((0, 0), int)
    values = {}
    if n_refit:
        state = {"prep": prep, "draws": draws, "arms": tuple(arms), "learner": learner, "fixed_c": fixed_c}
        chunks = [list(range(r, n_refit, max(1, workers * 4))) for r in range(min(n_refit, max(1, workers * 4)))]
        if workers > 1:
            with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(state,)) as pool:
                for done, part in enumerate(pool.map(_replicates, chunks), start=1):
                    values.update(dict(part))
                    _log(f"{label}: {len(values)}/{n_refit} refit replicates ({time.time() - started:.0f} s)")
        else:
            _init_worker(state)
            for chunk in chunks:
                values.update(dict(_replicates(chunk)))
                _log(f"{label}: {len(values)}/{n_refit} refit replicates ({time.time() - started:.0f} s)")
    ordered = [values[r] for r in range(n_refit)]
    intervals = {name: ew.interval_block(estimate, [v[name] for v in ordered], n_refit)
                 for name, estimate in point["values"].items()}
    identity = [abs((v[f"{arm}.accuracy"] - v["P1.accuracy"]) - (v[f"{arm}.harms_averted"] - v[f"{arm}.benefits_lost"]))
                for v in [point["values"], *ordered] for arm in arms if np.isfinite(v[f"{arm}.accuracy"])]
    return {"point": point, "intervals": intervals, "n_refit": n_refit, "seconds": time.time() - started,
            "identity_max_abs_difference": float(max(identity)) if identity else None}


def event_detail(prep: ew.Prepared) -> dict:
    """Counts of each label among the held-out attempts (each participant's own fold's version), and the
    participants with at least one harm or benefit."""
    counts = {name: 0 for name in ew.LABELS}
    with_harm, with_benefit, flagged, flagged_right = 0, 0, 0, 0
    per_participant = {}
    for i, p in enumerate(prep.participants):
        version = prep.versions[int(prep.folds[i])]
        labels = version.label[version.start[i]:version.stop[i]]
        harm, benefit = int(np.sum(labels == ew.HARM)), int(np.sum(labels == ew.BENEFIT))
        counts["harm"] += harm
        counts["benefit"] += benefit
        counts["neutral"] += int(np.sum(labels == ew.NEUTRAL))
        with_harm += harm > 0
        with_benefit += benefit > 0
        per_participant[str(p)] = {"attempts": int(len(labels)), "harm": harm, "benefit": benefit}
        rows = slice(version.start[i], version.stop[i])
        space = version.X[rows, ew.ALL_COLUMNS.index("position_space")] == 1.0
        flagged += int(space.sum())
        flagged_right += int((space & (version.p1_correct[rows] == 1.0)).sum())
    return {"attempts": int(sum(counts.values())), **counts, "participants": int(len(prep.participants)),
            "participants_with_a_harm": int(with_harm), "participants_with_a_benefit": int(with_benefit),
            "attempts_in_the_space_class": flagged, "attempts_in_the_space_class_with_p1_right": flagged_right,
            "by_participant": per_participant}


def setting_block(result: dict, prep: ew.Prepared, arms) -> dict:
    """The digest block of one setting: target, references, each arm at the target, contrasts and fold models."""
    iv = result["intervals"]
    block = {
        "n_participants": int(len(prep.participants)),
        "target": {"rule": ew.TARGET_RULE, "mean_flashes": iv["target.mean_flashes"]},
        "references": {rule: {"accuracy": iv[f"{rule}.accuracy"], "mean_flashes": iv[f"{rule}.mean_flashes"]}
                       for rule in ("P1", *ew.REFERENCE_RULES, "handoff_all",
                                    *sorted(r[: -len(".accuracy")] for r in iv
                                            if r.startswith("closed_loop_") and r.endswith(".accuracy")))},
        "label_shares": {"harm": iv["harm_share"], "benefit": iv["benefit_share"]},
        "arms": {},
        "contrasts": {},
        "fold_models": result["point"].get("models", {}),
        "refit_replicates": result["n_refit"],
        "identity_max_abs_difference": result["identity_max_abs_difference"],
        "seconds": round(result["seconds"], 1),
    }
    for arm in arms:
        entry = {metric: iv[f"{arm}.{metric}"] for metric in ew.ARM_METRICS}
        entry["minus_P3v_accuracy"] = iv[f"{arm}_minus_P3v.accuracy"]
        entry["minus_P1_accuracy"] = iv[f"{arm}_minus_P1.accuracy"]
        if f"{arm}_minus_best_rule.accuracy" in iv:
            entry["minus_best_simple_rule_accuracy"] = iv[f"{arm}_minus_best_rule.accuracy"]
            for rule in ew.SWEEP_RULES:
                entry[f"minus_{rule}_at_target_accuracy"] = iv[f"{arm}_minus_{rule}_at_target.accuracy"]
        entry["curve_mean_flashes"] = {"low": iv[f"{arm}.curve_low_mean_flashes"],
                                       "high": iv[f"{arm}.curve_high_mean_flashes"]}
        curves = result["point"].get("curves")
        if curves is not None:
            entry["sweep"] = {
                "held_out_participants": int(len(prep.participants)),
                "points": len(curves[arm]["accuracy"]),
                "note": "point estimate on the held-out participants, one point per distinct warning-score "
                        "threshold from no warning (threshold +inf, written null) to every attempt warned; "
                        "participant-weighted flashes and accuracy per attempt, harms averted and benefits lost "
                        "as shares of attempts",
                **curves[arm],
            }
        block["arms"][arm] = entry
    for arm in arms:
        if arm != "baseline" and "baseline" in arms:
            block["contrasts"][f"{arm}_minus_baseline"] = {
                metric: iv[f"{arm}_minus_baseline.{metric}"] for metric in ew.ARM_METRICS}
    if "best_rule_at_target.accuracy" in iv:
        point = result["point"]["values"]
        readings = {**{rule: point[f"{rule}_at_target.accuracy"] for rule in ew.SWEEP_RULES},
                    ew.TARGET_RULE: point[f"{ew.TARGET_RULE}.accuracy"]}
        finite = {rule: value for rule, value in readings.items() if np.isfinite(value)}
        block["simple_rules_at_target"] = {
            **{rule: {"accuracy": iv[f"{rule}_at_target.accuracy"],
                      "sweep_mean_flashes": {"low": iv[f"{rule}.sweep_low_mean_flashes"],
                                             "high": iv[f"{rule}.sweep_high_mean_flashes"]}}
               for rule in ew.SWEEP_RULES},
            ew.TARGET_RULE: {"accuracy": iv[f"{ew.TARGET_RULE}.accuracy"]},
            "best": {"accuracy": iv["best_rule_at_target.accuracy"],
                     "rule_at_point_estimate": max(finite, key=finite.get)},
            "sweep_taus": list(ew.SWEEP_TAUS),
        }
    return block


def stored_value_differences(old, new, path: str = "") -> list:
    """Dotted paths of every value of ``old`` that ``new`` does not hold exactly (keys ``new`` adds are ignored,
    as are ``UNCOMPARED_KEYS``)."""
    if isinstance(old, dict):
        if not isinstance(new, dict):
            return [path]
        out = []
        for key, value in old.items():
            if key in UNCOMPARED_KEYS:
                continue
            where = f"{path}.{key}" if path else str(key)
            out += stored_value_differences(value, new[key], where) if key in new else [where]
        return out
    if isinstance(old, list):
        if not isinstance(new, list) or len(new) != len(old):
            return [path]
        return [d for i, (a, b) in enumerate(zip(old, new)) for d in stored_value_differences(a, b, path)][:1]
    return [] if old == new else [path]


def part_blocks(digest: dict, part: str) -> dict:
    """A copy of every block one part writes."""
    if part == "copy_spelling":
        blocks = {"secondary": digest["secondary"]["copy_spelling"],
                  "event_counts": digest["event_counts"]["copy_spelling"],
                  "projection_used": digest["projection_used"]["copy_spelling"]}
    else:
        blocks = {"primary": digest["primary"], "secondary": {key: digest["secondary"][key] for key in SECONDARY_KEYS},
                  "event_counts": digest["event_counts"]["primary"],
                  "projection_used": digest["projection_used"]["primary"]}
    return copy.deepcopy(_json(blocks))


def other_part_differences(snapshot: dict, digest: dict, part: str) -> list:
    """Paths at which ``part``'s blocks in ``digest`` differ from ``snapshot``, in either direction."""
    now = part_blocks(digest, part)
    return sorted(set(stored_value_differences(snapshot, now)) | set(stored_value_differences(now, snapshot)))


def _leaves(tree) -> int:
    if isinstance(tree, dict):
        return sum(_leaves(v) for k, v in tree.items() if k not in UNCOMPARED_KEYS)
    if isinstance(tree, list):
        return sum(_leaves(v) for v in tree)
    return 1


# ---------------------------------------------------------------- copy-spelling secondary


def _engine_check(paths, stacks, targets, thresholds: ew.Thresholds, rows_by_selection: dict, n: int) -> dict:
    """unit_rows against sequential.replay_selection on the first n selections, every context."""
    checked, mismatches = 0, 0
    for j in range(min(n, len(paths))):
        for row in rows_by_selection[j]:
            k = row["context_index"]
            prior = stacks[j][k]
            p1 = replay_selection(paths[j], prior, rule="P1", tau=thresholds.p1)
            rest = replay_selection(paths[j][p1.n_flashes - 1:], prior, rule="P0", tau=thresholds.p0)
            p3v = replay_selection(paths[j], prior, rule="P3", tau=thresholds.p3v, cap_fallback="neural")
            p2v = replay_selection(paths[j], prior, rule="P2", tau=thresholds.p2v, tau_n=thresholds.p2v_tau_n,
                                   cap_fallback="neural")
            p0 = replay_selection(paths[j], prior, rule="P0", tau=thresholds.p0)
            target = int(targets[j])
            same = (row["p1_flashes"] == p1.n_flashes and row["p1_correct"] == (p1.emitted == target)
                    and row["handoff_flashes"] == p1.n_flashes - 1 + rest.n_flashes
                    and row["handoff_correct"] == (rest.emitted == target)
                    and row["p3v_flashes"] == p3v.n_flashes and row["p3v_correct"] == (p3v.emitted == target)
                    and row["p2v_flashes"] == p2v.n_flashes and row["p2v_correct"] == (p2v.emitted == target)
                    and row["p0_flashes"] == p0.n_flashes and row["p0_correct"] == (p0.emitted == target))
            checked += 1
            mismatches += not same
    if mismatches:
        raise SystemExit(f"the attempt engine disagrees with replay_selection on {mismatches} of {checked} attempts")
    return {"attempts_checked": checked, "mismatches": mismatches}


def copy_spelling_prior(model: str, settings: dict, choices: dict) -> dict:
    """Both contexts of one prior: the five fold versions of the attempts, prepared, with their checks."""
    started = time.time()
    positions = ds.static_rows(settings)
    targets, groups = ds._targets_groups(positions)
    baseline = ds._baseline()
    prefixes = baseline["context_prefix"].to_numpy()
    runs = baseline["relative_path"].to_numpy()
    trials = baseline["trial_number"].to_numpy()
    maps = ds.permutation_maps(settings["draws"])
    flash = pd.read_parquet(INTERMEDIATE / f"flash_{VARIANT}.parquet", columns=ds.KEY_COLUMNS + ["flash_masks"])
    ds._aligned(flash, f"flash_{VARIANT}.parquet")
    lengths = [ew.recording_sequence_length(flash["flash_masks"].iat[row]) for row in positions]
    folds = ds.outer_fold_map(groups)
    if settings.get("participants") is None and folds != choices["folds"]:
        raise SystemExit("the outer folds differ from the stored nested choices' folds")
    versions = {c: {} for c in CONTEXTS}
    references = {c: {} for c in CONTEXTS}
    inner, calibration, engine = {}, [], None
    for k in range(N_FOLDS):
        paths, stacks, record = ds.strict_fold_inputs(VARIANT, model, settings, k)
        thresholds = choices["by_fold"][k]
        rows = {c: [] for c in CONTEXTS}
        by_selection = {}
        for j, row in enumerate(positions):
            prefix = prefixes[row]
            contexts = [prefix] + [draw.get(int(row), prefix) for draw in maps]
            units = ew.unit_rows(paths[j], stacks[j], targets[j], thresholds, sequence_length=lengths[j],
                                 contexts=contexts)
            if k == 0 and j < ENGINE_CHECK_SELECTIONS:
                by_selection[j] = units
            for unit in units:
                unit.update(participant=groups[j], run=runs[row], trial=int(trials[row]), selection=int(row))
                rows["true" if unit["context_index"] == 0 else "permuted"].append(unit)
        if k == 0:
            engine = _engine_check(paths, stacks, targets, thresholds, by_selection, ENGINE_CHECK_SELECTIONS)
        for c in CONTEXTS:
            table = ew.attempt_table(rows[c], history_group=["run", "context_index"], history_order=["trial"])
            versions[c][k] = table
            references[c][k] = ew.references_from_table(table)
        inner[k] = {str(p): int(f) for p, f in record["neural"]["inner_fold_of_participant"].items()}
        calibration.append({"fold": k, "thresholds": thresholds._asdict(),
                            "outer_test_participants": record["outer_test_participants"],
                            "neural_outer_temperatures_by_bin": record["neural"]["outer_temperatures_by_bin"],
                            "prior_outer_temperature": record["prior"]["outer_temperature"]})
        del paths, stacks, rows
        _log(f"{model}: fold {k} calibrated and its attempts built ({time.time() - started:.0f} s)")
    out = {"calibration_by_fold": calibration, "engine_check": engine, "prepared": {}, "missing": {}}
    for c in CONTEXTS:
        tables = versions[c]
        out["missing"][c] = {str(k): {"prior_share_at_commit_undefined": int(t["prior_share_at_commit"].isna().sum()),
                                      "prior_share_missing_indicator": int(t["prior_share_missing"].sum())}
                             for k, t in tables.items()}
        out["prepared"][c] = ew.prepare(tables, references[c], folds, inner)
        out[f"n_attempts_{c}"] = int(len(tables[0]))
    out["sequence_length_counts"] = {str(v): int(n) for v, n in zip(*np.unique(lengths, return_counts=True))}
    return out


# ---------------------------------------------------------------- primary (conversational replay)


def _cache_meta(path: Path) -> dict:
    import pyarrow.parquet as pq

    stored = (pq.read_schema(path).metadata or {}).get(b"free_composition", b"{}")
    return json.loads(stored.decode()).get("prior_meta", {})


def prior_lookup(projection: str, first_character: list, word_boundary) -> tuple[dict, dict]:
    """{context: raw prior} for the projection, and where each part came from.

    Word-boundary projection: a context ending in a space from the word-boundary cache, every other context from
    the first-character caches (one value under both projections); first-character projection: every context from
    the first-character caches. Caches that disagree on a context are refused."""
    from free_composition import read_reference_priors

    lookup: dict = {}
    sources = {"first_character": [], "word_boundary": None}
    for path in first_character:
        for context, row in read_reference_priors(Path(path)).items():
            if context in lookup and not np.array_equal(lookup[context], row):
                raise SystemExit(f"the first-character caches disagree on {context!r}")
            lookup[context] = row
        sources["first_character"].append({"file": Path(path).name, "sha256": sha256_file(Path(path)),
                                           "prior_meta": _cache_meta(Path(path))})
    if projection == "word_boundary":
        if word_boundary is None:
            raise SystemExit("the word-boundary projection needs --word-boundary-cache")
        meta = _cache_meta(Path(word_boundary))
        if not meta.get("word_boundary_aware"):
            raise SystemExit(f"{Path(word_boundary).name} was not scored with the word-boundary rule")
        spaced = {c: row for c, row in read_reference_priors(Path(word_boundary)).items() if c.endswith(" ")}
        lookup = {c: row for c, row in lookup.items() if not c.endswith(" ")}
        lookup.update(spaced)
        sources["word_boundary"] = {"file": Path(word_boundary).name, "sha256": sha256_file(Path(word_boundary)),
                                    "prior_meta": meta, "n_contexts_ending_in_a_space": len(spaced)}
    return lookup, sources


def conversational_versions(partition: dict, thresholds_of_fold, *, messages, records, static_records, prior_cache,
                            prior_frame, cohort, passes, max_attempts) -> dict:
    """The attempts of every fold of a partition ({participant: fold}) under that fold's nested calibration."""
    from authorship.flashes import posterior_path, unpack_membership
    from authorship.grid import symbol_index
    from authorship.replay import SelectionBank

    raw = [posterior_path(s, unpack_membership(np.asarray(m, dtype=np.int64)), np.asarray(u, dtype=bool))
           for s, m, u in zip(static_records["flash_scores"], static_records["flash_masks"],
                              static_records["artifact_free"])]
    targets = static_records["target_symbol"].map(symbol_index).to_numpy()
    groups = static_records[CLUSTER].to_numpy()
    participants = sorted(partition)
    banks = {p: SelectionBank(records, p, np.random.default_rng(0)) for p in participants}
    versions, references, inner, calibration = {}, {}, {}, []
    started = time.time()
    for k in sorted(set(partition.values())):
        test = {p for p, f in partition.items() if f == k}
        train = sorted(set(participants) - test)
        partial = fit_partial_temperatures(raw, targets, groups, flashes_per_bin=ds.FLASHES_PER_BIN, n_folds=N_FOLDS,
                                           train_participants=train)
        outer = len(partial) - 1
        if {p for p, f in partial.fold_of.items() if f == outer} != test:
            raise SystemExit("an outer-test participant was fitted in the neural temperatures")
        prior_t = nested_temperatures(prior_frame, "prior", sorted(cohort - test))
        table, refs = ew.conversational_attempts(
            [m for m in messages if m[0] in partition], banks, prior_cache, thresholds_of_fold(k), partial,
            {p: prior_t[p] for p in participants}, passes=passes, max_attempts=max_attempts)
        table["participant"] = table["participant"].astype(str)
        versions[k] = table
        references[k] = {**ew.references_from_table(table),
                         **{f"closed_loop_{rule}": frame.assign(participant=frame["participant"].astype(str))
                            for rule, frame in refs.items()}}
        inner[k] = {str(p): int(f) for p, f in partial.fold_of.items() if f < outer}
        calibration.append({"fold": k, "outer_test_participants": sorted(test),
                            "neural_outer_temperatures_by_bin": [partial[outer][b] for b in sorted(partial[outer])],
                            "prior_outer_temperature": sorted({prior_t[p] for p in test}),
                            "n_attempts": int(len(table))})
        _log(f"fold {k}: {len(table)} attempts ({time.time() - started:.0f} s)")
    return {"versions": versions, "references": references, "inner": inner, "calibration": calibration}


def primary_blocks(main: dict, main_prep: ew.Prepared, boosting: dict | None, boosting_prep, loso: dict | None,
                   loso_prep) -> dict:
    """``primary``, the setting's secondary blocks and its event counts, from run_setting results."""
    block = setting_block(main, main_prep, ew.ARMS)
    iv = main["intervals"]
    primary = {
        "endpoint": "ncf_minus_baseline accuracy per attempt at P3v's mean flashes per attempt",
        **iv["ncf_minus_baseline.accuracy"],
        "ncf_accuracy": iv["ncf.accuracy"],
        "baseline_accuracy": iv["baseline.accuracy"],
        "ncf_minus_best_simple_rule": iv.get("ncf_minus_best_rule.accuracy"),
        "baseline_minus_best_simple_rule": iv.get("baseline_minus_best_rule.accuracy"),
        "simple_rules_at_target": block.get("simple_rules_at_target"),
        "target_mean_flashes": iv["target.mean_flashes"],
        "setting": block,
    }
    secondary = {
        "harms_averted": {arm: iv[f"{arm}.harms_averted"] for arm in ew.ARMS}
        | {"ncf_minus_baseline": iv["ncf_minus_baseline.harms_averted"],
           "divergence_minus_baseline": iv["divergence_minus_baseline.harms_averted"]},
        "benefits_lost": {arm: iv[f"{arm}.benefits_lost"] for arm in ew.ARMS}
        | {"ncf_minus_baseline": iv["ncf_minus_baseline.benefits_lost"],
           "divergence_minus_baseline": iv["divergence_minus_baseline.benefits_lost"]},
        "auroc": {arm: {"harm_vs_rest": iv[f"{arm}.auroc_harm_vs_rest"],
                        "harm_vs_benefit": iv[f"{arm}.auroc_harm_vs_benefit"]} for arm in ew.ARMS}
        | {"ncf_minus_baseline": {"harm_vs_rest": iv["ncf_minus_baseline.auroc_harm_vs_rest"],
                                  "harm_vs_benefit": iv["ncf_minus_baseline.auroc_harm_vs_benefit"]}},
        "divergence_arm": {"accuracy": iv["divergence.accuracy"],
                           "divergence_minus_baseline": block["contrasts"]["divergence_minus_baseline"],
                           "ncf_minus_divergence_accuracy_point": (
                               None if iv["ncf.accuracy"]["estimate"] is None or iv["divergence.accuracy"]["estimate"]
                               is None else iv["ncf.accuracy"]["estimate"] - iv["divergence.accuracy"]["estimate"])},
        "gradient_boosting": None if boosting is None else setting_block(boosting, boosting_prep, BOOSTING_ARMS),
        "leave_one_study_out": None if loso is None else setting_block(loso, loso_prep, ("baseline", "ncf")),
    }
    return {"primary": primary, "secondary": secondary, "event_counts": event_detail(main_prep)}


# ---------------------------------------------------------------- digest


def digest_skeleton() -> dict:
    """Every required key, empty until its part runs."""
    return {
        "description": "Temporal NCF early warning: accuracy per attempt of a warning policy that hands language-"
                       "prior stopping's attempts to neural-only stopping, NCF arm against baseline arm at P3v's "
                       "mean flashes per attempt",
        "definitions": DEFINITIONS,
        "primary": None,
        "secondary": {**{key: None for key in SECONDARY_KEYS},
                      "copy_spelling": {c: {prior: None for prior in PRIORS} for c in CONTEXTS}},
        "event_counts": {"primary": None, "copy_spelling": {c: {prior: None for prior in PRIORS} for c in CONTEXTS}},
        "projection_used": {"primary": None, "copy_spelling": None},
        "threshold_source": {part: None for part in PARTS},
        "runs": {part: None for part in PARTS},
        "checks": {part: None for part in PARTS},
    }


def starting_digest(complete: bool, stored: Path) -> dict:
    """What a run writes its part into: the skeleton for a smoke run; for a complete run the stored early-warning
    digest (so the other part's blocks are kept), refusing a file that is not one, or the skeleton when none is
    stored."""
    if not complete or not stored.exists():
        return digest_skeleton()
    digest = json.loads(stored.read_text())
    if set(digest.get("runs") or {}) != set(PARTS) or "copy_spelling" not in (digest.get("secondary") or {}):
        raise SystemExit(f"{stored} is not an early-warning digest; move it aside")
    for key, value in digest_skeleton().items():
        digest.setdefault(key, value)
    return digest


def complete_run(part: str, *, participants, refit: int, draws: int, priors, boosting: int, loso: int) -> bool:
    """Whether a run is the full one that writes the stored digest: every participant, 200 refit replicates, 20
    permuted draws, and for copy-spelling both priors, for the primary 200 boosting and leave-one-study-out
    replicates too."""
    full = participants is None and refit == ew.REFIT_REPLICATES and draws == ds.N_PERMUTED_DRAWS
    if part == "primary":
        return full and boosting == ew.REFIT_REPLICATES and loso == ew.REFIT_REPLICATES
    return full and list(priors) == list(PRIORS)


def _json(value):
    if isinstance(value, dict):
        return {str(k): _json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.ndarray):
        return _json(value.tolist())
    return value


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--part", choices=PARTS, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--refit-replicates", type=int, default=ew.REFIT_REPLICATES)
    parser.add_argument("--draws", type=int, default=ds.N_PERMUTED_DRAWS)
    parser.add_argument("--participants", type=int, default=None, help="evenly spaced subset (smoke runs)")
    parser.add_argument("--priors", default=",".join(PRIORS))
    parser.add_argument("--output", type=Path, default=DIGEST)
    parser.add_argument("--projection", choices=PROJECTIONS, default="word_boundary")
    parser.add_argument("--records", type=Path, default=INTERMEDIATE / f"flash_{VARIANT}.parquet")
    parser.add_argument("--corpora", type=Path, default=PROJECT / "data" / "replay_corpora")
    parser.add_argument("--first-character-cache", type=Path, action="append", default=[])
    parser.add_argument("--word-boundary-cache", type=Path, default=None)
    parser.add_argument("--expect-assignment-sha256", default=None)
    parser.add_argument("--max-attempts", type=int, default=20)
    parser.add_argument("--boosting-replicates", type=int, default=ew.REFIT_REPLICATES)
    parser.add_argument("--loso-replicates", type=int, default=ew.REFIT_REPLICATES)
    parser.add_argument(OVERRIDE_FLAG, dest="allow_unpinned", action="store_true")
    args = parser.parse_args(argv)
    pinned = require_pinned_environment(allow=args.allow_unpinned)
    threads = {name: os.environ.get(name) for name in ds.BLAS_VARIABLES}
    if any(value != "1" for value in threads.values()):
        raise SystemExit(f"set every BLAS thread variable to 1 before running: {threads}")
    if not 1 <= args.workers <= 4:
        raise SystemExit("use 1 to 4 worker processes")
    priors = [p.strip() for p in args.priors.split(",") if p.strip()]
    if set(priors) - set(PRIORS):
        raise SystemExit(f"priors from {list(PRIORS)}")
    complete = complete_run(args.part, participants=args.participants, refit=args.refit_replicates,
                            draws=args.draws, priors=priors, boosting=args.boosting_replicates,
                            loso=args.loso_replicates)
    if not complete and args.output.resolve() in (DIGEST.resolve(), STORED_DIGEST.resolve()):
        raise SystemExit("a smoke run writes to another --output than the digest's name")
    started = time.time()
    choices_path = CHOICES_DIGESTS[args.part]
    choices_digest = json.loads(choices_path.read_text())
    inputs = [INTERMEDIATE / name for name in ("selections.parquet", f"flash_{VARIANT}.parquet", "priors.parquet",
                                               ds.PERMUTATIONS.name)]
    provenance = {**code_provenance(), "environment": {**environment(), "pinned": pinned}, "blas_threads": threads,
                  "inputs_sha256": {p.name: sha256_file(p) for p in inputs},
                  "choices_digest": {"file": choices_path.name, "sha256": sha256_file(choices_path),
                                     "code_sha": choices_digest.get("code_sha")}}
    digest = starting_digest(complete, STORED_DIGEST)
    stored_digest_sha = sha256_file(STORED_DIGEST) if complete and STORED_DIGEST.exists() else None
    other_part = "primary" if args.part == "copy_spelling" else "copy_spelling"
    other_snapshot = part_blocks(digest, other_part)
    run = {"settings": {"part": args.part, "refit_replicates": args.refit_replicates, "draws": args.draws,
                        "participants": args.participants, "workers": args.workers, "priors": priors},
           **provenance, "complete_run": complete}
    checks = {}
    if args.part == "copy_spelling":
        stored_blocks = copy.deepcopy({"secondary": digest["secondary"]["copy_spelling"],
                                       "event_counts": digest["event_counts"]["copy_spelling"]})
        settings = {"draws": args.draws, "participants": args.participants}
        for model in priors:
            choices = stored_choices(choices_digest, model)
            built = copy_spelling_prior(model, settings, choices)
            checks[model] = {"engine_check": built["engine_check"], "missing_prior_share": built["missing"],
                             "sequence_length_counts": built["sequence_length_counts"],
                             "calibration_by_fold": built["calibration_by_fold"],
                             "n_attempts": {c: built[f"n_attempts_{c}"] for c in CONTEXTS}}
            for context in CONTEXTS:
                prep = built["prepared"][context]
                result = run_setting(prep, arms=ew.ARMS, learner="logistic", n_refit=args.refit_replicates,
                                     workers=args.workers, label=f"{model} {context}")
                block = setting_block(result, prep, ew.ARMS)
                block["n_attempts"] = built[f"n_attempts_{context}"]
                digest["secondary"]["copy_spelling"][context][model] = block
                digest["event_counts"]["copy_spelling"][context][model] = event_detail(prep)
            del built
        digest["projection_used"]["copy_spelling"] = (
            "the stored copy-spelling priors of priors.parquet, as every copy-spelling analysis; the conversational "
            "projections do not apply")
        if any(block is not None for c in CONTEXTS for block in stored_blocks["secondary"][c].values()):
            new_blocks = _json({"secondary": digest["secondary"]["copy_spelling"],
                                "event_counts": digest["event_counts"]["copy_spelling"]})
            differences = stored_value_differences(stored_blocks, new_blocks)
            if differences:
                raise SystemExit(f"{len(differences)} stored copy-spelling values were not reproduced, nothing was "
                                 f"written: {differences[:20]}")
            checks["stored_values_reproduced"] = {"stored_digest_sha256": stored_digest_sha,
                                                  "values_compared": _leaves(stored_blocks), "differences": 0}
            _log(f"every one of {_leaves(stored_blocks)} stored copy-spelling values reproduced exactly")
    else:
        from free_composition import (
            CHARACTERS_PER_PARTICIPANT,
            _assignment_digest,
            _read_records,
            _static,
            assign,
            load_targets,
        )

        from authorship.replay import PriorCache
        from authorship.validity import STATIC_CELLS

        records = _read_records(args.records)
        static_records = _static(records, STATIC_CELLS)
        static_participants = sorted(static_records[CLUSTER].unique())
        targets, corpus_inputs = load_targets(args.corpora, None, ["conversational"])
        everyone = sorted(records[CLUSTER].unique())
        assigned = assign("conversational", targets["conversational"], everyone, CHARACTERS_PER_PARTICIPANT)
        assignment_sha = _assignment_digest(assigned)
        if args.expect_assignment_sha256 and assignment_sha != args.expect_assignment_sha256:
            raise SystemExit(f"the rebuilt assignment has SHA-256 {assignment_sha}")
        messages = [m for m in assigned if m[0] in set(static_participants)]
        lookup, sources = prior_lookup(args.projection, args.first_character_cache, args.word_boundary_cache)
        cache = PriorCache(None, lookup)
        choices = stored_choices(choices_digest, PRIMARY_PRIOR)
        if set(choices["folds"]) != set(static_participants):
            raise SystemExit("the stored choices and the static-collection participants differ")
        prior_frame = full_prior_frame(ds._baseline(), ds._priors_table(), PRIMARY_PRIOR)
        cohort = set(prior_frame[CLUSTER].tolist())
        common = dict(messages=messages, records=records, static_records=static_records, prior_cache=cache,
                      prior_frame=prior_frame, cohort=cohort, passes=PASSES, max_attempts=args.max_attempts)
        folds = choices["folds"]
        built = conversational_versions(folds, lambda k: {p: choices["by_fold"][k] for p in static_participants},
                                        **common)
        prep = ew.prepare(built["versions"], built["references"], folds, built["inner"])
        main_result = run_setting(prep, arms=ew.ARMS, learner="logistic", n_refit=args.refit_replicates,
                                  workers=args.workers, label="primary", keep_curves=True)
        boosting = run_setting(prep, arms=BOOSTING_ARMS, learner="boosting", n_refit=args.boosting_replicates,
                               workers=args.workers, label="primary, gradient boosting")
        studies = sorted({p.split(":")[0] for p in static_participants})
        study_folds = {p: studies.index(p.split(":")[0]) for p in static_participants}
        loso_built = conversational_versions(study_folds, lambda k: choices["by_participant"], **common)
        loso_prep = ew.prepare(loso_built["versions"], loso_built["references"], study_folds, loso_built["inner"])
        loso = run_setting(loso_prep, arms=("baseline", "ncf"), learner="logistic", n_refit=args.loso_replicates,
                           workers=args.workers, label="primary, leave one study out")
        blocks = primary_blocks(main_result, prep, boosting, prep, loso, loso_prep)
        digest["primary"] = blocks["primary"]
        for key in SECONDARY_KEYS:
            digest["secondary"][key] = blocks["secondary"][key]
        digest["event_counts"]["primary"] = blocks["event_counts"]
        digest["projection_used"]["primary"] = {"projection": args.projection, "caches": sources}
        checks = {"assignment_sha256": assignment_sha, "n_messages": len(messages), "corpus_inputs": corpus_inputs,
                  "calibration_by_fold": built["calibration"], "leave_one_study_out_calibration": loso_built["calibration"],
                  "studies": studies}
        run["settings"].update(projection=args.projection, passes=list(PASSES), max_attempts=args.max_attempts,
                               boosting_replicates=args.boosting_replicates, loso_replicates=args.loso_replicates)
    changed = other_part_differences(other_snapshot, digest, other_part)
    if changed:
        raise SystemExit(f"the {other_part} blocks would change, nothing was written: {changed[:20]}")
    checks[f"{other_part}_blocks_unchanged"] = {"values_compared": _leaves(other_snapshot), "differences": 0}
    run["seconds"] = round(time.time() - started, 1)
    digest.setdefault("threshold_source", {part: None for part in PARTS})
    digest["threshold_source"][args.part] = {
        "file": choices_path.name, "sha256": sha256_file(choices_path), "code_sha": choices_digest.get("code_sha"),
        "path": f"nested.{VARIANT}.<prior>.choices_true_context.<rule>.by_fold"}
    digest["runs"][args.part] = run
    digest["checks"][args.part] = checks
    digest.update({key: provenance[key] for key in ("code_sha", "code_dirty", "code_files_sha256", "environment",
                                                    "blas_threads", "inputs_sha256")})
    digest["definitions"] = DEFINITIONS
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(_json(digest), indent=1, sort_keys=False) + "\n")
    _log(f"wrote {args.output} ({time.time() - started:.0f} s)")
    if complete and args.output.resolve() == DIGEST.resolve():
        STORED_DIGEST.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(DIGEST, STORED_DIGEST)
        _log(f"copied to {STORED_DIGEST.relative_to(PROJECT)}")


if __name__ == "__main__":
    main()
