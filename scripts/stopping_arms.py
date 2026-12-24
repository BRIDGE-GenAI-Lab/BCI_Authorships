"""Stopping arms under misleading context: learned commit models beside the replayed stopping rules.

The dynamic-stopping replay (scripts/dynamic_stopping.py) commits every static-collection selection by a
stopping rule on its recorded flashes. This script adds two learned commit models and sets every arm side by
side for swlda8 with the reference prior (Qwen2.5-32B) and the Kneser-Ney 5-gram, under true context and under
misleading (permuted) context:

* P0, P1, P1a, P2/P2v, P3/P3v, P4/P4v, P5/P5v and P6/P6v: the replayed rules of dynamic_stopping (390 cells);
* P7: commit at the first flash where a logistic model of ten run-time features (authorship.stopping_models)
  predicts, with probability at least tau, that the current fused argmax is the target character; P8: P7 plus
  the prior share and its missing indicator; P7v and P8v: their neural-fallback twins.

The primary commit model has no class weights, so it estimates the probability that the current fused argmax is
the target, on the same scale as P1's threshold on the fused top probability. Its threshold grid
(MODEL_TAU_GRID) is the grid of the replayed rules (0.5 to 0.99) extended down to 0.1: with balanced class
weights every fold chose 0.5, the bottom of that grid, so the grid did not hold the choice. The balanced-weight
model is kept as a sensitivity on the same grid (arms named ``*_balanced``), and its readings on the original
grid (arms ``*_balanced_grid05``, thresholds 0.5 to 0.99) are read from the same replay and checked at run time
against a digest given with ``--previous-digest``.

The commit models are fitted once per nested fold (participants dealt into 5 folds with seed 0, the folds of
the nested choice in dynamic_stopping) on the per-flash rows of the training participants only, under true
context: rows inside the model's domain (fused top probability at least 0.5), every selection weighted
equally, label = the current fused argmax is the target. A held-out participant is replayed with its own
fold's model, and that fold's tau is chosen by BCI-Utility on the training participants replayed with the same
model.

Nested readings come in two schemes, with the same point estimates. Fixed folds (``nested``, every arm): in
each bootstrap replicate a drawn participant keeps its fold, so neither a fold's model nor the choice made with
it reads a held-out participant. Dealt folds (``nested_dealt_folds``, the replayed rules only): the folds are
dealt again over the drawn participants in every replicate, as dynamic_stopping does. That scheme reproduces
the stored dynamic_stopping digest for every rule it shares; this is checked at run time, and the run stops if
any value of P1, P2v, P3v or P4v differs.

Headlines: Q2, P8v - P7v in accuracy with the KN prior, thresholds chosen under true context and read under
permuted context (true_choice_on_permuted); Q3, P4v - P3v on the same endpoint. The two-sided bootstrap p is
2 x min(share of replicates <= 0, share >= 0), floored at 1/(N + 1). The fixed-fold bootstrap holds each fold's
fitted models fixed, so for Q2 a refit check repeats 200 of its replicates with the ten fold models fitted
again on the drawn participants; its p is the one that enters the Holm correction.

Sensitivities: one participant partition (the nested folds) for the neural temperatures, the prior
temperature, the thresholds and the models; and P7 and P8 trained on true and permuted context with equal
weight.

Reported numbers come from a pinned environment with single-threaded BLAS (every BLAS thread variable set to
1); parallelism is worker processes (one per prior, then the refit replicates in chunks).

--strict-nesting reruns every arm with strictly nested calibration (strict_prior_task): for each outer fold (the
nested folds) the neural and prior temperatures are fitted on the outer-training participants only, a training
participant's own rows with an inner cross-fit (dynamic_stopping.strict_fold_inputs); the fold's rules are
replayed, its commit models are fitted on its training participants' rows and every selection is replayed with
them under that calibration. Q2's refit check refits the commit models of each fold on that fold's calibration
(strict_refit_fold_task). It writes stopping_arms_strict_digest.json and refuses the stored name.

Usage: python scripts/stopping_arms.py [--workers 3] [--replicates 2000] [--draws 20] [--refit-replicates 200]
       [--participants N (evenly spaced subset, for a smoke run)] [--priors ...] [--output path] [--strict-nesting]
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import roc_auc_score

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "scripts"))

import dynamic_stopping as ds  # noqa: E402
from authorship import stopping_models as sm  # noqa: E402
from authorship.calibration import apply_temperature, calibrated_fusion_frame, fit_temperature  # noqa: E402
from authorship.measures import replicate_draws  # noqa: E402
from authorship.sequential import PartialTemperatures, _check_paths, _lookup_temperature, calibrate_paths  # noqa: E402
from decoder_validity import code_sha, selections_path  # noqa: E402
from authorship.provenance import sha256_file  # noqa: E402
from run_stats import (  # noqa: E402
    CLUSTER,
    N_BOOTSTRAP,
    OUTPUT,
    PRIMARY_PRIOR,
    SEED,
    full_prior_frame,
    two_sided_p,
)

DIGEST = OUTPUT / "stopping_arms_digest.json"
STRICT_DIGEST = OUTPUT / "stopping_arms_strict_digest.json"
DYNAMIC_STOPPING_DIGEST = PROJECT / "results" / "digests" / "dynamic_stopping_digest.json"
PREVIOUS_DIGEST = PROJECT / "results" / "digests" / "stopping_arms_digest.json"
VARIANT = ds.PRIMARY_DECODER
PRIORS = ds.PRIORS
HEADLINE_PRIOR = ds.KN_PRIOR
HEADLINE_SCOPE = "true_choice_on_permuted"
HEADLINE_METRIC = "accuracy"
N_FOLDS = ds.N_FOLDS
CONTEXTS = ds.CONTEXTS
SCOPES = ds.NESTED_SCOPES

# The commit models' threshold grid: the replayed rules' grid (0.5 to 0.99, dynamic_stopping.TAU_GRID)
# extended down to 0.1, because the balanced-weight model chose 0.5 in every fold.
MODEL_TAU_GRID = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.925, 0.95, 0.975, 0.99)
MODEL_TAUS = np.asarray(MODEL_TAU_GRID)
ORIGINAL_GRID_MIN_TAU = 0.5

MODEL_KINDS = ("P7", "P8")
WITH_NCF = {"P7": False, "P8": True}
# Cell blocks of one commit-model weighting: every model's rule, then its neural-fallback twin.
MODEL_BASES = ("P7", "P7v", "P8", "P8v")
# Class weights of the two fitted variants (the primary model is unweighted).
WEIGHTINGS = {"unweighted": None, "balanced": "balanced"}
# Arm-name suffix of each reported model variant: (weighting, lowest threshold read).
MODEL_VARIANTS = {"": ("unweighted", 0.0), "_balanced": ("balanced", 0.0),
                  "_balanced_grid05": ("balanced", ORIGINAL_GRID_MIN_TAU)}
EXTENDED_SUFFIXES = ("", "_balanced")
MODEL_RULES = tuple(base + suffix for suffix in MODEL_VARIANTS for base in MODEL_BASES)
RULE_ARMS = ("P0", "P1", "P1a", "P2", "P2v", "P3", "P3v", "P4", "P4v", "P5", "P5v", "P6", "P6v")
ARMS = RULE_ARMS + MODEL_RULES
REPRODUCED_ARMS = ("P1", "P2v", "P3v", "P4v")
UNIFIED_RULES = ("P1", "P2v", "P3v", "P4v")
UNIFIED_ARMS = UNIFIED_RULES + tuple(f"{base}{suffix}" for suffix in MODEL_VARIANTS for base in ("P7v", "P8v"))
MIXED_ARMS = MODEL_RULES
QUESTIONS = {"Q2": ("P8v", "P7v"), "Q3": ("P4v", "P3v")}


def _model_contrasts(s: str) -> tuple[tuple[str, str], ...]:
    return ((f"P8v{s}", f"P7v{s}"), (f"P8{s}", f"P7{s}"), (f"P7v{s}", "P3v"), (f"P8v{s}", "P3v"),
            (f"P8v{s}", "P4v"), (f"P7v{s}", "P4v"), (f"P7{s}", "P1"), (f"P8{s}", "P1"), (f"P7v{s}", "P1"),
            (f"P8v{s}", "P1"), (f"P7v{s}", f"P7{s}"), (f"P8v{s}", f"P8{s}"))


RULE_CONTRASTS = (("P4v", "P3v"), ("P4v", "P2v"), ("P3v", "P2v"), ("P5v", "P3v"), ("P6v", "P3v"), ("P6v", "P4v"),
                  ("P1a", "P1"), ("P2", "P1"), ("P3", "P1"), ("P4", "P1"), ("P5", "P1"), ("P6", "P1"),
                  ("P2v", "P1"), ("P3v", "P1"), ("P4v", "P1"), ("P5v", "P1"), ("P6v", "P1"), ("P1", "P0"),
                  ("P2v", "P2"), ("P3v", "P3"), ("P4v", "P4"), ("P5v", "P5"), ("P6v", "P6"))
WEIGHTING_CONTRASTS = (("P7v", "P7v_balanced"), ("P8v", "P8v_balanced"))
CONTRASTS = sum((_model_contrasts(s) for s in MODEL_VARIANTS), ()) + RULE_CONTRASTS + WEIGHTING_CONTRASTS
DEALT_CONTRASTS = ds.NESTED_CONTRASTS + (("P4v", "P3v"), ("P4v", "P2v"), ("P3v", "P2v"), ("P5", "P1"),
                                         ("P6", "P1"), ("P5v", "P1"), ("P6v", "P1"), ("P5v", "P5"),
                                         ("P6v", "P6"), ("P5v", "P3v"), ("P6v", "P3v"))
MIXED_CONTRASTS = sum((((f"P8v{s}", f"P7v{s}"), (f"P8{s}", f"P7{s}"), (f"P7v{s}", "P3v"), (f"P8v{s}", "P3v"),
                        (f"P8v{s}", "P4v")) for s in MODEL_VARIANTS), ())
UNIFIED_CONTRASTS = (("P4v", "P3v"), ("P2v", "P1"), ("P3v", "P1"), ("P4v", "P1")) + sum(
    (((f"P8v{s}", f"P7v{s}"), (f"P7v{s}", "P3v"), (f"P8v{s}", "P3v"), (f"P8v{s}", "P4v"), (f"P7v{s}", "P1"),
      (f"P8v{s}", "P1")) for s in MODEL_VARIANTS), ())
SPCC = "seconds_per_correct_character"
EEG_NOT_REACHED = "eeg_not_reached_errors_per_100"
NESTED_METRICS = ds.NESTED_METRICS + (SPCC, EEG_NOT_REACHED)
MATCHED_OUTPUT_METRICS = ("accuracy", "utility_bits_per_min", "lm_driven_errors_per_100",
                          "phantom_agreements_per_100", SPCC)
MATCHED_CONTRASTS = sum((((f"P8{s}", f"P7{s}"), (f"P8v{s}", f"P7v{s}"), (f"P7{s}", "P1"), (f"P8{s}", "P1"),
                          (f"P7v{s}", "P1"), (f"P8v{s}", "P1"), (f"P7v{s}", "P3v"), (f"P8v{s}", "P3v"))
                         for s in MODEL_VARIANTS), ())
# Measures a model cell has no meaning for: its threshold reads the model, not the fused posterior.
MODEL_UNDEFINED = ("prior_hastened", "hastened_non_reversal")
MODEL_UNDEFINED_METRICS = ("prior_hastened_share", "non_reversal_share_among_hastened",
                           "n_participants_with_hastened")
REFIT_REPLICATES = 200
REFIT_CHUNK = 25
# Replicates of the refit check also replayed with the fixed fold models, which must equal the main bootstrap.
REFIT_FIXED_CHECKS = 3
CODE_FILES = ("scripts/stopping_arms.py", "authorship/stopping_models.py", "scripts/dynamic_stopping.py",
              "authorship/sequential.py", "authorship/source_shares.py", "authorship/calibration.py",
              "authorship/measures.py", "scripts/run_stats.py")


def _log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


# ---------------------------------------------------------------- endpoints and intervals


def seconds_per_correct_character(accuracy, seconds) -> np.ndarray:
    """Seconds per net-correct character when every error is deleted and the character reselected.

    With accuracy p, a selection adds a correct character with probability p and an error (which costs a
    deletion) otherwise, so a character takes seconds / (2p - 1) on average. At or below p = 0.5 no character is
    ever net-correct: the time is unbounded and returned as +inf, which ranks above every finite value in an
    interval (ranked_interval). A missing accuracy stays missing (NaN). For p above 0.5 it equals
    60 x log2(35) over BCI-Utility in bits per minute.
    """
    p = np.asarray(accuracy, dtype=float)
    s = np.asarray(seconds, dtype=float)
    shape = np.broadcast(p, s).shape
    p_full = np.broadcast_to(p, shape)
    s_full = np.broadcast_to(s, shape)
    out = np.full(shape, np.nan)
    defined = p_full > 0.5
    out[defined] = s_full[defined] / (2.0 * p_full[defined] - 1.0)
    out[(p_full <= 0.5) & ~np.isnan(s_full)] = np.inf
    return out


def arm_metrics(arrays: dict, rows=None) -> dict[str, np.ndarray]:
    """dynamic_stopping.cell_metrics plus seconds per correct character and the errors the EEG had not reached.

    ``eeg_not_reached_errors_per_100`` counts wrong emissions whose neural argmax at the commit flash is also
    wrong, per 100 selections: every error is LM-driven or of this kind.
    """
    metrics = ds.cell_metrics(arrays, rows)
    metrics[SPCC] = seconds_per_correct_character(metrics["accuracy"], metrics["mean_seconds"])
    metrics[EEG_NOT_REACHED] = 100.0 * (1.0 - metrics["accuracy"]) - metrics["lm_driven_errors_per_100"]
    return metrics


def two_sided_bootstrap_p(draws) -> float:
    """2 x min(share of replicates <= 0, share >= 0) over the defined replicates, floored at 1/(N + 1)."""
    values = np.asarray(draws, dtype=float)
    return two_sided_p(values[np.isfinite(values)], 0.0)


def ranked_percentile(values, q: float) -> float:
    """np.percentile (linear) over values that may hold +inf or -inf, each ranked beyond every finite value.

    Without infinities it is np.percentile itself. A percentile that falls on, or interpolates towards, an
    infinite value is that infinity.
    """
    v = np.asarray(values, dtype=float)
    if np.isnan(v).any():
        raise ValueError("drop missing values before ranking")
    if np.isfinite(v).all():
        return float(np.percentile(v, q))
    ordered = np.sort(v)
    position = q / 100.0 * (len(ordered) - 1)
    low, high = int(np.floor(position)), int(np.ceil(position))
    if np.isinf(ordered[low]) or np.isinf(ordered[high]):
        if low == high or ordered[low] == ordered[high]:
            return float(ordered[low])
        return float(ordered[high] if np.isinf(ordered[high]) else ordered[low])
    finite = v[np.isfinite(v)]
    stand_in = np.where(np.isposinf(v), finite.max() + 1.0, np.where(np.isneginf(v), finite.min() - 1.0, v))
    return float(np.percentile(stand_in, q))


def ranked_interval(point: float, draws) -> dict:
    """An interval in which replicates at +inf or -inf are ranked, not dropped (missing replicates are dropped).

    An infinite estimate or bound is stored as null with ``<field>_infinite`` = "+inf" or "-inf";
    ``replicates_ranked_infinite`` counts the infinite replicates.
    """
    values = np.asarray(draws, dtype=float)
    used = values[~np.isnan(values)]
    out: dict = {"estimate": None if np.isnan(point) else float(point), "ci_low": None, "ci_high": None,
                 "bootstrap_replicates": int(used.size), "replicates_used": int(used.size),
                 "replicates_ranked_infinite": int(np.isinf(used).sum())}
    if out["estimate"] is not None and used.size:
        out["ci_low"] = ranked_percentile(used, 2.5)
        out["ci_high"] = ranked_percentile(used, 97.5)
    for field in ("estimate", "ci_low", "ci_high"):
        if out[field] is not None and np.isinf(out[field]):
            out[f"{field}_infinite"] = "+inf" if out[field] > 0 else "-inf"
            out[field] = None
    return out


# ---------------------------------------------------------------- nested choice on fixed folds


def nested_fixed_folds(select_versions, evaluate_versions, folds, candidates: dict, n_folds: int = N_FOLDS):
    """dynamic_stopping._nested_core with the folds given and the arrays a fold reads given per fold.

    ``select_versions[k]`` and ``evaluate_versions[k]`` are participant arrays (rows aligned with ``folds``) as
    seen from held-out fold k: the cell of fold k is chosen by BCI-Utility on the other folds' rows of
    ``select_versions[k]`` and read on fold k's rows of ``evaluate_versions[k]``. Only the folds that hold a row
    are read. With the same arrays for every fold and the folds _nested_core deals, the result is
    _nested_core's (tested). Bootstrap copies of a participant keep its fold. Returns (chosen cell per rule and
    row, per-fold records, metrics per rule).
    """
    fold = np.asarray(folds, dtype=int)
    n_rows = len(fold)
    row_index = np.arange(n_rows)
    present = [k for k in range(n_folds) if (fold == k).any()]
    measures = list(evaluate_versions[present[0]])
    chosen, records, metrics = {}, {}, {}
    for rule, candidate in candidates.items():
        pick = np.full(n_rows, -1, dtype=int)
        rule_records = []
        for k in present:
            held = fold == k
            train = ~held
            if not train.any():
                raise ValueError("a fold has no training participants")
            select = select_versions[k]
            accuracy = select["correct"][:, candidate]
            flashes = select["n_flashes"][:, candidate]
            pauses = select["pause_seconds"][:, candidate] if "pause_seconds" in select else None
            train_accuracy = accuracy[train].mean(axis=0)
            train_flashes = flashes[train].mean(axis=0)
            train_pause = pauses[train].mean(axis=0) if pauses is not None else ds.PAUSE_SECONDS
            utility = ds.utility_vector(train_accuracy, train_flashes * ds.SECONDS_PER_FLASH + train_pause)
            best = int(np.argmax(utility))
            pick[held] = candidate[best]
            rule_records.append({"fold": k, "position": int(candidate[best]),
                                 "training_utility": float(utility[best]),
                                 "training_accuracy": float(train_accuracy[best]),
                                 "training_mean_flashes": float(train_flashes[best]),
                                 "held_out": np.flatnonzero(held), "training": np.flatnonzero(train)})
        at_choice = {measure: np.empty((n_rows, 1)) for measure in measures}
        for k in present:
            held = fold == k
            for measure in measures:
                at_choice[measure][held, 0] = evaluate_versions[k][measure][row_index[held], pick[held]]
        values = arm_metrics(at_choice)
        chosen[rule] = pick
        records[rule] = rule_records
        metrics[rule] = {name: float(value[0]) for name, value in values.items()}
    return chosen, records, metrics


def fold_agreement(first: dict, second: dict) -> int:
    """Participants in matching folds under the best one-to-one matching of the two fold labellings."""
    shared = sorted(set(first) & set(second), key=str)
    rows = sorted({first[p] for p in shared})
    columns = sorted({second[p] for p in shared})
    table = np.zeros((len(rows), len(columns)), dtype=int)
    for p in shared:
        table[rows.index(first[p]), columns.index(second[p])] += 1
    chosen_rows, chosen_columns = linear_sum_assignment(-table)
    return int(table[chosen_rows, chosen_columns].sum())


# ---------------------------------------------------------------- one partition for calibration


def neural_temperatures_on_folds(paths, targets, groups, fold_of: dict, flashes_per_bin: int = ds.FLASHES_PER_BIN,
                                 n_folds: int = N_FOLDS) -> PartialTemperatures:
    """sequential.fit_partial_temperatures with each participant's fold given instead of GroupKFold's.

    The same per-bin fit (calibration.fit_temperature on the other folds' rows of each 18-flash bin; a bin with
    no such rows takes the nearest lower bin's temperature), so with GroupKFold's folds the temperatures are
    identical (tested).
    """
    path_list = _check_paths(paths)
    target_array = np.asarray(targets)
    integer_targets = target_array.astype(int)
    if not np.array_equal(integer_targets, target_array):
        raise ValueError("targets must be integer symbol indices")
    group_array = np.asarray(groups)
    if not len(path_list) == len(integer_targets) == len(group_array):
        raise ValueError("paths, targets and groups must have the same length")
    missing = sorted({g for g in group_array.tolist() if g not in fold_of}, key=str)
    if missing:
        raise ValueError(f"{len(missing)} group(s) have no fold: {missing[:5]}")
    folds = np.array([fold_of[g] for g in group_array.tolist()], dtype=int)
    n_bins = (max(len(path) for path in path_list) - 1) // flashes_per_bin + 1
    rows_by_bin, targets_by_bin, folds_by_bin = [], [], []
    for bin_index in range(n_bins):
        low, high = bin_index * flashes_per_bin, (bin_index + 1) * flashes_per_bin
        members = [i for i, path in enumerate(path_list) if len(path) > low]
        blocks = [path_list[i][low:high] for i in members]
        lengths = np.array([len(block) for block in blocks])
        rows_by_bin.append(np.concatenate(blocks))
        targets_by_bin.append(np.repeat(integer_targets[members], lengths))
        folds_by_bin.append(np.repeat(folds[members], lengths))
    temperatures = []
    for fold in range(n_folds):
        by_bin: dict[int, float] = {}
        for bin_index in range(n_bins):
            training = folds_by_bin[bin_index] != fold
            if training.any():
                by_bin[bin_index] = float(fit_temperature(rows_by_bin[bin_index][training],
                                                          targets_by_bin[bin_index][training]))
            else:
                by_bin[bin_index] = _lookup_temperature(by_bin, bin_index)
        temperatures.append(by_bin)
    fold_map = {label: int(fold) for label, fold in zip(group_array.tolist(), folds.tolist())}
    return PartialTemperatures(temperatures, fold_map, flashes_per_bin)


def prior_temperatures_on_folds(lm_rows, targets, participants, fold_of: dict,
                                n_folds: int = N_FOLDS) -> list[float]:
    """One prior temperature per fold, fitted on every row whose participant is not in that fold.

    The fit of calibration.calibrated_fusion_frame (fit_temperature on the other folds' rows), so with its
    GroupKFold folds the temperatures are identical (tested). A participant outside ``fold_of`` (in the cohort
    but not in the replay) is a training row of every fold and is never held out.
    """
    lm = np.asarray(lm_rows, dtype=float)
    target_array = np.asarray(targets, dtype=int)
    row_fold = np.array([fold_of.get(p, -1) for p in np.asarray(participants).tolist()], dtype=int)
    return [float(fit_temperature(lm[row_fold != k], target_array[row_fold != k])) for k in range(n_folds)]


def prior_stacks_with_temperatures(model: str, settings: dict, t_lm: np.ndarray) -> np.ndarray:
    """dynamic_stopping.prior_stacks with the prior temperature of every selections.parquet row given.

    The same lookups and apply_temperature calls, so the original temperatures reproduce prior_stacks exactly
    (checked at run time).
    """
    baseline = ds._baseline()
    priors = ds._priors_table()
    table = priors[priors["prior_model"] == model]
    lookup = {prefix: np.asarray(p, dtype=float) for prefix, p in zip(table["context_prefix"], table["p_lm"])}
    positions = ds.static_rows(settings)
    maps = ds.permutation_maps(settings["draws"])
    true_prefix = baseline["context_prefix"].to_numpy()
    stacks = np.empty((len(positions), 1 + len(maps), ds.N_SYMBOLS))
    for j, row in enumerate(positions):
        prefix = true_prefix[row]
        stacks[j, 0] = apply_temperature(lookup[prefix], t_lm[row])
        for d, draw in enumerate(maps):
            stacks[j, 1 + d] = apply_temperature(lookup[draw.get(int(row), prefix)], t_lm[row])
    return stacks


# ---------------------------------------------------------------- model arms


def model_grid(first_cell: int) -> pd.DataFrame:
    """Cells of the model arms, numbered from ``first_cell``.

    For each weighting (unweighted, then balanced) the rules P7, P7v, P8 and P8v over MODEL_TAU_GRID. ``rule`` is
    the arm name of the extended grid (``P7``, ``P7_balanced``); ``base`` the rule; ``weighting`` the variant.
    """
    rows = []
    for weighting in WEIGHTINGS:
        suffix = "" if weighting == "unweighted" else "_balanced"
        for base in MODEL_BASES:
            rows += [{"rule": base + suffix, "base": base, "weighting": weighting, "tau": float(tau),
                      **{c: np.nan for c in ds.THRESHOLD_COLUMNS}} for tau in MODEL_TAU_GRID]
    grid = pd.DataFrame(rows)
    grid.insert(0, "cell", first_cell + np.arange(len(grid)))
    return grid


def model_candidates(mgrid: pd.DataFrame) -> dict[str, np.ndarray]:
    """Positions (within the model grid, tau ascending) of every model arm; ``*_balanced_grid05`` keeps tau >= 0.5."""
    out = {}
    for suffix, (weighting, lowest) in MODEL_VARIANTS.items():
        for base in MODEL_BASES:
            mask = ((mgrid["weighting"] == weighting) & (mgrid["base"] == base) & (mgrid["tau"] >= lowest)).to_numpy()
            out[base + suffix] = np.flatnonzero(mask)
    return out


def model_cell_outcomes(signals: dict, scores: np.ndarray, target: int, taus=MODEL_TAUS) -> dict[str, np.ndarray]:
    """(K, 2T) outcomes of one commit model: cells 0..T-1 its rule, T..2T-1 the neural-fallback twin.

    The commit flash is sm.first_commits on the model scores inside the domain; a triggered commit emits the
    fused argmax there, a capped one the fused argmax (rule) or the neural argmax (twin). Outcome columns are
    those of dynamic_stopping._outcomes; prior_hastened is undefined (NaN) for a model cell. ``domain_delayed``
    marks a commit the domain floor held back: some earlier flash, or the last one, reached tau outside it.
    """
    eligible = signals["fused_top_p"] >= sm.DOMAIN_FUSED_TOP_P
    index, capped = sm.first_commits(scores, eligible, taus)
    free_index, free_capped = sm.first_commits(scores, np.ones_like(eligible), taus)
    delayed = (free_index < index) | (capped & ~free_capped)
    fused_argmax = np.take_along_axis(signals["fused_argmax"], index, axis=1)
    neural_argmax = signals["neural_argmax"][index]
    ncf = np.take_along_axis(signals["ncf"], index, axis=1)
    emitted = np.concatenate([fused_argmax, np.where(capped, neural_argmax, fused_argmax)], axis=1)
    neural = np.concatenate([neural_argmax, neural_argmax], axis=1)
    cap = np.concatenate([capped, capped], axis=1)
    correct = emitted == target
    neural_correct = neural == target
    undefined = np.full(emitted.shape, np.nan)
    return {
        "n_flashes": np.concatenate([index + 1, index + 1], axis=1).astype(float),
        "correct": correct.astype(float),
        "neural_correct": neural_correct.astype(float),
        "lm_driven_error": (~correct & neural_correct).astype(float),
        "lm_driven_error_capped": (~correct & neural_correct & cap).astype(float),
        "phantom_agreement": (correct & ~neural_correct).astype(float),
        "phantom_agreement_capped": (correct & ~neural_correct & cap).astype(float),
        "prior_hastened": undefined,
        "hastened_non_reversal": undefined.copy(),
        "reversal": (emitted != neural).astype(float),
        "capped": cap.astype(float),
        "ncf": np.concatenate([ncf, ncf], axis=1),
        "domain_delayed": np.concatenate([delayed, delayed], axis=1).astype(float),
    }


def training_groups(selections, contexts, n_draws: int, mixed: bool) -> tuple[np.ndarray, dict]:
    """Group code and total weight of every training row's (selection, context).

    Context 0 is the true context, 1..n_draws the permuted draws. Under true-context training every row is a
    true-context row and every selection weighs 1. Under mixed training a selection's true context weighs 1 and
    each of its n_draws permuted contexts 1 / n_draws, so true and permuted context carry equal weight.
    """
    selection_array = np.asarray(selections, dtype=np.int64)
    context_array = np.asarray(contexts, dtype=np.int64)
    if not mixed and (context_array != 0).any():
        raise ValueError("true-context training takes true context rows only")
    codes = selection_array * (n_draws + 1) + context_array
    weights = {int(code): (1.0 if code % (n_draws + 1) == 0 else 1.0 / n_draws) for code in np.unique(codes)}
    return codes, weights


def training_rows(paths, stacks, targets, groups, *, mixed: bool) -> dict:
    """In-domain per-flash rows for the commit models: features (12 columns), labels, groups and participants."""
    features, labels, selections, contexts, participants = [], [], [], [], []
    for i, path in enumerate(paths):
        use = np.arange(stacks.shape[1]) if mixed else np.array([0])
        signals = sm.flash_signals(path, stacks[i, use])
        domain = signals["fused_top_p"] >= sm.DOMAIN_FUSED_TOP_P
        for j, context in enumerate(use):
            rows = domain[j]
            n = int(rows.sum())
            if not n:
                continue
            features.append(signals["features"][j][rows])
            labels.append((signals["fused_argmax"][j][rows] == targets[i]).astype(np.int64))
            selections.append(np.full(n, i))
            contexts.append(np.full(n, int(context)))
            participants.append(np.full(n, groups[i], dtype=object))
    selection_array = np.concatenate(selections)
    context_array = np.concatenate(contexts)
    codes, weights = training_groups(selection_array, context_array, stacks.shape[1] - 1, mixed)
    return {"features": np.vstack(features), "labels": np.concatenate(labels), "codes": codes, "weights": weights,
            "selections": selection_array, "contexts": context_array, "participants": np.concatenate(participants)}


def fit_models(rows: dict, fold_of: dict, class_weight) -> tuple[dict, dict]:
    """P7 and P8 models of every fold for one weighting, and their fit records."""
    models, records = {}, {}
    row_fold = pd.Series(rows["participants"]).map(fold_of).to_numpy(dtype=int)
    for kind in MODEL_KINDS:
        names = sm.feature_names(with_ncf=WITH_NCF[kind])
        matrix = rows["features"][:, :len(names)]
        models[kind] = sm.fit_fold_models(matrix, rows["labels"], rows["codes"], rows["participants"], fold_of,
                                          group_weights=rows["weights"], class_weight=class_weight)
        records[kind] = {}
        for fold, model in models[kind].items():
            train = row_fold != fold
            held = {p for p, f in fold_of.items() if f == fold}
            seen = set(pd.unique(rows["participants"][train]).tolist())
            if seen & held:
                raise RuntimeError("a held-out participant's row reached its fold's commit model")
            scaler, classifier = model[0], model[-1]
            records[kind][str(fold)] = {
                "n_training_rows": int(train.sum()),
                "n_training_selections": int(np.unique(rows["selections"][train]).size),
                "n_training_participants": len(seen),
                "held_out_participants_in_training": 0,
                "positive_share_of_rows": float(rows["labels"][train].mean()),
                "n_rows_ncf_missing": int(rows["features"][train, -1].sum()),
                "n_iter": int(np.max(classifier.n_iter_)),
                "standardized_coefficients": {n: float(c) for n, c in zip(names, classifier.coef_[0])},
                "intercept": float(classifier.intercept_[0]),
                "feature_mean": {n: float(v) for n, v in zip(names, scaler.mean_)},
                "feature_scale": {n: float(v) for n, v in zip(names, scaler.scale_)},
            }
    return models, records


def _selection_model_outcomes(signals: dict, kinds: dict, fold: int, target: int, auroc=None) -> dict:
    """(K, 4T) outcomes of one weighting's P7, P7v, P8 and P8v cells under fold ``fold``'s models."""
    blocks = []
    for kind in MODEL_KINDS:
        width = len(sm.feature_names(with_ncf=WITH_NCF[kind]))
        scores = sm.commit_probability(kinds[kind][fold], signals["features"][..., :width])
        blocks.append(model_cell_outcomes(signals, scores, target))
        if auroc is not None:
            eligible = signals["fused_top_p"] >= sm.DOMAIN_FUSED_TOP_P
            labels = signals["fused_argmax"] == target
            for context, use in (("true", slice(0, 1)), ("permuted", slice(1, None))):
                mask = eligible[use]
                auroc[kind][context]["scores"].append(scores[use][mask])
                auroc[kind][context]["labels"].append(labels[use][mask])
    return {measure: np.concatenate([block[measure] for block in blocks], axis=1) for measure in blocks[0]}


def _store_contexts(target: dict, i: int, values: dict) -> None:
    """Row i of the true-context arrays and the permuted-draw mean (NaN-aware for NCF and undefined measures)."""
    for measure in ds.OUTCOME_COLUMNS:
        target["true"][measure][i] = values[measure][0]
        if measure == "ncf" or measure in MODEL_UNDEFINED:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                target["permuted"][measure][i] = np.nanmean(values[measure][1:], axis=0)
        else:
            target["permuted"][measure][i] = values[measure][1:].mean(axis=0)


def model_replay(paths, stacks, targets, groups, model_sets: dict, fold_of: dict, collect_mode: str | None = None):
    """Outcomes of the model cells for every selection under every fold's models.

    ``model_sets`` is {mode: {weighting: {kind: {fold: model}}}}. Returns (outcomes, delayed, auroc):
    ``outcomes[mode][k][context][measure]`` is (n_selections, 8T) with fold k's models replaying every
    selection (cells in model_grid order); a selection's own fold is its held-out replay.
    ``delayed[mode][context]`` holds the held-out replay's domain_delayed flags. With ``collect_mode`` the held-out
    per-flash scores and labels inside the domain are kept per weighting (true context and pooled permuted draws)
    for a descriptive discrimination check.
    """
    n_selections = len(paths)
    n_cells = len(WEIGHTINGS) * len(MODEL_BASES) * len(MODEL_TAUS)
    out = {mode: [{context: {m: np.empty((n_selections, n_cells)) for m in ds.OUTCOME_COLUMNS}
                   for context in CONTEXTS} for _ in range(N_FOLDS)] for mode in model_sets}
    delayed = {mode: {context: np.empty((n_selections, n_cells)) for context in CONTEXTS} for mode in model_sets}
    auroc = {weighting: {kind: {context: {"scores": [], "labels": []} for context in CONTEXTS}
                         for kind in MODEL_KINDS} for weighting in WEIGHTINGS}
    for i, path in enumerate(paths):
        signals = sm.flash_signals(path, stacks[i])
        own = fold_of[groups[i]]
        for mode, weightings in model_sets.items():
            for k in range(N_FOLDS):
                parts = []
                for weighting in WEIGHTINGS:
                    collect = auroc[weighting] if (mode == collect_mode and k == own) else None
                    parts.append(_selection_model_outcomes(signals, weightings[weighting], k, int(targets[i]),
                                                           collect))
                values = {m: np.concatenate([part[m] for part in parts], axis=1) for m in parts[0]}
                _store_contexts(out[mode][k], i, values)
                if k == own:
                    delayed[mode]["true"][i] = values["domain_delayed"][0]
                    delayed[mode]["permuted"][i] = values["domain_delayed"][1:].mean(axis=0)
    return out, delayed, auroc


def participant_model_arrays(outcomes: dict, groups, participants) -> dict[str, np.ndarray]:
    """Participant x cell arrays of model-cell outcomes, keyed like dynamic_stopping.participant_arrays.

    Means over each participant's selections; NCF where defined, with its missing count. The prior-hastened
    measures are undefined for a model cell and stay NaN (tested against participant_table).
    """
    group_array = np.asarray(groups, dtype=object)
    n_cells = outcomes["correct"].shape[1]
    arrays = {m: np.empty((len(participants), n_cells)) for m in ds._ARRAY_MEASURES}
    for row, participant in enumerate(participants):
        mine = group_array == participant
        if not mine.any():
            raise ValueError(f"participant {participant} has no selection")
        for measure in ds.MEAN_COLUMNS:
            arrays[measure][row] = (np.full(n_cells, np.nan) if measure in MODEL_UNDEFINED
                                    else outcomes[measure][mine].mean(axis=0))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            arrays["ncf"][row] = np.nanmean(outcomes["ncf"][mine], axis=0)
        arrays["n_ncf_missing"][row] = np.isnan(outcomes["ncf"][mine]).sum(axis=0)
        arrays["n_selections"][row] = mine.sum()
        arrays["non_reversal_share"][row] = np.nan
        arrays["hastened_sum"][row] = np.nan
    return arrays


def held_out_arrays(versions: list, folds: np.ndarray) -> dict[str, np.ndarray]:
    """Participant arrays where each participant row comes from its own fold's version (its held-out replay)."""
    out = {m: np.empty_like(values) for m, values in versions[0].items()}
    for k, arrays in enumerate(versions):
        mine = folds == k
        for measure, values in arrays.items():
            out[measure][mine] = values[mine]
    return out


def _join(first: dict, second: dict) -> dict:
    return {m: np.concatenate([first[m], second[m]], axis=1) for m in first}


def _check_model_engine(paths, stacks, targets, models: dict, n: int = ds.REPLAY_CHECK_SELECTIONS) -> dict:
    """The vectorised model replay against sm.commit_flash flash by flash, and the fused posterior vs the engine."""
    compared, mismatched, fused_gap = 0, 0, 0.0
    for i in range(min(n, len(paths))):
        signals = sm.flash_signals(paths[i], stacks[i])
        log_rows = np.log(np.maximum(paths[i], ds.PROBABILITY_FLOOR))
        engine = ds._softmax(log_rows[None] + np.log(np.maximum(stacks[i], ds.PROBABILITY_FLOOR))[:, None, :])
        fused_gap = max(fused_gap, float(np.abs(engine - signals["fused"]).max()))
        eligible = signals["fused_top_p"] >= sm.DOMAIN_FUSED_TOP_P
        for kind in MODEL_KINDS:
            width = len(sm.feature_names(with_ncf=WITH_NCF[kind]))
            scores = sm.commit_probability(models[kind][0], signals["features"][..., :width])
            outcomes = model_cell_outcomes(signals, scores, int(targets[i]))
            for k in sorted({0, stacks.shape[1] - 1}):
                for j, tau in enumerate(MODEL_TAUS):
                    for offset, fallback in ((0, "fused"), (len(MODEL_TAUS), "neural")):
                        commit = sm.commit_flash(scores[k], float(tau), len(paths[i]), cap_fallback=fallback,
                                                 eligible=eligible[k])
                        row = commit.n_flashes - 1
                        emitted = (int(signals["fused_argmax"][k, row]) if commit.emits == "fused"
                                   else int(signals["neural_argmax"][row]))
                        cell = offset + j
                        same = (outcomes["n_flashes"][k, cell] == commit.n_flashes
                                and outcomes["capped"][k, cell] == float(commit.capped)
                                and outcomes["correct"][k, cell] == float(emitted == targets[i]))
                        compared += 1
                        mismatched += int(not same)
    return {"n_commits_compared": compared, "n_mismatched": mismatched,
            "fused_vs_engine_max_abs_difference": fused_gap}


# ---------------------------------------------------------------- one prior


def _context_arrays(paths, stacks, targets, groups, grid) -> tuple[np.ndarray, dict, dict]:
    """Participants, participant arrays per context and curve frames of the replayed rules."""
    true, permuted = ds.replay_contexts(paths, stacks, targets, grid)
    arrays, curves, participants = {}, {}, None
    for context, outcomes in (("true", true), ("permuted", permuted)):
        frame = ds.cells_frame(outcomes, groups, grid)
        people, cell_ids, context_arrays = ds.participant_arrays(ds.participant_table(frame))
        if participants is not None and not np.array_equal(people, participants):
            raise RuntimeError("contexts disagree on the participants")
        if not np.array_equal(cell_ids, grid["cell"].to_numpy()):
            raise RuntimeError("a context lacks cells of the grid")
        participants = people
        arrays[context] = context_arrays
        curves[context] = ds.aggregate(frame)
    return participants, arrays, curves


def _model_arm_block(paths, stacks, targets, groups, participants, fold_of, *, modes: dict,
                     collect_mode: str | None = None):
    """Fit the commit models of every mode and weighting, replay them and return the per-fold participant arrays."""
    fitted, records = {}, {}
    for mode, mixed in modes.items():
        rows = training_rows(paths, stacks, targets, groups, mixed=mixed)
        fitted[mode], by_weighting = {}, {}
        for weighting, class_weight in WEIGHTINGS.items():
            fitted[mode][weighting], by_weighting[weighting] = fit_models(rows, fold_of, class_weight)
        records[mode] = {"n_rows": int(len(rows["labels"])),
                         "n_rows_ncf_missing": int(rows["features"][:, -1].sum()),
                         "positive_share_of_rows": float(rows["labels"].mean()),
                         "n_selections_with_rows": int(np.unique(rows["selections"]).size),
                         "by_weighting": by_weighting}
        del rows
    outcomes, delayed, auroc = model_replay(paths, stacks, targets, groups, fitted, fold_of, collect_mode)
    versions, delayed_arrays = {}, {}
    for mode in modes:
        versions[mode] = {context: [participant_model_arrays(outcomes[mode][k][context], groups, participants)
                                    for k in range(N_FOLDS)] for context in CONTEXTS}
        delayed_arrays[mode] = {}
        for context in CONTEXTS:
            share = {**outcomes[mode][0][context], "correct": delayed[mode][context]}
            delayed_arrays[mode][context] = participant_model_arrays(share, groups, participants)["correct"]
    return fitted, records, versions, delayed_arrays, auroc


def _auroc_block(collected: dict) -> dict:
    out = {}
    for weighting, by_kind in collected.items():
        out[weighting] = {}
        for context in CONTEXTS:
            entry = {}
            for kind in MODEL_KINDS:
                parts = by_kind[kind][context]
                scores = np.concatenate(parts["scores"]) if parts["scores"] else np.array([])
                labels = np.concatenate(parts["labels"]) if parts["labels"] else np.array([])
                entry[kind] = (float(roc_auc_score(labels, scores)) if labels.size and np.unique(labels).size == 2
                               else None)
                entry["n_rows"] = int(labels.size)
                entry["positive_share"] = float(labels.mean()) if labels.size else None
            entry["P8_minus_P7"] = None if entry["P7"] is None or entry["P8"] is None else entry["P8"] - entry["P7"]
            out[weighting][context] = entry
    return out


def _choices(records: dict, chosen: dict, grid: pd.DataFrame, participants, folds) -> dict:
    """Each rule's choice by fold and by participant, as dynamic_stopping's nested_choices_true_context."""

    def params(position: int) -> dict:
        cell = grid.iloc[position]
        out = {"cell": int(cell["cell"]), "tau": float(cell["tau"])}
        base = ds.BASE_RULE.get(cell["rule"])
        if base in ds.RULE_THRESHOLDS:
            column = ds.RULE_THRESHOLDS[base][0]
            out[column] = float(cell[column])
        return out

    return {rule: {"by_fold": [{"fold": r["fold"], **params(r["position"]),
                                "training_utility_bits_per_min": r["training_utility"],
                                "training_accuracy": r["training_accuracy"],
                                "training_mean_flashes": r["training_mean_flashes"],
                                "n_training_participants": int(len(r["training"])),
                                "n_held_out_participants": int(len(r["held_out"]))} for r in rule_records],
                   "by_participant": {str(p): {"fold": int(folds[i]), **params(int(chosen[rule][i]))}
                                      for i, p in enumerate(participants)}}
            for rule, rule_records in records.items()}


def _scope_contexts(scope: str) -> tuple[str, str]:
    return ("true" if scope != "permuted" else "permuted"), ("permuted" if scope != "true" else "true")


class ArmsStatistic:
    """Matched-speed and nested readings of every arm and both sensitivities, as one vector per replicate."""

    def __init__(self, participants, folds, main: dict, mixed: dict, unified: dict):
        self.participants = np.asarray(participants, dtype=object)
        self.folds = np.asarray(folds, dtype=int)
        self.main, self.mixed, self.unified = main, mixed, unified
        self.curve_index = {name: i for i, name in enumerate(main["curves"])}
        self.matched_metric_index = [ds.MATCHED_METRICS.index(m) for m in MATCHED_OUTPUT_METRICS[:-1]]
        self.names = self._names()

    def _names(self) -> list[str]:
        names = []
        targets = ds.MATCHED_FLASHES
        for context in CONTEXTS:
            for curve in self.main["curves"]:
                names += [f"matched|{context}|{curve}|{t}|{m}" for t in targets for m in MATCHED_OUTPUT_METRICS]
            for a, b in MATCHED_CONTRASTS:
                names += [f"matched|{context}|{a}-{b}|{t}|{m}" for t in targets for m in MATCHED_OUTPUT_METRICS]
        for curve in self.main["curves"]:
            names += [f"matched|permuted-true|{curve}|{t}|{m}" for t in targets for m in MATCHED_OUTPUT_METRICS]
        for block, arms, contrasts in (("nested_dealt", RULE_ARMS, DEALT_CONTRASTS), ("nested", ARMS, CONTRASTS),
                                       ("mixed", MIXED_ARMS, MIXED_CONTRASTS),
                                       ("unified", UNIFIED_ARMS, UNIFIED_CONTRASTS)):
            for scope in SCOPES:
                names += [f"{block}|{scope}|{arm}|{m}" for arm in arms for m in NESTED_METRICS]
                names += [f"{block}|{scope}|{a}-{b}|{m}" for a, b in contrasts for m in NESTED_METRICS]
        return names

    def _matched(self, arrays: dict, rows) -> np.ndarray:
        metrics = arm_metrics(arrays, rows)
        block = ds._matched_block(metrics, self.main["curves"], ds.PAUSE_SECONDS)
        seconds = np.array([t * ds.SECONDS_PER_FLASH + ds.PAUSE_SECONDS for t in ds.MATCHED_FLASHES])
        accuracy = block[:, :, ds.MATCHED_METRICS.index("accuracy")]
        per_correct = seconds_per_correct_character(accuracy, seconds[None, :])
        return np.concatenate([block[:, :, self.matched_metric_index], per_correct[:, :, None]], axis=2)

    @staticmethod
    def _rows(arrays: dict, rows) -> dict:
        return {m: v[rows] for m, v in arrays.items()}

    def _fixed(self, versions: dict, rows, folds, candidates: dict) -> dict:
        out = {}
        for scope in SCOPES:
            select_context, evaluate_context = _scope_contexts(scope)
            select = [self._rows(v, rows) for v in versions[select_context]]
            evaluate = select if select_context == evaluate_context else [
                self._rows(v, rows) for v in versions[evaluate_context]]
            out[scope] = nested_fixed_folds(select, evaluate, folds, candidates)[2]
        return out

    @staticmethod
    def _vector(metrics: dict, arms, contrasts, extra: dict | None = None) -> list[np.ndarray]:
        pool = {**(extra or {}), **metrics}
        parts = []
        with np.errstate(invalid="ignore"):
            for arm in arms:
                parts.append(np.array([pool[arm][m] for m in NESTED_METRICS]))
            for a, b in contrasts:
                parts.append(np.array([pool[a][m] - pool[b][m] for m in NESTED_METRICS]))
        return parts

    def __call__(self, rows: np.ndarray) -> np.ndarray:
        parts = []
        blocks = {}
        with np.errstate(invalid="ignore"):
            for context in CONTEXTS:
                block = self._matched(self.main["held_out"][context], rows)
                blocks[context] = block
                parts.append(block.ravel())
                for a, b in MATCHED_CONTRASTS:
                    parts.append((block[self.curve_index[a]] - block[self.curve_index[b]]).ravel())
            parts.append((blocks["permuted"] - blocks["true"]).ravel())

        labels = self.participants[rows]
        folds = self.folds[rows]
        n_per_scope = len(NESTED_METRICS) * (len(RULE_ARMS) + len(DEALT_CONTRASTS))
        if len(set(labels)) < N_FOLDS:
            parts.append(np.full(len(SCOPES) * n_per_scope, np.nan))
        else:
            for scope in SCOPES:
                select_context, evaluate_context = _scope_contexts(scope)
                select = self._rows(self.main["held_out"][select_context], rows)
                evaluate = select if select_context == evaluate_context else self._rows(
                    self.main["held_out"][evaluate_context], rows)
                _, _, metrics = ds._nested_core(select, evaluate, labels, self.main["rule_candidates"], N_FOLDS,
                                                ds.NESTED_SEED)
                for values in metrics.values():
                    values[SPCC] = float(seconds_per_correct_character(values["accuracy"], values["mean_seconds"]))
                    values[EEG_NOT_REACHED] = 100.0 * (1.0 - values["accuracy"]) - values["lm_driven_errors_per_100"]
                parts += self._vector(metrics, RULE_ARMS, DEALT_CONTRASTS)

        main = self._fixed(self.main["versions"], rows, folds, self.main["candidates"])
        for scope in SCOPES:
            parts += self._vector(main[scope], ARMS, CONTRASTS)
        mixed = self._fixed(self.mixed["versions"], rows, folds, self.mixed["candidates"])
        for scope in SCOPES:
            parts += self._vector(mixed[scope], MIXED_ARMS, MIXED_CONTRASTS, extra=main[scope])
        unified = self._fixed(self.unified["versions"], rows, folds, self.unified["candidates"])
        for scope in SCOPES:
            parts += self._vector(unified[scope], UNIFIED_ARMS, UNIFIED_CONTRASTS)
        return np.concatenate(parts)


def _bootstrap(statistic: ArmsStatistic, participants, replicates: int, keep: list[str]) -> tuple[dict, dict]:
    """dynamic_stopping.bootstrap_vector, ranking infinite seconds-per-correct-character replicates.

    The replicate values of the ``keep`` entries are returned for their p values; every seconds-per-correct-
    character entry is recomputed by ranked_interval (bootstrap_vector drops non-finite replicates).
    """
    spcc = [name for name in statistic.names if name.endswith(f"|{SPCC}")]
    tracked = list(dict.fromkeys(keep + spcc))
    index = [statistic.names.index(name) for name in tracked]
    recorded = []

    def recording(rows: np.ndarray) -> np.ndarray:
        values = statistic(rows)
        recorded.append(values[index])
        return values

    intervals = ds.bootstrap_vector(participants, recording, statistic.names, n_replicates=replicates, seed=SEED)
    matrix = np.vstack(recorded)
    point, draws = matrix[-1], matrix[:-1]
    for j, name in enumerate(tracked):
        if name in spcc:
            intervals[name] = ranked_interval(point[j], draws[:, j])
    return intervals, {name: draws[:, tracked.index(name)] for name in keep}


def _model_curve_rows(arrays: dict, delayed: np.ndarray, grid: pd.DataFrame, participants) -> list[dict]:
    """Participant-weighted curve rows (one per model cell) from held-out arrays, as dynamic_stopping.aggregate."""
    metrics = arm_metrics(arrays)
    frame = grid.copy().reset_index(drop=True)
    frame["n_selections"] = arrays["n_selections"].sum(axis=0).astype(int)
    frame["n_participants"] = len(participants)
    frame["capped_selections"] = (arrays["capped"] * arrays["n_selections"]).sum(axis=0)
    frame["n_ncf_missing"] = arrays["n_ncf_missing"].sum(axis=0).astype(int)
    for name, values in metrics.items():
        if name not in MODEL_UNDEFINED_METRICS:
            frame[name] = values
    frame["domain_delayed_share"] = delayed.mean(axis=0)
    return frame.to_dict(orient="records")


def _tau_by_fold(records: dict, grid: pd.DataFrame, arms) -> dict:
    return {arm: [float(grid.iloc[r["position"]]["tau"]) for r in records[arm]] for arm in arms}


def delayed_at_choice(delayed: np.ndarray, chosen: dict, arms, offset: int, folds) -> dict:
    """Share of held-out commits the domain floor delayed, at each arm's chosen cell, overall and by fold.

    ``delayed`` is participant x model cell (each participant's held-out share), ``chosen[arm]`` the chosen cell
    of every participant in a grid whose model cells start at ``offset``. Shares are participant-weighted.
    """
    fold = np.asarray(folds, dtype=int)
    out = {}
    for arm in arms:
        values = delayed[np.arange(len(delayed)), np.asarray(chosen[arm]) - offset]
        out[arm] = {"share": float(values.mean()),
                    "by_fold": [float(values[fold == k].mean()) for k in range(N_FOLDS)]}
    return out


def prior_task(model: str, settings: dict):
    """Every arm, both sensitivities and the comparison with the rules of dynamic_stopping.py for one prior."""
    started = time.time()
    data = ds.variant_paths(VARIANT, settings)
    paths, targets, groups = data["paths"], data["targets"], data["groups"]
    stacks, prior_info = ds.prior_stacks(model, settings)
    grid = ds.rules_grid()
    engine = ds._check_engine(paths, stacks, targets, groups, grid, 0)
    participants, rule_arrays, rule_curves = _context_arrays(paths, stacks, targets, groups, grid)
    folds = ds._fold_assignment(list(participants), N_FOLDS, ds.NESTED_SEED)
    fold_of = {p: int(f) for p, f in zip(participants, folds)}
    _log(f"{model}: rules replayed ({time.time() - started:.0f} s)")

    fitted, model_records, model_versions, delayed, collected = _model_arm_block(
        paths, stacks, targets, groups, participants, fold_of, modes={"true": False, "mixed": True},
        collect_mode="true")
    model_check = {weighting: _check_model_engine(paths, stacks, targets, fitted["true"][weighting])
                   for weighting in WEIGHTINGS}
    _log(f"{model}: commit models fitted and replayed ({time.time() - started:.0f} s)")

    mgrid = model_grid(len(grid))
    all_grid = pd.concat([grid, mgrid], ignore_index=True)
    rule_candidates = {rule: ds.rule_candidates(grid)[rule] for rule in RULE_ARMS}
    m_candidates = model_candidates(mgrid)
    candidates = {**rule_candidates, **{rule: len(grid) + pos for rule, pos in m_candidates.items()}}
    curves = ds.curve_positions(grid)
    for rule in MODEL_RULES:
        curves[rule] = candidates[rule]
    main = {
        "versions": {c: [_join(rule_arrays[c], model_versions["true"][c][k]) for k in range(N_FOLDS)]
                     for c in CONTEXTS},
        "candidates": candidates, "rule_candidates": rule_candidates, "curves": curves,
    }
    main["held_out"] = {c: held_out_arrays(main["versions"][c], folds) for c in CONTEXTS}
    mixed = {"versions": {c: model_versions["mixed"][c] for c in CONTEXTS}, "candidates": m_candidates}

    # One partition (the nested folds) for neural temperatures, prior temperature, thresholds and models.
    raw = ds.variant_paths("swlda8_raw", settings)["paths"]
    unified_temperatures = neural_temperatures_on_folds(raw, targets, groups, fold_of, ds.FLASHES_PER_BIN, N_FOLDS)
    unified_paths = calibrate_paths(raw, groups, unified_temperatures)
    baseline = ds._baseline()
    frame = full_prior_frame(baseline, ds._priors_table(), model)
    calibrated = calibrated_fusion_frame(frame, group_column=CLUSTER, n_folds=N_FOLDS, seed=0)
    original_t = calibrated["t_lm_used"].to_numpy(dtype=float)
    stacks_gap = float(np.abs(prior_stacks_with_temperatures(model, settings, original_t) - stacks).max())
    lm = np.stack(frame["p_lm"].map(np.asarray).to_numpy())
    prior_t = prior_temperatures_on_folds(lm, frame["target_index"].to_numpy(), frame[CLUSTER].to_numpy(), fold_of)
    unified_t = np.array([prior_t[fold_of[p]] if p in fold_of else np.nan for p in frame[CLUSTER]])
    unified_stacks = prior_stacks_with_temperatures(model, settings, unified_t)
    ugrid = grid[grid["rule"].isin(UNIFIED_RULES)].reset_index(drop=True).assign(
        cell=lambda g: np.arange(len(g)))
    u_participants, u_rule_arrays, _ = _context_arrays(unified_paths, unified_stacks, targets, groups, ugrid)
    if not np.array_equal(u_participants, participants):
        raise RuntimeError("the unified replay disagrees on the participants")
    _, u_records, u_model_versions, u_delayed, _ = _model_arm_block(unified_paths, unified_stacks, targets, groups,
                                                                    participants, fold_of, modes={"true": False})
    u_rule_candidates = {rule: np.flatnonzero(ugrid["rule"].to_numpy() == rule) for rule in UNIFIED_RULES}
    u_candidates = {**u_rule_candidates, **{rule: len(ugrid) + m_candidates[rule] for rule in UNIFIED_ARMS
                                            if rule in m_candidates}}
    unified = {"versions": {c: [_join(u_rule_arrays[c], u_model_versions["true"][c][k]) for k in range(N_FOLDS)]
                            for c in CONTEXTS},
               "candidates": u_candidates}
    _log(f"{model}: unified-partition replay done ({time.time() - started:.0f} s)")

    statistic = ArmsStatistic(participants, folds, main, mixed, unified)
    keep = [f"nested|{HEADLINE_SCOPE}|P8v{s}-P7v{s}|{HEADLINE_METRIC}" for s in MODEL_VARIANTS]
    keep.append(f"nested|{HEADLINE_SCOPE}|P4v-P3v|{HEADLINE_METRIC}")
    keep.append(f"nested_dealt|{HEADLINE_SCOPE}|P4v-P3v|{HEADLINE_METRIC}")
    keep += [f"{block}|{HEADLINE_SCOPE}|P8v{s}-P7v{s}|{HEADLINE_METRIC}" for block in ("mixed", "unified")
             for s in MODEL_VARIANTS]
    keep.append(f"unified|{HEADLINE_SCOPE}|P4v-P3v|{HEADLINE_METRIC}")
    intervals, draws = _bootstrap(statistic, participants, settings["replicates"], keep)
    nested_tree = ds._unflatten(intervals)
    ds.mark_reliable(nested_tree["matched"], settings["replicates"])
    p_values = {name: two_sided_bootstrap_p(values) for name, values in draws.items()}
    _log(f"{model}: bootstrap done ({time.time() - started:.0f} s)")

    # Choices at the point estimate, both schemes, and the model arms' choices under permuted context.
    chosen_dealt, records_dealt, _ = ds._nested_core(main["held_out"]["true"], main["held_out"]["true"], list(participants),
                                           rule_candidates, N_FOLDS, ds.NESTED_SEED)
    versions_true = main["versions"]["true"]
    chosen_fixed, records_fixed, _ = nested_fixed_folds(versions_true, versions_true, folds, candidates)
    model_only = {rule: candidates[rule] for rule in MODEL_RULES}
    versions_permuted = main["versions"]["permuted"]
    chosen_perm, records_perm, _ = nested_fixed_folds(versions_permuted, versions_permuted, folds, model_only)
    chosen_mixed, records_mixed, _ = nested_fixed_folds(mixed["versions"]["true"], mixed["versions"]["true"], folds,
                                                        m_candidates)
    chosen_unified, records_unified, _ = nested_fixed_folds(unified["versions"]["true"],
                                                            unified["versions"]["true"], folds, u_candidates)
    # Reported with the main grid's cell numbers (the unified replay renumbers its cells from 0).
    all_unified_grid = pd.concat([grid[grid["rule"].isin(UNIFIED_RULES)], mgrid], ignore_index=True)
    u_model_arms = [arm for arm in UNIFIED_ARMS if arm in m_candidates]
    taus = {
        "main_true_context": _tau_by_fold(records_fixed, all_grid, MODEL_RULES),
        "main_permuted_context": _tau_by_fold(records_perm, all_grid, MODEL_RULES),
        "mixed_true_context": _tau_by_fold(records_mixed, mgrid, MODEL_RULES),
        "unified_true_context": _tau_by_fold(records_unified, all_unified_grid, u_model_arms),
    }
    ends = (MODEL_TAU_GRID[0], MODEL_TAU_GRID[-1])
    interior = {block: {arm: all(t not in ends for t in values) for arm, values in by_arm.items()
                        if not arm.endswith("_balanced_grid05")} for block, by_arm in taus.items()}
    # Held-out share of commits the domain floor delayed (participant x model cell); recorded on own folds only.
    held_delayed = {c: delayed["true"][c] for c in CONTEXTS}
    delayed_share = {
        "main": {c: delayed_at_choice(held_delayed[c], chosen_fixed, MODEL_RULES, len(grid), folds)
                 for c in CONTEXTS},
        "mixed": {c: delayed_at_choice(delayed["mixed"][c], chosen_mixed, MODEL_RULES, 0, folds) for c in CONTEXTS},
        "unified": {c: delayed_at_choice(u_delayed["true"][c], chosen_unified, u_model_arms, len(ugrid), folds)
                    for c in CONTEXTS},
    }

    extent = {}
    held_metrics = {c: arm_metrics(main["held_out"][c]) for c in CONTEXTS}
    for context in CONTEXTS:
        extent[context] = {}
        for name, positions in curves.items():
            low = float(held_metrics[context]["mean_flashes"][positions].min())
            high = float(held_metrics[context]["mean_flashes"][positions].max())
            extent[context][name] = {"min_mean_flashes": low, "max_mean_flashes": high,
                                     "targets": {str(t): ds.target_reach(low, high, t) for t in ds.MATCHED_FLASHES}}

    out = {
        "prior": model,
        "participants": [str(p) for p in participants],
        "n_selections": len(paths),
        "folds": {str(p): int(f) for p, f in zip(participants, folds)},
        "nested": nested_tree["nested"],
        "nested_dealt_folds": nested_tree["nested_dealt"],
        "matched": nested_tree["matched"],
        "curve_mean_flash_range": extent,
        "model_curves": {c: _model_curve_rows({m: v[:, len(grid):] for m, v in main["held_out"][c].items()},
                                              held_delayed[c], mgrid, participants) for c in CONTEXTS},
        "choices_true_context": {
            "fixed_folds": _choices(records_fixed, chosen_fixed, all_grid, participants, folds),
            "dealt_folds": _choices(records_dealt, chosen_dealt, grid, participants, folds),
        },
        "model_choices_permuted_context": _choices(records_perm, chosen_perm, all_grid, participants, folds),
        "model_tau_by_fold": taus,
        "model_tau_interior": interior,
        "domain_delayed_share_at_choice": delayed_share,
        "commit_models": model_records,
        "per_flash_heldout_auroc": _auroc_block(collected),
        "prior_calibration": prior_info,
        "mixed": nested_tree["mixed"],
        "mixed_choices_true_context": _choices(records_mixed, chosen_mixed, mgrid, participants, folds),
        "unified": nested_tree["unified"],
        "unified_choices_true_context": _choices(records_unified, chosen_unified, all_unified_grid, participants,
                                                 folds),
        "unified_calibration": {
            "neural_fold_temperatures_by_bin": [[fold[b] for b in sorted(fold)] for fold in unified_temperatures],
            "prior_fold_temperatures": prior_t,
            "commit_models": u_records,
        },
        "p_values": p_values,
        "q2_fixed_draws": draws[f"nested|{HEADLINE_SCOPE}|P8v-P7v|{HEADLINE_METRIC}"],
        "engine_check": engine,
        "model_engine_check": model_check,
        "prior_stacks_reproduced_max_abs_difference": stacks_gap,
        "rule_curves_for_comparison": {c: ds._curve_rows(rule_curves[c]) for c in CONTEXTS},
        "fold_maps": {
            "nested": {str(p): int(f) for p, f in fold_of.items()},
            "neural_temperature": {str(p): int(f) for p, f in data["record"]["fold_of_participant"].items()},
            "prior_temperature": _group_folds(frame),
        },
        "every_selection_in_every_denominator": bool(
            all((arrays["n_selections"].sum(axis=0) == len(paths)).all() for arrays in main["held_out"].values())),
    }
    return "prior", model, out, time.time() - started


def _group_folds(frame: pd.DataFrame) -> dict:
    """The participant folds of calibrated_fusion_frame (GroupKFold over the full cohort)."""
    from sklearn.model_selection import GroupKFold

    out = {}
    for fold, (_, held) in enumerate(GroupKFold(n_splits=N_FOLDS).split(frame, groups=frame[CLUSTER])):
        out.update({str(p): fold for p in frame[CLUSTER].iloc[held]})
    return out


# ---------------------------------------------------------------- refit check for Q2


_REFIT: dict = {}
_REFIT_KEYS = ("features", "fused_argmax", "fused_top_p", "ncf", "neural_argmax")


def refit_state(paths, stacks, targets, groups, participants, fold_of: dict) -> dict:
    """What every refit replicate reads: per-selection signals (no fused rows) and in-domain true-context rows."""
    signals, train_features, train_labels = [], [], []
    for i, path in enumerate(paths):
        full = sm.flash_signals(path, stacks[i])
        signals.append({key: full[key] for key in _REFIT_KEYS})
        domain = full["fused_top_p"][0] >= sm.DOMAIN_FUSED_TOP_P
        train_features.append(full["features"][0][domain])
        train_labels.append((full["fused_argmax"][0][domain] == targets[i]).astype(np.int64))
    group_array = np.asarray(groups, dtype=object)
    by_participant = [np.flatnonzero(group_array == p) for p in participants]
    return {"signals": signals, "train_features": train_features, "train_labels": train_labels,
            "targets": np.asarray(targets), "participants": np.asarray(participants, dtype=object),
            "folds": np.array([fold_of[p] for p in participants], dtype=int), "by_participant": by_participant,
            "n_selections": len(paths)}


def replicate_models(state: dict, rows) -> dict:
    """The unweighted P7 and P8 models of every fold that holds a drawn participant, fitted on the drawn others.

    A participant drawn twice contributes its rows twice (two groups of weight 1). Rows are ordered by selection,
    then by copy, so the identity draw rebuilds exactly the rows (and so the models) of the main fit.
    """
    rows = np.asarray(rows)
    row_folds = state["folds"][rows]
    models = {kind: {} for kind in MODEL_KINDS}
    for k in sorted(set(row_folds.tolist())):
        pairs = sorted((s, c) for c in np.flatnonzero(row_folds != k) for s in state["by_participant"][rows[c]])
        features = np.vstack([state["train_features"][s] for s, _ in pairs])
        labels = np.concatenate([state["train_labels"][s] for s, _ in pairs])
        codes = np.concatenate([np.full(len(state["train_labels"][s]), c * state["n_selections"] + s)
                                for s, c in pairs])
        for kind in MODEL_KINDS:
            width = len(sm.feature_names(with_ncf=WITH_NCF[kind]))
            models[kind][k] = sm.fit_commit_model(np.ascontiguousarray(features[:, :width]), labels, codes)
    return models


def replicate_reading(state: dict, rows, models: dict) -> dict:
    """P7v, P8v and P8v - P7v accuracy (fixed folds, chosen under true context, read under permuted) for a draw."""
    rows = np.asarray(rows)
    unique = np.unique(rows)
    row_folds = state["folds"][rows]
    present = sorted(set(row_folds.tolist()))
    selections = np.concatenate([state["by_participant"][p] for p in unique])
    groups = np.concatenate([np.full(len(state["by_participant"][p]), p) for p in unique])
    n_cells = len(MODEL_BASES) * len(MODEL_TAUS)
    versions = {context: [None] * N_FOLDS for context in CONTEXTS}
    for k in present:
        outcomes = {context: {m: np.empty((len(selections), n_cells)) for m in ds.OUTCOME_COLUMNS}
                    for context in CONTEXTS}
        for j, s in enumerate(selections):
            values = _selection_model_outcomes(state["signals"][s], models, k, int(state["targets"][s]))
            _store_contexts(outcomes, j, values)
        for context in CONTEXTS:
            arrays = participant_model_arrays(outcomes[context], groups, unique)
            position = np.searchsorted(unique, rows)
            versions[context][k] = {m: v[position] for m, v in arrays.items()}
    grid = model_grid(0)
    grid = grid[grid["weighting"] == "unweighted"].reset_index(drop=True)
    candidates = {arm: np.flatnonzero(grid["rule"].to_numpy() == arm) for arm in ("P7v", "P8v")}
    _, _, metrics = nested_fixed_folds(versions["true"], versions["permuted"], row_folds, candidates)
    return {"P7v": metrics["P7v"]["accuracy"], "P8v": metrics["P8v"]["accuracy"],
            "P8v-P7v": metrics["P8v"]["accuracy"] - metrics["P7v"]["accuracy"]}


def refit_task(model: str, settings: dict, replicates: list[int], n_total: int):
    """Refit replicates of the Q2 contrast (and, in the first chunk, the checks of the refit machinery)."""
    started = time.time()
    if "state" not in _REFIT:
        data = ds.variant_paths(VARIANT, settings)
        stacks, _ = ds.prior_stacks(model, settings)
        participants = np.array(sorted(set(data["groups"].tolist()), key=str), dtype=object)
        folds = ds._fold_assignment(list(participants), N_FOLDS, ds.NESTED_SEED)
        fold_of = {p: int(f) for p, f in zip(participants, folds)}
        _REFIT["state"] = refit_state(data["paths"], stacks, data["targets"], data["groups"], participants,
                                      fold_of)
        _REFIT["draws"] = replicate_draws(participants, n_total, SEED)[1]
    state, draws = _REFIT["state"], _REFIT["draws"]
    out = {"replicates": {}, "checks": {}}
    if 0 in replicates:
        identity = np.arange(len(state["participants"]))
        fixed_models = replicate_models(state, identity)
        out["checks"]["identity_refit"] = replicate_reading(state, identity, fixed_models)
        out["checks"]["fixed_models"] = {r: replicate_reading(state, draws[r], fixed_models)
                                         for r in range(min(REFIT_FIXED_CHECKS, n_total))}
    for r in replicates:
        out["replicates"][r] = replicate_reading(state, draws[r], replicate_models(state, draws[r]))
    return "refit", model, out, time.time() - started


def refit_summary(parts: list[dict], out: dict, n_total: int) -> dict:
    """Spread of the refit replicates against the fixed-model replicates they share, and the p for Holm."""
    readings = {}
    checks = {}
    for part in parts:
        readings.update(part["replicates"])
        checks.update(part["checks"])
    refit = np.array([readings[r]["P8v-P7v"] for r in range(n_total)])
    fixed_all = np.asarray(out["q2_fixed_draws"], dtype=float)
    fixed = fixed_all[:n_total]
    point = out["nested"][HEADLINE_SCOPE]["P8v-P7v"][HEADLINE_METRIC]["estimate"]
    fixed_checks = checks.get("fixed_models", {})
    fixed_gap = max((abs(v["P8v-P7v"] - fixed[r]) for r, v in fixed_checks.items()), default=None)
    identity_gap = (abs(checks["identity_refit"]["P8v-P7v"] - point) if "identity_refit" in checks else None)

    def width(values):
        return float(np.percentile(values, 97.5) - np.percentile(values, 2.5))

    return {
        "contrast": "P8v-P7v", "prior": out["prior"], "scope": HEADLINE_SCOPE, "metric": HEADLINE_METRIC,
        "model": "unweighted logistic commit models, extended threshold grid",
        "n_replicates": int(n_total),
        "replicates": "the first replicates of the main bootstrap (same participants drawn); in each, the ten fold "
                      "models (P7 and P8, five folds) are fitted again on the drawn training participants, every "
                      "drawn participant keeping its fold, and the thresholds chosen again",
        "estimate": point,
        "ci_low": float(np.percentile(refit, 2.5)), "ci_high": float(np.percentile(refit, 97.5)),
        "p_two_sided": two_sided_bootstrap_p(refit),
        "sd_refit": float(np.std(refit, ddof=1)), "sd_fixed_same_replicates": float(np.std(fixed, ddof=1)),
        "spread_ratio_sd": float(np.std(refit, ddof=1) / np.std(fixed, ddof=1)),
        "width_refit": width(refit), "width_fixed_same_replicates": width(fixed),
        "width_fixed_all_replicates": width(fixed_all),
        "spread_ratio_width": width(refit) / width(fixed),
        "replicate_values": refit.tolist(),
        "check_identity_refit_minus_point": identity_gap,
        "check_fixed_models_max_abs_difference": fixed_gap,
        "check_fixed_models_replicates": sorted(fixed_checks),
    }


# ---------------------------------------------------------------- strict nesting


def digest_output(output, strict: bool) -> Path:
    """Where the digest goes: the stored name by default, STRICT_DIGEST under --strict-nesting.

    A strict rerun never writes a file with the stored digest's name, in any folder; without the flag a given
    path is taken as it is."""
    if output is None:
        return STRICT_DIGEST if strict else DIGEST
    path = Path(output)
    if strict and path.name == DIGEST.name:
        raise SystemExit(f"--strict-nesting never writes the stored digest name {DIGEST.name}; "
                         f"write {STRICT_DIGEST.name}")
    return path


def strict_fold_models(paths, stacks, targets, groups, fold_of: dict, k: int, *, modes: dict,
                       keep_rows: bool = False) -> tuple[dict, dict, dict]:
    """The commit models of outer fold k, fitted on the rows of fold k's training participants only.

    ``paths`` and ``stacks`` are every selection under fold k's calibration; only the training participants'
    selections are turned into rows, so no feature of an outer-test participant is ever built for a fit. The rows
    and the fit are those of fit_models for fold k (the same rows in the same order, the same weights). Returns
    ({mode: {weighting: {kind: {k: model}}}}, records per mode, the training rows per mode when ``keep_rows``)."""
    group_array = np.asarray(groups, dtype=object)
    target_array = np.asarray(targets)
    train = np.flatnonzero(np.array([fold_of[g] != k for g in group_array.tolist()]))
    held = {p for p, f in fold_of.items() if f == k}
    fitted, records, kept = {}, {}, {}
    for mode, mixed in modes.items():
        rows = training_rows([paths[i] for i in train], stacks[train], target_array[train], group_array[train],
                             mixed=mixed)
        rows["selections"] = train[rows["selections"]]
        seen = set(pd.unique(rows["participants"]).tolist())
        if seen & held:
            raise RuntimeError("an outer-test participant's row reached its fold's commit model")
        fitted[mode], by_weighting = {}, {}
        for weighting, class_weight in WEIGHTINGS.items():
            fitted[mode][weighting], by_weighting[weighting] = {}, {}
            for kind in MODEL_KINDS:
                names = sm.feature_names(with_ncf=WITH_NCF[kind])
                model = sm.fit_commit_model(rows["features"][:, :len(names)], rows["labels"], rows["codes"],
                                            group_weights=rows["weights"], class_weight=class_weight)
                fitted[mode][weighting][kind] = {k: model}
                scaler, classifier = model[0], model[-1]
                by_weighting[weighting][kind] = {str(k): {
                    "n_training_rows": int(len(rows["labels"])),
                    "n_training_selections": int(np.unique(rows["selections"]).size),
                    "n_training_participants": len(seen),
                    "held_out_participants_in_training": 0,
                    "positive_share_of_rows": float(rows["labels"].mean()),
                    "n_rows_ncf_missing": int(rows["features"][:, -1].sum()),
                    "n_iter": int(np.max(classifier.n_iter_)),
                    "standardized_coefficients": {n: float(c) for n, c in zip(names, classifier.coef_[0])},
                    "intercept": float(classifier.intercept_[0]),
                    "feature_mean": {n: float(v) for n, v in zip(names, scaler.mean_)},
                    "feature_scale": {n: float(v) for n, v in zip(names, scaler.scale_)},
                }}
        records[mode] = {"n_rows": int(len(rows["labels"])), "n_rows_ncf_missing": int(rows["features"][:, -1].sum()),
                         "positive_share_of_rows": float(rows["labels"].mean()),
                         "n_selections_with_rows": int(np.unique(rows["selections"]).size),
                         "by_weighting": by_weighting}
        if keep_rows:
            kept[mode] = rows
        del rows
    return fitted, records, kept


def model_replay_fold(paths, stacks, targets, groups, fitted: dict, k: int, fold_of: dict,
                      collect_mode: str | None = None):
    """model_replay for one outer fold: every selection replayed with fold k's commit models only.

    Returns (outcomes[mode][context][measure] of shape (n_selections, 8T), domain_delayed[mode][context] filled
    for fold k's selections and NaN elsewhere, per-flash scores and labels of fold k's selections for
    ``collect_mode``)."""
    n_selections = len(paths)
    n_cells = len(WEIGHTINGS) * len(MODEL_BASES) * len(MODEL_TAUS)
    out = {mode: {context: {m: np.empty((n_selections, n_cells)) for m in ds.OUTCOME_COLUMNS}
                  for context in CONTEXTS} for mode in fitted}
    delayed = {mode: {context: np.full((n_selections, n_cells), np.nan) for context in CONTEXTS} for mode in fitted}
    auroc = {weighting: {kind: {context: {"scores": [], "labels": []} for context in CONTEXTS}
                         for kind in MODEL_KINDS} for weighting in WEIGHTINGS}
    for i, path in enumerate(paths):
        signals = sm.flash_signals(path, stacks[i])
        own = fold_of[groups[i]] == k
        for mode, weightings in fitted.items():
            parts = []
            for weighting in WEIGHTINGS:
                collect = auroc[weighting] if (mode == collect_mode and own) else None
                parts.append(_selection_model_outcomes(signals, weightings[weighting], k, int(targets[i]), collect))
            values = {m: np.concatenate([part[m] for part in parts], axis=1) for m in parts[0]}
            _store_contexts(out[mode], i, values)
            if own:
                delayed[mode]["true"][i] = values["domain_delayed"][0]
                delayed[mode]["permuted"][i] = values["domain_delayed"][1:].mean(axis=0)
    return out, delayed, auroc


class StrictArmsStatistic(ArmsStatistic):
    """ArmsStatistic under strict nesting: matched speed and the fixed-fold readings of every arm and of mixed
    training, each outer fold choosing and reading on its own calibration's version of the arrays
    (dynamic_stopping.nested_fixed). The dealt-fold scheme and the one-partition sensitivity do not apply."""

    def __init__(self, participants, folds, main: dict, mixed: dict):
        self.participants = np.asarray(participants, dtype=object)
        self.folds = np.asarray(folds, dtype=int)
        self.main, self.mixed = main, mixed
        self.curve_index = {name: i for i, name in enumerate(main["curves"])}
        self.matched_metric_index = [ds.MATCHED_METRICS.index(m) for m in MATCHED_OUTPUT_METRICS[:-1]]
        self.names = self._names()

    def _names(self) -> list[str]:
        names = []
        targets = ds.MATCHED_FLASHES
        for context in CONTEXTS:
            for curve in self.main["curves"]:
                names += [f"matched|{context}|{curve}|{t}|{m}" for t in targets for m in MATCHED_OUTPUT_METRICS]
            for a, b in MATCHED_CONTRASTS:
                names += [f"matched|{context}|{a}-{b}|{t}|{m}" for t in targets for m in MATCHED_OUTPUT_METRICS]
        for curve in self.main["curves"]:
            names += [f"matched|permuted-true|{curve}|{t}|{m}" for t in targets for m in MATCHED_OUTPUT_METRICS]
        for block, arms, contrasts in (("nested", ARMS, CONTRASTS), ("mixed", MIXED_ARMS, MIXED_CONTRASTS)):
            for scope in SCOPES:
                names += [f"{block}|{scope}|{arm}|{m}" for arm in arms for m in NESTED_METRICS]
                names += [f"{block}|{scope}|{a}-{b}|{m}" for a, b in contrasts for m in NESTED_METRICS]
        return names

    @staticmethod
    def _strict_fixed(versions: dict, rows, folds, candidates: dict) -> dict:
        out = {}
        for scope in SCOPES:
            select_context, evaluate_context = _scope_contexts(scope)
            out[scope] = ds.nested_fixed(versions[select_context], versions[evaluate_context], rows, folds,
                                         candidates, arm_metrics)[2]
        return out

    def __call__(self, rows: np.ndarray) -> np.ndarray:
        parts = []
        blocks = {}
        with np.errstate(invalid="ignore"):
            for context in CONTEXTS:
                block = self._matched(self.main["held_out"][context], rows)
                blocks[context] = block
                parts.append(block.ravel())
                for a, b in MATCHED_CONTRASTS:
                    parts.append((block[self.curve_index[a]] - block[self.curve_index[b]]).ravel())
            parts.append((blocks["permuted"] - blocks["true"]).ravel())
        folds = self.folds[rows]
        main = self._strict_fixed(self.main["versions"], rows, folds, self.main["candidates"])
        for scope in SCOPES:
            parts += self._vector(main[scope], ARMS, CONTRASTS)
        mixed = self._strict_fixed(self.mixed["versions"], rows, folds, self.mixed["candidates"])
        for scope in SCOPES:
            parts += self._vector(mixed[scope], MIXED_ARMS, MIXED_CONTRASTS, extra=main[scope])
        return np.concatenate(parts)


def _stacked(n_participants: int, n_cells: int) -> dict:
    return {m: np.empty((N_FOLDS, n_participants, n_cells)) for m in ds._ARRAY_MEASURES}


def strict_prior_task(model: str, settings: dict):
    """Every arm and the mixed-training sensitivity for one prior under strict nesting.

    For each outer fold k: fold k's calibration (dynamic_stopping.strict_fold_inputs), every rule replayed with
    it, fold k's commit models fitted on its training participants' rows and every selection replayed with them.
    The stored calibration's rule arms are replayed once more: their fixed-fold point estimates must reproduce
    the stored digest's."""
    started = time.time()
    positions = ds.static_rows(settings)
    targets, groups = ds._targets_groups(positions)
    grid = ds.rules_grid()
    mgrid = model_grid(len(grid))
    all_grid = pd.concat([grid, mgrid], ignore_index=True)
    rule_candidates = {rule: ds.rule_candidates(grid)[rule] for rule in RULE_ARMS}
    m_candidates = model_candidates(mgrid)
    candidates = {**rule_candidates, **{rule: len(grid) + pos for rule, pos in m_candidates.items()}}
    curves = ds.curve_positions(grid)
    for rule in MODEL_RULES:
        curves[rule] = candidates[rule]
    data = ds.variant_paths(VARIANT, settings)
    stacks, prior_info = ds.prior_stacks(model, settings)
    participants, stored_rules = ds.fold_arrays(data["paths"], stacks, targets, groups, grid)
    del data, stacks
    fold_map = ds.outer_fold_map(groups)
    folds = np.array([fold_map[p] for p in participants], dtype=int)
    fold_of = {p: int(f) for p, f in zip(participants, folds)}
    everyone = np.arange(len(participants))
    stored_point = {}
    for scope in SCOPES:
        select_context, evaluate_context = _scope_contexts(scope)
        select = {m: v[None] for m, v in stored_rules[select_context].items()}
        evaluate = {m: v[None] for m, v in stored_rules[evaluate_context].items()}
        stored_point[scope] = ds.nested_fixed(select, evaluate, everyone, folds, rule_candidates, arm_metrics)[2]
    _log(f"{model}: stored calibration replayed ({time.time() - started:.0f} s)")

    n_p = len(participants)
    main_versions = {c: _stacked(n_p, len(all_grid)) for c in CONTEXTS}
    mixed_versions = {c: _stacked(n_p, len(mgrid)) for c in CONTEXTS}
    delayed = {mode: {c: np.full((n_p, len(mgrid)), np.nan) for c in CONTEXTS} for mode in ("true", "mixed")}
    collected = {w: {kind: {c: {"scores": [], "labels": []} for c in CONTEXTS} for kind in MODEL_KINDS}
                 for w in WEIGHTINGS}
    model_records = {"true": {}, "mixed": {}}
    calibration, engine, model_check = [], None, None
    group_array = np.asarray(groups, dtype=object)
    for k in range(N_FOLDS):
        paths_k, stacks_k, record = ds.strict_fold_inputs(VARIANT, model, settings, k)
        calibration.append(record)
        if k == 0:
            engine = ds._check_engine(paths_k, stacks_k, targets, groups, grid, 0)
        people, rule_arrays = ds.fold_arrays(paths_k, stacks_k, targets, groups, grid)
        if not np.array_equal(people, participants):
            raise RuntimeError("a fold's replay disagrees on the participants")
        fitted, records, _ = strict_fold_models(paths_k, stacks_k, targets, groups, fold_of, k,
                                                modes={"true": False, "mixed": True})
        for mode in records:
            model_records[mode][str(k)] = records[mode]
        if k == 0:
            model_check = {weighting: _check_model_engine(paths_k, stacks_k, targets, fitted["true"][weighting])
                           for weighting in WEIGHTINGS}
        outcomes, delayed_k, auroc_k = model_replay_fold(paths_k, stacks_k, targets, groups, fitted, k, fold_of,
                                                         collect_mode="true")
        for c in CONTEXTS:
            joined = _join(rule_arrays[c], participant_model_arrays(outcomes["true"][c], groups, participants))
            for m, values in joined.items():
                main_versions[c][m][k] = values
            for m, values in participant_model_arrays(outcomes["mixed"][c], groups, participants).items():
                mixed_versions[c][m][k] = values
            for mode in ("true", "mixed"):
                for row, participant in enumerate(participants):
                    if fold_of[participant] == k:
                        delayed[mode][c][row] = delayed_k[mode][c][group_array == participant].mean(axis=0)
        for w in WEIGHTINGS:
            for kind in MODEL_KINDS:
                for c in CONTEXTS:
                    for field in ("scores", "labels"):
                        collected[w][kind][c][field] += auroc_k[w][kind][c][field]
        del paths_k, stacks_k, outcomes, delayed_k, auroc_k
        _log(f"{model}: outer fold {k} calibrated, replayed and fitted ({time.time() - started:.0f} s)")

    main = {"versions": main_versions, "candidates": candidates, "rule_candidates": rule_candidates,
            "curves": curves, "held_out": {c: ds.held_out_versions(main_versions[c], folds) for c in CONTEXTS}}
    mixed = {"versions": mixed_versions, "candidates": m_candidates}
    statistic = StrictArmsStatistic(participants, folds, main, mixed)
    keep = [f"nested|{HEADLINE_SCOPE}|P8v{s}-P7v{s}|{HEADLINE_METRIC}" for s in MODEL_VARIANTS]
    keep.append(f"nested|{HEADLINE_SCOPE}|P4v-P3v|{HEADLINE_METRIC}")
    keep += [f"mixed|{HEADLINE_SCOPE}|P8v{s}-P7v{s}|{HEADLINE_METRIC}" for s in MODEL_VARIANTS]
    intervals, draws = _bootstrap(statistic, participants, settings["replicates"], keep)
    tree = ds._unflatten(intervals)
    ds.mark_reliable(tree["matched"], settings["replicates"])
    p_values = {name: two_sided_bootstrap_p(values) for name, values in draws.items()}
    _log(f"{model}: bootstrap done ({time.time() - started:.0f} s)")

    chosen_fixed, records_fixed, _ = ds.nested_fixed(main_versions["true"], main_versions["true"], everyone, folds,
                                                     candidates, arm_metrics)
    model_only = {rule: candidates[rule] for rule in MODEL_RULES}
    chosen_perm, records_perm, _ = ds.nested_fixed(main_versions["permuted"], main_versions["permuted"], everyone,
                                                   folds, model_only, arm_metrics)
    chosen_mixed, records_mixed, _ = ds.nested_fixed(mixed_versions["true"], mixed_versions["true"], everyone, folds,
                                                     m_candidates, arm_metrics)
    taus = {"main_true_context": _tau_by_fold(records_fixed, all_grid, MODEL_RULES),
            "main_permuted_context": _tau_by_fold(records_perm, all_grid, MODEL_RULES),
            "mixed_true_context": _tau_by_fold(records_mixed, mgrid, MODEL_RULES)}
    ends = (MODEL_TAU_GRID[0], MODEL_TAU_GRID[-1])
    interior = {block: {arm: all(t not in ends for t in values) for arm, values in by_arm.items()
                        if not arm.endswith("_balanced_grid05")} for block, by_arm in taus.items()}
    delayed_share = {
        "main": {c: delayed_at_choice(delayed["true"][c], chosen_fixed, MODEL_RULES, len(grid), folds)
                 for c in CONTEXTS},
        "mixed": {c: delayed_at_choice(delayed["mixed"][c], chosen_mixed, MODEL_RULES, 0, folds) for c in CONTEXTS},
    }
    held_metrics = {c: arm_metrics(main["held_out"][c]) for c in CONTEXTS}
    extent = {}
    for context in CONTEXTS:
        extent[context] = {}
        for name, positions_ in curves.items():
            low = float(held_metrics[context]["mean_flashes"][positions_].min())
            high = float(held_metrics[context]["mean_flashes"][positions_].max())
            extent[context][name] = {"min_mean_flashes": low, "max_mean_flashes": high,
                                     "targets": {str(t): ds.target_reach(low, high, t) for t in ds.MATCHED_FLASHES}}
    out = {
        "prior": model,
        "participants": [str(p) for p in participants],
        "n_selections": len(positions),
        "folds": {str(p): int(f) for p, f in zip(participants, folds)},
        "nested": tree["nested"],
        "matched": tree["matched"],
        "curve_mean_flash_range": extent,
        "model_curves": {c: _model_curve_rows({m: v[:, len(grid):] for m, v in main["held_out"][c].items()},
                                              delayed["true"][c], mgrid, participants) for c in CONTEXTS},
        "choices_true_context": {"fixed_folds": _choices(records_fixed, chosen_fixed, all_grid, participants, folds)},
        "model_choices_permuted_context": _choices(records_perm, chosen_perm, all_grid, participants, folds),
        "model_tau_by_fold": taus,
        "model_tau_interior": interior,
        "domain_delayed_share_at_choice": delayed_share,
        "commit_models": model_records,
        "per_flash_heldout_auroc": _auroc_block(collected),
        "prior_calibration_stored": prior_info,
        "calibration_by_fold": calibration,
        "mixed": tree["mixed"],
        "mixed_choices_true_context": _choices(records_mixed, chosen_mixed, mgrid, participants, folds),
        "p_values": p_values,
        "q2_fixed_draws": draws[f"nested|{HEADLINE_SCOPE}|P8v-P7v|{HEADLINE_METRIC}"],
        "engine_check": engine,
        "model_engine_check": model_check,
        "stored_calibration_rule_point_estimates": stored_point,
        "every_selection_in_every_denominator": bool(
            all((arrays["n_selections"].sum(axis=0) == len(positions)).all() for arrays in main["held_out"].values())),
    }
    return "strict_prior", model, out, time.time() - started


def strict_fold_refit_models(state: dict, rows, k: int) -> dict:
    """replicate_models for one fold: the unweighted P7 and P8 of fold k, fitted on the drawn others' rows."""
    rows = np.asarray(rows)
    row_folds = state["folds"][rows]
    pairs = sorted((s, c) for c in np.flatnonzero(row_folds != k) for s in state["by_participant"][rows[c]])
    features = np.vstack([state["train_features"][s] for s, _ in pairs])
    labels = np.concatenate([state["train_labels"][s] for s, _ in pairs])
    codes = np.concatenate([np.full(len(state["train_labels"][s]), c * state["n_selections"] + s) for s, c in pairs])
    models = {}
    for kind in MODEL_KINDS:
        width = len(sm.feature_names(with_ncf=WITH_NCF[kind]))
        models[kind] = {k: sm.fit_commit_model(np.ascontiguousarray(features[:, :width]), labels, codes)}
    return models


def strict_fold_versions(state: dict, rows, models: dict, k: int) -> dict:
    """The model arrays of a draw's participants replayed with fold k's models: replicate_reading for one fold."""
    rows = np.asarray(rows)
    unique = np.unique(rows)
    selections = np.concatenate([state["by_participant"][p] for p in unique])
    groups = np.concatenate([np.full(len(state["by_participant"][p]), p) for p in unique])
    n_cells = len(MODEL_BASES) * len(MODEL_TAUS)
    outcomes = {context: {m: np.empty((len(selections), n_cells)) for m in ds.OUTCOME_COLUMNS} for context in CONTEXTS}
    for j, s in enumerate(selections):
        _store_contexts(outcomes, j, _selection_model_outcomes(state["signals"][s], models, k, int(state["targets"][s])))
    position = np.searchsorted(unique, rows)
    return {context: {m: v[position] for m, v in participant_model_arrays(outcomes[context], groups, unique).items()}
            for context in CONTEXTS}


def strict_refit_fold_task(model: str, settings: dict, k: int, n_total: int):
    """Q2's refit check for outer fold k under strict nesting: every replicate's fold-k models refitted on the
    drawn training participants' rows under fold k's calibration, and the drawn participants replayed with them.

    Also returns the identity draw refitted (it must rebuild the main fit) and the first replicates replayed with
    the main fit's models (they must equal the main bootstrap)."""
    started = time.time()
    positions = ds.static_rows(settings)
    targets, groups = ds._targets_groups(positions)
    paths_k, stacks_k, _ = ds.strict_fold_inputs(VARIANT, model, settings, k)
    participants = np.array(sorted(set(groups.tolist()), key=str), dtype=object)
    fold_map = ds.outer_fold_map(groups)
    fold_of = {p: fold_map[p] for p in participants}
    state = refit_state(paths_k, stacks_k, targets, groups, participants, fold_of)
    del paths_k, stacks_k
    draws = replicate_draws(participants, n_total, SEED)[1]
    identity = np.arange(len(participants))
    main_models = strict_fold_refit_models(state, identity, k)
    out = {"identity": strict_fold_versions(state, identity, main_models, k), "fixed": {}, "replicates": {}}
    for r in range(min(REFIT_FIXED_CHECKS, n_total)):
        if k in state["folds"][draws[r]]:
            out["fixed"][r] = strict_fold_versions(state, draws[r], main_models, k)
    for r in range(n_total):
        if k in state["folds"][draws[r]]:
            out["replicates"][r] = strict_fold_versions(state, draws[r], strict_fold_refit_models(state, draws[r], k), k)
    return "strict_refit", (model, k), out, time.time() - started


def strict_refit_parts(by_fold: dict, participants, folds, n_total: int) -> list[dict]:
    """The per-fold refit outputs read as refit_task's parts, so refit_summary applies unchanged."""
    draws = replicate_draws(np.asarray(participants, dtype=object), n_total, SEED)[1]
    grid = model_grid(0)
    grid = grid[grid["weighting"] == "unweighted"].reset_index(drop=True)
    candidates = {arm: np.flatnonzero(grid["rule"].to_numpy() == arm) for arm in ("P7v", "P8v")}
    folds = np.asarray(folds, dtype=int)

    def reading(rows, entry: str, r=None) -> dict:
        row_folds = folds[rows]
        versions = {context: [None] * N_FOLDS for context in CONTEXTS}
        for k in sorted(set(row_folds.tolist())):
            part = by_fold[k][entry] if r is None else by_fold[k][entry][r]
            for context in CONTEXTS:
                versions[context][k] = part[context]
        _, _, metrics = nested_fixed_folds(versions["true"], versions["permuted"], row_folds, candidates)
        return {"P7v": metrics["P7v"]["accuracy"], "P8v": metrics["P8v"]["accuracy"],
                "P8v-P7v": metrics["P8v"]["accuracy"] - metrics["P7v"]["accuracy"]}

    replicates = {r: reading(draws[r], "replicates", r) for r in range(n_total)}
    checks = {"identity_refit": reading(np.arange(len(folds)), "identity"),
              "fixed_models": {r: reading(draws[r], "fixed", r) for r in range(min(REFIT_FIXED_CHECKS, n_total))}}
    return [{"replicates": replicates, "checks": checks}]


# ---------------------------------------------------------------- comparisons with earlier digests


def _json_round(value):
    return json.loads(json.dumps(ds._json_safe(value)))


def _count_differences(pairs) -> dict:
    n_values = n_differing = 0
    worst = ("", 0.0)
    required = {"values": 0, "differing": 0}
    for path, stored, mine, is_required in pairs:
        for leaf, difference in ds._numeric_differences(stored, _json_round(mine), path):
            n_values += 1
            n_differing += int(difference > 0)
            if is_required:
                required["values"] += 1
                required["differing"] += int(difference > 0)
            if difference > worst[1]:
                worst = (leaf, difference)
    return {"n_values": n_values, "n_differing": n_differing, "max_abs_difference": worst[1],
            "worst_path": worst[0], "required": required}


def compare_dynamic_stopping(stored_stopping: dict, prior: str, out: dict) -> dict:
    """Every value the stored dynamic_stopping digest holds for the rules shared with this run, reproduced.

    Nested readings and contrasts of P0 to P4v in every scope, the true-context choices, the curves of cells
    0-229 and the matched-speed readings of the shared curves. ``required`` counts P1, P2v, P3v and P4v.
    """
    stored_nested = stored_stopping["nested"][VARIANT][prior]["scopes"]
    computed = out["nested_dealt_folds"]
    pairs = []
    shared = [rule for rule in stored_nested[SCOPES[0]] if rule in computed[SCOPES[0]]]
    for scope in SCOPES:
        for rule in shared:
            pairs.append((f"nested.{scope}.{rule}", stored_nested[scope][rule], computed[scope][rule],
                          rule in REPRODUCED_ARMS))
    stored_choices = stored_stopping["nested"][VARIANT][prior]["choices_true_context"]
    for rule in stored_choices:
        pairs.append((f"choices.{rule}", stored_choices[rule], out["choices_true_context"]["dealt_folds"][rule],
                      rule in REPRODUCED_ARMS))
    for context in CONTEXTS:
        stored_rows = {str(r["cell"]): r for r in stored_stopping["curves"][VARIANT][prior][context]}
        mine = {str(r["cell"]): r for r in _json_round(out["rule_curves_for_comparison"][context])}
        pairs.append((f"curves.{context}", stored_rows, mine, False))
        stored_matched = stored_stopping["matched_speed"][VARIANT][prior][context]
        computed_matched = out["matched"][context]
        for curve, readings in stored_matched.items():
            if curve not in computed_matched or "-" in curve:
                continue
            subset = {t: {m: v for m, v in by_metric.items() if m in MATCHED_OUTPUT_METRICS}
                      for t, by_metric in readings.items()}
            pairs.append((f"matched.{context}.{curve}", subset, computed_matched[curve], False))
    counted = _count_differences(pairs)
    return {"n_values": counted["n_values"], "n_differing": counted["n_differing"],
            "max_abs_difference": counted["max_abs_difference"], "worst_path": counted["worst_path"],
            "n_values_p1_p2v_p3v_p4v": counted["required"]["values"],
            "n_differing_p1_p2v_p3v_p4v": counted["required"]["differing"],
            "compared": ["nested (every scope, rules P0 to P4v and their contrasts)", "true-context choices",
                         "curves of cells 0-229", "matched-speed readings of the shared curves"]}


def _grid05(name: str) -> str:
    """The earlier digest's model-arm name in this digest: P7 to P8v were the balanced model on the original grid."""
    return "-".join(part + "_balanced_grid05" if part in MODEL_BASES else part for part in name.split("-"))


# Fields the earlier digest's model arms do not share with their readings here: seconds per correct character
# (its interval now ranks the undefined replicates as +inf) and cell numbers (the model grid grew).
_PREVIOUS_UNCOMPARED = (SPCC, "cell")


def compare_previous(previous: dict, prior: str, out: dict) -> dict:
    """Every value of the earlier stopping-arms digest, read here from the balanced model on the original grid.

    The rule arms are compared under their own names, the earlier P7 to P8v as ``*_balanced_grid05``: nested
    readings and contrasts (fixed folds and the scheme of dynamic_stopping.py), matched speed, curve ranges, model curves, choices,
    commit-model fits, per-flash discrimination, and the mixed-training and one-partition blocks.
    """
    prev = previous["arms"][prior]

    def strip(tree):
        return ds._drop_keys(tree, _PREVIOUS_UNCOMPARED)

    pairs = []
    for block in ("nested", "nested_dealt_folds"):
        for scope, entries in prev[block].items():
            for key, value in entries.items():
                pairs.append((f"{block}.{scope}.{key}", strip(value), strip(out[block][scope][_grid05(key)]), True))
    for context, by_curve in prev["matched"].items():
        for curve, value in by_curve.items():
            pairs.append((f"matched.{context}.{curve}", strip(value), strip(out["matched"][context][_grid05(curve)]),
                          True))
    for context, by_curve in prev["curve_mean_flash_range"].items():
        for curve, value in by_curve.items():
            pairs.append((f"range.{context}.{curve}", value, out["curve_mean_flash_range"][context][_grid05(curve)],
                          True))
    for context, rows in prev["model_curves"].items():
        mine = {(r["rule"], r["tau"]): r for r in _json_round(out["model_curves"][context])}
        for row in rows:
            match = mine[(row["rule"] + "_balanced", row["tau"])]
            pairs.append((f"model_curves.{context}.{row['rule']}.{row['tau']}",
                          strip({k: v for k, v in row.items() if k != "rule"}), strip(match), True))
    for scheme, by_rule in prev["choices_true_context"].items():
        for rule, value in by_rule.items():
            pairs.append((f"choices.{scheme}.{rule}", strip(value),
                          strip(out["choices_true_context"][scheme][_grid05(rule)]), True))
    pairs.append(("commit_models", strip(prev["commit_models"]["by_kind_and_fold"]),
                  out["commit_models"]["true"]["by_weighting"]["balanced"], True))
    pairs.append(("auroc", prev["per_flash_heldout_auroc"], out["per_flash_heldout_auroc"]["balanced"], True))
    mixed = previous["sensitivity_mixed_training"][prior]
    for scope, entries in mixed["nested"].items():
        for key, value in entries.items():
            pairs.append((f"mixed.{scope}.{key}", strip(value), strip(out["mixed"][scope][_grid05(key)]), True))
    for rule, value in mixed["choices_true_context"].items():
        pairs.append((f"mixed.choices.{rule}", strip(value), strip(out["mixed_choices_true_context"][_grid05(rule)]),
                      True))
    pairs.append(("mixed.commit_models", mixed["commit_models"]["by_kind_and_fold"],
                  out["commit_models"]["mixed"]["by_weighting"]["balanced"], True))
    unified = previous["sensitivity_unified_partition"][prior]
    for scope, entries in unified["nested"].items():
        for key, value in entries.items():
            pairs.append((f"unified.{scope}.{key}", strip(value), strip(out["unified"][scope][_grid05(key)]), True))
    for rule, value in unified["choices_true_context"].items():
        pairs.append((f"unified.choices.{rule}", strip(value),
                      strip(out["unified_choices_true_context"][_grid05(rule)]), True))
    calibration = {k: v for k, v in unified["calibration"].items() if k != "commit_models"}
    pairs.append(("unified.calibration", calibration,
                  {k: v for k, v in out["unified_calibration"].items() if k != "commit_models"}, True))
    pairs.append(("unified.commit_models", unified["calibration"]["commit_models"]["true"]["by_kind_and_fold"],
                  out["unified_calibration"]["commit_models"]["true"]["by_weighting"]["balanced"], True))
    counted = _count_differences(pairs)
    return {"n_values": counted["n_values"], "n_differing": counted["n_differing"],
            "max_abs_difference": counted["max_abs_difference"], "worst_path": counted["worst_path"],
            "uncompared_fields": list(_PREVIOUS_UNCOMPARED),
            "earlier_name_mapping": "earlier P7, P7v, P8, P8v = *_balanced_grid05 here"}


# ---------------------------------------------------------------- digest


def _headline(out: dict, question: str, contrast: tuple[str, str], block: str, scheme: str, p_key: str | None,
              model: str | None = None) -> dict:
    a, b = contrast
    tree = out[block][HEADLINE_SCOPE]
    reading = dict(tree[f"{a}-{b}"][HEADLINE_METRIC])
    entry = {"question": question, "contrast": f"{a}-{b}", "prior": out["prior"], "decoder": VARIANT,
             "scope": HEADLINE_SCOPE, "metric": HEADLINE_METRIC, "scheme": scheme, **reading,
             "arms": {a: tree[a][HEADLINE_METRIC], b: tree[b][HEADLINE_METRIC]}}
    if model is not None:
        entry["model"] = model
    if p_key is not None:
        entry["p_two_sided"] = out["p_values"][p_key]
    return entry


def _mechanism(out: dict) -> dict:
    """Readings behind Q2: where P8v's errors come from, how each model discriminates, and other choices."""
    nested = out["nested"]
    metrics = ("accuracy", "lm_driven_errors_per_100", EEG_NOT_REACHED, "phantom_agreements_per_100",
               "mean_flashes")
    block = {}
    for suffix, label in (("", "unweighted"), ("_balanced", "balanced"), ("_balanced_grid05", "balanced_grid05")):
        key = f"P8v{suffix}-P7v{suffix}"
        block[label] = {
            scope: {m: nested[scope][key][m] for m in metrics} for scope in SCOPES}
        block[label]["mixed_training"] = {m: out["mixed"][HEADLINE_SCOPE][key][m] for m in metrics}
        block[label]["phantom_agreements_per_100_true_context"] = {
            arm: nested["true"][arm]["phantom_agreements_per_100"] for arm in (f"P7v{suffix}", f"P8v{suffix}")}
        block[label]["tau_chosen_under_permuted_context"] = {
            arm: out["model_tau_by_fold"]["main_permuted_context"][arm] for arm in (f"P7v{suffix}", f"P8v{suffix}")}
    block["per_flash_heldout_auroc"] = out["per_flash_heldout_auroc"]
    block["note"] = ("errors split into LM-driven (the neural argmax at the commit flash is the target) and EEG not "
                     "reached (it is not); the 'permuted' scope chooses the thresholds under permuted context")
    return block


DEFINITIONS = {
    **{key: value for key, value in ds.DEFINITIONS.items() if key not in ("system_speed", "archive_validation",
                                                                           "beta", "nested", "accuracy")},
    "accuracy": "emitted symbol equals the target character",
    "model_rules": {
        "P7": "commit at the first flash inside the model's domain (fused top probability >= 0.5) where the fold's "
              "logistic commit model predicts that the current fused argmax is the target character with "
              "probability >= tau; else the last recorded flash (capped), emitting the fused argmax",
        "P8": "P7 with the prior share and its missing indicator added to the model's features",
        "P7v": "P7's commit condition with the neural fallback at the cap",
        "P8v": "P8's commit condition with the neural fallback at the cap",
        "variants": "P7 to P8v: unweighted commit models on the extended grid (primary); *_balanced: "
                    "class_weight='balanced' on the same grid; *_balanced_grid05: the balanced models read on "
                    "the original grid only (tau 0.5 to 0.99)",
    },
    "model_tau_grid": "0.1, 0.2, 0.3, 0.4, then the replayed rules' grid 0.5 to 0.99; extended because with "
                      "balanced class weights every fold chose 0.5, the bottom of the original grid, so that grid "
                      "did not contain the choice; the replayed rules keep the original grid",
    "model_features": "per flash: fused top probability and entropy (bits); neural top probability and entropy; "
                      "neural support (the neural probability of the fused argmax); disagreement (neural and fused "
                      "argmax differ); prior support (the prior's probability of the fused argmax); prior top "
                      "probability and entropy; flash index (1-based); P8 adds the prior share (1 - NCF, "
                      "source_shares) and a missing indicator, the share coded 0 where NCF is undefined (both "
                      "divergence terms at most 1e-12); probabilities floored at 1e-12 as in measures.signal_table",
    "ncf_missing": "always 0 in every training row and every commit: a flash where both sources are flat has a "
                   "fused top probability of 1/36, below the 0.5 domain floor, so the domain never holds one",
    "model_fit": "StandardScaler then LogisticRegression(C=1.0, max_iter=1000), no class weights (primary: it "
                 "estimates the probability that the current fused argmax is the target, the scale of P1's tau), "
                 "one model per nested fold on the training participants' per-flash rows inside the domain, true "
                 "context (mixed training: true and the 20 permuted contexts, true weighing 1 and each draw 1/20 per "
                 "selection), each selection's rows sharing one unit of weight; label = the current fused argmax is "
                 "the target character; scores evaluated without matrix products. Sensitivity: "
                 "class_weight='balanced', whose class weights sklearn computes from row counts, so they ignore the "
                 "selection weights",
    "model_threshold_choice": "the tau of held-out fold k is chosen by BCI-Utility over the training participants "
                              "replayed with fold k's model (the model fitted on those participants), then read "
                              "on fold k's participants replayed with the same model",
    "model_tau_interior": "true when no fold chose either end of the extended grid (0.1 or 0.99)",
    "domain_delayed_share_at_choice": "participant-weighted share of held-out commits that the 0.5 domain floor "
                                      "held back at the chosen threshold (the model reached tau at an earlier "
                                      "flash, or at the last one, outside the domain), overall and by fold, for "
                                      "the main, mixed-training and one-partition blocks; under permuted context "
                                      "each selection's share is averaged over the draws",
    "nested": "participants dealt into 5 folds (shuffled with seed 0); for each arm the parameters with the highest "
              "BCI-Utility over the training folds' participants are chosen and the held-out participants are read "
              "there; metrics pool every participant at its own fold's choice. true_choice_on_permuted: chosen "
              "under true context, read under permuted context. Fixed folds (nested, mixed, unified): in every "
              "bootstrap replicate a drawn participant keeps its fold and the fold's model. Dealt folds "
              "(nested_dealt_folds, the replayed rules only): the folds are dealt again over the drawn "
              "participants in every replicate, as dynamic_stopping does. Both give the same point estimates",
    "seconds_per_correct_character": "mean seconds per selection / (2 x accuracy - 1): the time per net-correct "
                                     "character when every error is deleted and reselected; unbounded (+inf) at or "
                                     "below 50% accuracy. In an interval such replicates are ranked above every "
                                     "finite value, not dropped (replicates_ranked_infinite counts them); an "
                                     "infinite estimate or bound is null with <field>_infinite set; equals "
                                     "60 x log2(35) / BCI-Utility",
    "eeg_not_reached_errors_per_100": "wrong emissions whose neural argmax at the commit flash is also wrong, per "
                                      "100 selections; with the LM-driven errors they make up every error",
    "prior_hastened_share_model_rules": "undefined for the model arms (their threshold reads the model, not the "
                                        "fused posterior); reported as null",
    "headline_p": "two-sided bootstrap p = 2 x min(share of replicates <= 0, share of replicates >= 0) over the "
                  "defined replicates, floored at 1/(N + 1)",
    "refit_check": "Q2's fixed-fold bootstrap holds each fold's fitted models fixed; the refit check repeats the "
                   "first 200 replicates with the ten fold models (P7 and P8, unweighted, five folds) fitted again on "
                   "the drawn training participants and the thresholds chosen again; its two-sided p is Q2's "
                   "holm_input; spread ratios compare it with the fixed-model values of the same replicates",
    "sensitivity_unified_partition": "the nested folds also serve as the folds of the per-bin neural temperatures "
                                     "(swlda8, raw posterior refitted), of the prior temperature (fitted on the "
                                     "full cohort; participants outside the replay are training rows of every "
                                     "fold) and of the commit models; P1, P2v, P3v, P4v and every P7v/P8v variant "
                                     "replayed again on those calibrations, fixed folds",
    "sensitivity_mixed_training": "every P7/P8 variant with commit models fitted on true and permuted context with "
                                  "equal weight; thresholds still chosen under true context",
    "per_flash_heldout_auroc": "descriptive: discrimination of each participant's own-fold commit model for the "
                               "label at in-domain flashes, pooled over participants (true context, and pooled "
                               "permuted draws); no interval",
}


def _environment() -> dict:
    return ds._environment()


def _relative_name(path) -> str:
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(PROJECT).as_posix()
    except ValueError:
        return resolved.name


def input_hashes(paths) -> dict:
    """SHA-256 of each input file, keyed by its path relative to the project."""
    return {_relative_name(path): sha256_file(Path(path)) for path in paths}


def previous_digest_record(path, previous: dict | None) -> dict | None:
    """The digest this run reproduced value for value (``previous_digest_reproduced``), with its file hash
    and the commit that made it. It is a comparison target, not an input: no current file can have
    the hash of the digest this run replaces."""
    if previous is None:
        return None
    return {"path": _relative_name(path), "sha256": sha256_file(Path(path)), "code_sha": previous.get("code_sha")}


def _summarise(results: dict, refit: dict | None, args, settings: dict, complete: bool, stored_stopping: dict | None,
               previous: dict | None, threads: dict, started: float, draws_check: dict) -> dict:
    arms, unified, mixed, checks = {}, {}, {}, {}
    for model, out in results.items():
        arms[model] = {key: out[key] for key in (
            "n_selections", "participants", "folds", "nested", "nested_dealt_folds", "matched",
            "curve_mean_flash_range", "model_curves", "per_flash_heldout_auroc", "prior_calibration",
            "choices_true_context", "model_choices_permuted_context", "model_tau_by_fold", "model_tau_interior",
            "domain_delayed_share_at_choice")}
        arms[model]["commit_models"] = out["commit_models"]["true"]
        mixed[model] = {"nested": out["mixed"], "choices_true_context": out["mixed_choices_true_context"],
                        "commit_models": out["commit_models"]["mixed"]}
        unified[model] = {"nested": out["unified"], "choices_true_context": out["unified_choices_true_context"],
                          "calibration": out["unified_calibration"],
                          "fold_agreement_with_nested_folds": {
                              "neural_temperature": fold_agreement(out["fold_maps"]["neural_temperature"],
                                                                   out["fold_maps"]["nested"]),
                              "neural_temperature_same_label": sum(
                                  out["fold_maps"]["neural_temperature"][p] == f
                                  for p, f in out["fold_maps"]["nested"].items()),
                              "prior_temperature": fold_agreement(out["fold_maps"]["prior_temperature"],
                                                                  out["fold_maps"]["nested"]),
                              "neural_vs_prior_temperature": fold_agreement(out["fold_maps"]["neural_temperature"],
                                                                            out["fold_maps"]["prior_temperature"]),
                              "n_participants": len(out["fold_maps"]["nested"]),
                              "note": "participants in matching folds under the best one-to-one matching of fold "
                                      "labels (same_label: equal raw labels), in the dynamic_stopping calibration"}}
        checks[model] = {"engine_vs_replay_selection": out["engine_check"],
                         "model_engine_vs_commit_flash": out["model_engine_check"],
                         "prior_stacks_reproduced_max_abs_difference":
                             out["prior_stacks_reproduced_max_abs_difference"],
                         "every_selection_in_every_denominator": out["every_selection_in_every_denominator"],
                         "model_tau_interior_everywhere": all(all(by_arm.values())
                                                              for by_arm in out["model_tau_interior"].values())}
        if stored_stopping is not None:
            checks[model]["dynamic_stopping_reproduction"] = compare_dynamic_stopping(stored_stopping, model, out)
        if previous is not None:
            checks[model]["previous_digest_reproduced"] = compare_previous(previous, model, out)
    headlines = {}
    if HEADLINE_PRIOR in results:
        out = results[HEADLINE_PRIOR]
        q2, q3 = QUESTIONS["Q2"], QUESTIONS["Q3"]
        q2_key = f"nested|{HEADLINE_SCOPE}|P8v-P7v|{HEADLINE_METRIC}"
        q3_key = f"nested|{HEADLINE_SCOPE}|P4v-P3v|{HEADLINE_METRIC}"
        headlines["Q2"] = _headline(out, "Q2", q2, "nested", "fixed participant folds", q2_key,
                                    "unweighted logistic commit models, extended threshold grid")
        if refit is not None:
            headlines["Q2"]["refit_check"] = refit
            headlines["Q2"]["holm_input"] = {"p_two_sided": refit["p_two_sided"],
                                             "source": f"refit check, {refit['n_replicates']} replicates with the "
                                                       "fold models fitted again"}
        headlines["Q3"] = _headline(out, "Q3", q3, "nested", "fixed participant folds", q3_key)
        headlines["Q3"]["holm_input"] = {"p_two_sided": out["p_values"][q3_key],
                                         "source": "fixed participant folds, every replicate; no fitted model"}
        headlines["Q3_dealt_folds"] = _headline(out, "Q3", q3, "nested_dealt_folds",
                                                 "folds dealt again in every replicate",
                                                 f"nested_dealt|{HEADLINE_SCOPE}|P4v-P3v|{HEADLINE_METRIC}")
        for suffix, label in (("_balanced", "balanced"), ("_balanced_grid05", "balanced_original_grid")):
            contrast = (q2[0] + suffix, q2[1] + suffix)
            headlines[f"Q2_{label}"] = _headline(
                out, f"Q2, {label.replace('_', ' ')} commit models", contrast, "nested", "fixed participant folds",
                f"nested|{HEADLINE_SCOPE}|{contrast[0]}-{contrast[1]}|{HEADLINE_METRIC}")
        for suffix, label in (("", ""), ("_balanced", "_balanced"), ("_balanced_grid05", "_balanced_original_grid")):
            contrast = (q2[0] + suffix, q2[1] + suffix)
            for block, name in (("mixed", "mixed_training"), ("unified", "unified_partition")):
                headlines[f"Q2{label}_{name}"] = _headline(
                    out, f"Q2, {name.replace('_', ' ')}", contrast, block, "fixed participant folds",
                    f"{block}|{HEADLINE_SCOPE}|{contrast[0]}-{contrast[1]}|{HEADLINE_METRIC}")
        headlines["Q3_unified_partition"] = _headline(out, "Q3, unified partition", q3, "unified",
                                                      "fixed participant folds",
                                                      f"unified|{HEADLINE_SCOPE}|P4v-P3v|{HEADLINE_METRIC}")
        headlines["mechanism"] = _mechanism(out)
        headlines["note"] = ("Q2 (holm_input from the refit check) and Q3 (holm_input) enter the Holm correction "
                             "with Q1; every other entry is a sensitivity reading")
        if previous is not None:
            earlier = previous["headlines"]["Q2"]
            now = headlines["Q2_balanced_original_grid"]
            checks[HEADLINE_PRIOR]["previous_q2_reproduced"] = all(
                earlier[k] == now[k] for k in ("estimate", "ci_low", "ci_high", "p_two_sided", "replicates_used"))
        if PRIMARY_PRIOR in results:
            other = results[PRIMARY_PRIOR]
            headlines["reference_prior"] = {
                "prior": PRIMARY_PRIOR,
                "Q2_contrast": _headline(other, "Q2 contrast, reference prior", q2, "nested",
                                         "fixed participant folds", None),
                "Q2_contrast_balanced": _headline(other, "Q2 contrast, reference prior, balanced",
                                                  ("P8v_balanced", "P7v_balanced"), "nested",
                                                  "fixed participant folds", None),
                "Q3_contrast": _headline(other, "Q3 contrast, reference prior", q3, "nested",
                                         "fixed participant folds", None),
            }
    inputs = [ds.INTERMEDIATE / f"flash_{VARIANT}.parquet", selections_path(VARIANT), selections_path("logistic"),
              ds.PRIORS_TABLE, ds.PERMUTATIONS, DYNAMIC_STOPPING_DIGEST]
    return {
        "description": "Stopping arms under true and misleading context: replayed rules and learned commit models "
                       "(swlda8, static collection)",
        "code_sha": code_sha(),
        "code_files_sha256": {name: sha256_file(PROJECT / name) for name in CODE_FILES},
        "environment": _environment(),
        "blas_threads": threads,
        "workers": args.workers,
        "complete_run": complete,
        "settings": settings,
        "inputs_sha256": input_hashes(inputs),
        "previous_digest": previous_digest_record(args.previous_digest, previous),
        "bootstrap": {"replicates": args.replicates, "seed": SEED, "cluster": CLUSTER,
                      "weighting": "participant-weighted (mean of participant means)",
                      "draws": "run_stats.cluster_bootstrap via dynamic_stopping.bootstrap_vector; every arm, "
                               "contrast and sensitivity sees the same replicates; the refit check uses the first "
                               f"{args.refit_replicates} of them (measures.replicate_draws)"},
        "design": {
            "decoder": VARIANT, "priors": list(results), "reference_prior": PRIMARY_PRIOR,
            "headline_prior": HEADLINE_PRIOR, "contexts": list(CONTEXTS), "scopes": list(SCOPES),
            "arms": list(ARMS), "rule_cells": len(ds.rules_grid()), "model_cells": len(model_grid(0)),
            "tau_grid": list(ds.TAU_GRID), "model_tau_grid": list(MODEL_TAU_GRID),
            "original_grid_min_tau": ORIGINAL_GRID_MIN_TAU,
            "tau_n_grid": list(ds.TAU_N_GRID), "kappa_grid": list(ds.KAPPA_GRID),
            "tau_c_grid": list(ds.TAU_C_GRID), "delta_grid": list(ds.DELTA_GRID),
            "model_features": {kind: list(sm.feature_names(with_ncf=WITH_NCF[kind])) for kind in MODEL_KINDS},
            "model_domain_fused_top_p": sm.DOMAIN_FUSED_TOP_P,
            "model": {"C": sm.C, "max_iter": sm.MAX_ITER, "class_weight": {"primary": None,
                                                                           "sensitivity": "balanced"}},
            "model_variants": {suffix or "(none)": {"weighting": w, "lowest_tau": t}
                               for suffix, (w, t) in MODEL_VARIANTS.items()},
            "nested_folds": N_FOLDS, "nested_seed": ds.NESTED_SEED,
            "matched_mean_flashes": list(ds.MATCHED_FLASHES),
            "seconds_per_flash": ds.SECONDS_PER_FLASH, "pause_seconds": ds.PAUSE_SECONDS,
            "contrasts": [f"{a}-{b}" for a, b in CONTRASTS],
            "refit_replicates": args.refit_replicates,
        },
        "definitions": DEFINITIONS,
        "permutation_draws": draws_check,
        "headlines": headlines,
        "arms": arms,
        "sensitivity_unified_partition": unified,
        "sensitivity_mixed_training": mixed,
        "checks": checks,
        "seconds": round(time.time() - started, 1),
    }


def _failures(safe: dict, draws_check: dict) -> list[str]:
    failures = []
    for model, check in safe["checks"].items():
        for weighting, engine in check["model_engine_vs_commit_flash"].items():
            if engine["n_mismatched"] or engine["fused_vs_engine_max_abs_difference"] != 0.0:
                failures.append(f"{model}: model engine ({weighting})")
        if check["engine_vs_replay_selection"]["n_mismatched"]:
            failures.append(f"{model}: engine")
        if check["prior_stacks_reproduced_max_abs_difference"] != 0.0:
            failures.append(f"{model}: prior stacks")
        if not check["every_selection_in_every_denominator"]:
            failures.append(f"{model}: denominators")
        reproduction = check.get("dynamic_stopping_reproduction")
        if reproduction is not None and (reproduction["n_differing_p1_p2v_p3v_p4v"]
                                         or not reproduction["n_values_p1_p2v_p3v_p4v"]):
            failures.append(f"{model}: P1, P2v, P3v or P4v differs from the stored dynamic-stopping digest")
        earlier = check.get("previous_digest_reproduced")
        if earlier is not None and (earlier["n_differing"] or not earlier["n_values"]):
            failures.append(f"{model}: the balanced original-grid arms differ from the earlier digest")
        if check.get("previous_q2_reproduced") is False:
            failures.append(f"{model}: the earlier Q2 is not reproduced")
    refit = safe["headlines"].get("Q2", {}).get("refit_check")
    if refit is not None:
        if refit["check_fixed_models_max_abs_difference"] not in (0.0, None):
            failures.append("refit check: fixed-model replicates differ from the main bootstrap")
        if refit["check_identity_refit_minus_point"] not in (0.0, None):
            failures.append("refit check: refitting on every participant does not give the point estimate")
    if draws_check["mismatched_seeds"]:
        failures.append("permutation draws")
    return failures


STRICT_DEFINITIONS = {
    "strict_nesting": "every temperature that builds a participant's features is fitted without the outer-test "
                      "participants of the outer fold that reads it (dynamic_stopping_strict_digest: neural "
                      "partial-flash temperatures on the replay's participants outside fold k, the prior temperature "
                      "on every cohort participant outside fold k, a training participant's own rows with an inner "
                      "participant-grouped 5-fold cross-fit); fold k's commit models are fitted on its training "
                      "participants' per-flash rows built with that calibration, and every selection is replayed with "
                      "fold k's calibration and models. One partition throughout: calibration, models, choice and "
                      "reading use the nested folds",
    "nested": "for each outer fold k and arm, the parameters with the highest BCI-Utility over the training "
              "participants replayed with fold k's calibration and models are chosen and read on fold k's "
              "participants replayed with the same; metrics pool every participant at its own fold's choice. Fixed "
              "folds: in every bootstrap replicate a drawn participant keeps its fold and the fold's calibration and "
              "models. true_choice_on_permuted: chosen under true context, read under permuted context",
    "matched_speed_calibration": "every participant is read at its own outer fold's calibration and models",
    "refit_check": "Q2's fixed-fold bootstrap holds each fold's models fixed; the refit check repeats the first 200 "
                   "replicates with the unweighted P7 and P8 models of every fold present fitted again on the drawn "
                   "training participants' rows under that fold's calibration (fitted once per outer fold on its "
                   "training participants and held fixed) and the thresholds chosen again; its two-sided p is Q2's "
                   "holm_input",
    "stored_calibration_rule_arms": "the stored calibration (cross-fitted once before the outer split) replayed "
                                    "here: the fixed-fold point estimates of the rule arms must equal the stored "
                                    "digest's",
    "not_rerun": {
        "nested_dealt_folds": "folds dealt again in every replicate would need every replicate's folds calibrated "
                               "again; only fixed folds are read",
        "sensitivity_unified_partition": "the one-partition sensitivity of stopping_arms_digest aligns the partitions "
                                         "without strict nesting; here every fold is strictly nested",
    },
}


def _same_estimate(block, value) -> bool:
    """A stored interval's estimate against a recomputed value (an infinite estimate is stored as null with a flag)."""
    estimate = block.get("estimate") if isinstance(block, dict) else None
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return estimate is None and "estimate_infinite" not in (block or {})
    if np.isinf(value):
        return estimate is None and (block or {}).get("estimate_infinite") == ("+inf" if value > 0 else "-inf")
    return estimate is not None and abs(float(estimate) - float(value)) <= 1e-12


def stored_rule_check(stored: dict, model: str, out: dict) -> dict:
    """Every rule arm's (and rule contrast's) fixed-fold point estimate of the stored digest, on the stored calibration."""
    previous = stored["arms"][model]["nested"]
    n_values, differing = 0, []
    for scope, by_arm in out["stored_calibration_rule_point_estimates"].items():
        readings = dict(by_arm)
        for a, b in RULE_CONTRASTS:
            readings[f"{a}-{b}"] = {m: by_arm[a][m] - by_arm[b][m] for m in NESTED_METRICS}
        for key, metrics in readings.items():
            for metric in NESTED_METRICS:
                n_values += 1
                if not _same_estimate(previous[scope][key][metric], metrics[metric]):
                    differing.append(f"{scope}.{key}.{metric}")
    return {"n_values": n_values, "n_differing": len(differing), "differing": differing[:20]}


def strict_time_fold(model: str, settings: dict, k: int, n_refit: int) -> dict:
    """Seconds of each step of one outer fold of strict_prior_task, and of n_refit refit replicates of that fold."""
    positions = ds.static_rows(settings)
    targets, groups = ds._targets_groups(positions)
    grid = ds.rules_grid()
    marks = {"start": time.time()}
    paths_k, stacks_k, _ = ds.strict_fold_inputs(VARIANT, model, settings, k)
    marks["calibration"] = time.time()
    participants, _ = ds.fold_arrays(paths_k, stacks_k, targets, groups, grid)
    marks["rule_replay"] = time.time()
    fold_map = ds.outer_fold_map(groups)
    fold_of = {p: fold_map[p] for p in participants}
    fitted, _, _ = strict_fold_models(paths_k, stacks_k, targets, groups, fold_of, k,
                                      modes={"true": False, "mixed": True})
    marks["model_fits"] = time.time()
    model_replay_fold(paths_k, stacks_k, targets, groups, fitted, k, fold_of, collect_mode="true")
    marks["model_replay"] = time.time()
    state = refit_state(paths_k, stacks_k, targets, groups, np.asarray(participants, dtype=object), fold_of)
    marks["refit_state"] = time.time()
    draws = replicate_draws(np.asarray(participants, dtype=object), max(n_refit, 1), SEED)[1]
    for r in range(n_refit):
        strict_fold_versions(state, draws[r], strict_fold_refit_models(state, draws[r], k), k)
    marks["refit_replicates"] = time.time()
    names = list(marks)
    return {name: round(marks[name] - marks[previous], 1) for previous, name in zip(names[:-1], names[1:])}


def _strict_summarise(results: dict, refit: dict | None, args, settings: dict, complete: bool, threads: dict,
                      started: float, draws_check: dict, stored: dict | None) -> dict:
    arms, mixed, checks = {}, {}, {}
    for model, out in results.items():
        arms[model] = {key: out[key] for key in (
            "n_selections", "participants", "folds", "nested", "matched", "curve_mean_flash_range", "model_curves",
            "per_flash_heldout_auroc", "choices_true_context", "model_choices_permuted_context", "model_tau_by_fold",
            "model_tau_interior", "domain_delayed_share_at_choice", "calibration_by_fold", "prior_calibration_stored")}
        arms[model]["commit_models"] = out["commit_models"]["true"]
        mixed[model] = {"nested": out["mixed"], "choices_true_context": out["mixed_choices_true_context"],
                        "commit_models": out["commit_models"]["mixed"]}
        checks[model] = {"engine_vs_replay_selection_fold_0": out["engine_check"],
                         "model_engine_vs_commit_flash_fold_0": out["model_engine_check"],
                         "every_selection_in_every_denominator": out["every_selection_in_every_denominator"],
                         "model_tau_interior_everywhere": all(all(by_arm.values())
                                                              for by_arm in out["model_tau_interior"].values())}
        if stored is not None:
            checks[model]["stored_calibration_reproduces_stored_rule_arms"] = stored_rule_check(stored, model, out)
    headlines = {}
    if HEADLINE_PRIOR in results:
        out = results[HEADLINE_PRIOR]
        q2, q3 = QUESTIONS["Q2"], QUESTIONS["Q3"]
        q2_key = f"nested|{HEADLINE_SCOPE}|P8v-P7v|{HEADLINE_METRIC}"
        q3_key = f"nested|{HEADLINE_SCOPE}|P4v-P3v|{HEADLINE_METRIC}"
        headlines["Q2"] = _headline(out, "Q2", q2, "nested", "fixed participant folds, strict nesting", q2_key,
                                    "unweighted logistic commit models, extended threshold grid")
        if refit is not None:
            headlines["Q2"]["refit_check"] = refit
            headlines["Q2"]["holm_input"] = {"p_two_sided": refit["p_two_sided"],
                                             "source": f"refit check, {refit['n_replicates']} replicates with the "
                                                       "fold models fitted again"}
        headlines["Q3"] = _headline(out, "Q3", q3, "nested", "fixed participant folds, strict nesting", q3_key)
        headlines["Q3"]["holm_input"] = {"p_two_sided": out["p_values"][q3_key],
                                         "source": "fixed participant folds, every replicate; no fitted model"}
        for suffix, label in (("_balanced", "balanced"), ("_balanced_grid05", "balanced_original_grid")):
            contrast = (q2[0] + suffix, q2[1] + suffix)
            headlines[f"Q2_{label}"] = _headline(
                out, f"Q2, {label.replace('_', ' ')} commit models", contrast, "nested",
                "fixed participant folds, strict nesting",
                f"nested|{HEADLINE_SCOPE}|{contrast[0]}-{contrast[1]}|{HEADLINE_METRIC}")
        for suffix, label in (("", ""), ("_balanced", "_balanced"), ("_balanced_grid05", "_balanced_original_grid")):
            contrast = (q2[0] + suffix, q2[1] + suffix)
            headlines[f"Q2{label}_mixed_training"] = _headline(
                out, "Q2, mixed training", contrast, "mixed", "fixed participant folds, strict nesting",
                f"mixed|{HEADLINE_SCOPE}|{contrast[0]}-{contrast[1]}|{HEADLINE_METRIC}")
        headlines["mechanism"] = _mechanism(out)
        headlines["note"] = ("strict nesting of the stored headlines: Q2 (holm_input from the refit check) and Q3 "
                             "(holm_input); every other entry is a sensitivity reading")
        if PRIMARY_PRIOR in results:
            other = results[PRIMARY_PRIOR]
            headlines["reference_prior"] = {
                "prior": PRIMARY_PRIOR,
                "Q2_contrast": _headline(other, "Q2 contrast, reference prior", q2, "nested",
                                         "fixed participant folds, strict nesting", None),
                "Q2_contrast_balanced": _headline(other, "Q2 contrast, reference prior, balanced",
                                                  ("P8v_balanced", "P7v_balanced"), "nested",
                                                  "fixed participant folds, strict nesting", None),
                "Q3_contrast": _headline(other, "Q3 contrast, reference prior", q3, "nested",
                                         "fixed participant folds, strict nesting", None),
            }
    inputs = [ds.INTERMEDIATE / f"flash_{VARIANT}.parquet", selections_path(VARIANT), selections_path("logistic"),
              ds.PRIORS_TABLE, ds.PERMUTATIONS]
    return {
        "description": "Stopping arms under true and misleading context with strictly nested calibration: replayed "
                       "rules and learned commit models (swlda8, static collection)",
        "code_sha": code_sha(),
        "code_files_sha256": {name: sha256_file(PROJECT / name) for name in CODE_FILES + (
            "authorship/strict_calibration.py",)},
        "environment": _environment(),
        "blas_threads": threads,
        "workers": args.workers,
        "complete_run": complete,
        "settings": settings,
        "inputs_sha256": input_hashes(inputs),
        "stored_digest": previous_digest_record(args.previous_digest, stored),
        "bootstrap": {"replicates": args.replicates, "seed": SEED, "cluster": CLUSTER,
                      "weighting": "participant-weighted (mean of participant means)",
                      "draws": "run_stats.cluster_bootstrap via dynamic_stopping.bootstrap_vector; every arm, "
                               "contrast and sensitivity sees the same replicates; the refit check uses the first "
                               f"{args.refit_replicates} of them (measures.replicate_draws)",
                      "folds": "fixed: a drawn participant keeps its outer fold, its calibration and its models"},
        "design": {
            "decoder": VARIANT, "priors": list(results), "reference_prior": PRIMARY_PRIOR,
            "headline_prior": HEADLINE_PRIOR, "contexts": list(CONTEXTS), "scopes": list(SCOPES),
            "arms": list(ARMS), "rule_cells": len(ds.rules_grid()), "model_cells": len(model_grid(0)),
            "tau_grid": list(ds.TAU_GRID), "model_tau_grid": list(MODEL_TAU_GRID),
            "original_grid_min_tau": ORIGINAL_GRID_MIN_TAU,
            "model_features": {kind: list(sm.feature_names(with_ncf=WITH_NCF[kind])) for kind in MODEL_KINDS},
            "model_domain_fused_top_p": sm.DOMAIN_FUSED_TOP_P,
            "nested_folds": N_FOLDS, "nested_seed": ds.NESTED_SEED, "inner_folds": N_FOLDS,
            "matched_mean_flashes": list(ds.MATCHED_FLASHES),
            "contrasts": [f"{a}-{b}" for a, b in CONTRASTS],
            "refit_replicates": args.refit_replicates,
            "stored_digest": DIGEST.name,
        },
        "definitions": {**DEFINITIONS, **STRICT_DEFINITIONS},
        "permutation_draws": draws_check,
        "headlines": headlines,
        "arms": arms,
        "sensitivity_mixed_training": mixed,
        "checks": checks,
        "seconds": round(time.time() - started, 1),
    }


def _strict_failures(safe: dict, draws_check: dict) -> list[str]:
    failures = []
    for model, check in safe["checks"].items():
        for weighting, engine in check["model_engine_vs_commit_flash_fold_0"].items():
            if engine["n_mismatched"] or engine["fused_vs_engine_max_abs_difference"] != 0.0:
                failures.append(f"{model}: model engine ({weighting})")
        if check["engine_vs_replay_selection_fold_0"]["n_mismatched"]:
            failures.append(f"{model}: engine")
        if not check["every_selection_in_every_denominator"]:
            failures.append(f"{model}: denominators")
        reproduction = check.get("stored_calibration_reproduces_stored_rule_arms")
        if reproduction is not None and (reproduction["n_differing"] or not reproduction["n_values"]):
            failures.append(f"{model}: the stored calibration's rule arms differ from the stored digest")
    refit = safe["headlines"].get("Q2", {}).get("refit_check")
    if refit is not None:
        if refit["check_fixed_models_max_abs_difference"] not in (0.0, None):
            failures.append("refit check: fixed-model replicates differ from the main bootstrap")
        if refit["check_identity_refit_minus_point"] not in (0.0, None):
            failures.append("refit check: refitting on every participant does not give the point estimate")
    if draws_check["mismatched_seeds"]:
        failures.append("permutation draws")
    return failures


def strict_main(args, models: list, settings: dict, complete: bool, threads: dict, started: float,
                draws_check: dict) -> None:
    """--strict-nesting: every arm under strictly nested calibration, written to the strict digest."""
    if args.time_folds is not None:
        folds = [int(value) for value in args.time_folds.split(",") if value.strip()]
        for model in models:
            for k in folds:
                _log(f"timing {model} fold {k}: {json.dumps(strict_time_fold(model, settings, k, 5))}")
        return
    results, by_fold = {}, {}
    n_refit = args.refit_replicates
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=context) as pool:
        futures = [pool.submit(strict_prior_task, model, settings) for model in models]
        if HEADLINE_PRIOR in models and n_refit:
            futures += [pool.submit(strict_refit_fold_task, HEADLINE_PRIOR, settings, k, n_refit)
                        for k in range(N_FOLDS)]
        for future in as_completed(futures):
            kind, key, out, seconds = future.result()
            if kind == "strict_prior":
                results[key] = out
            else:
                by_fold[key[1]] = out
            _log(f"{kind} {key} done ({seconds:.0f} s); {len(results)} priors, {len(by_fold)}/{N_FOLDS} refit folds")
    results = {model: results[model] for model in models}
    refit = None
    if by_fold:
        out = results[HEADLINE_PRIOR]
        participants = np.array(out["participants"], dtype=object)
        folds = np.array([out["folds"][p] for p in out["participants"]], dtype=int)
        refit = refit_summary(strict_refit_parts(by_fold, participants, folds, n_refit), out, n_refit)
    stored = (json.loads(args.previous_digest.read_text())
              if settings["participants"] is None and settings["draws"] == ds.N_PERMUTED_DRAWS
              and args.previous_digest.exists() else None)
    digest = _strict_summarise(results, refit, args, settings, complete, threads, started, draws_check, stored)
    safe = ds._json_safe(digest)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pending = args.output.with_name(args.output.name + ".pending")
    pending.write_text(json.dumps(safe, indent=1, allow_nan=False) + "\n")
    failures = _strict_failures(safe, draws_check)
    if failures:
        raise SystemExit(f"checks failed (digest left at {pending}): {failures}")
    os.replace(pending, args.output)
    _log(f"wrote {args.output} in {safe['seconds']} s")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--replicates", type=int, default=N_BOOTSTRAP)
    parser.add_argument("--draws", type=int, default=ds.N_PERMUTED_DRAWS)
    parser.add_argument("--refit-replicates", type=int, default=REFIT_REPLICATES)
    parser.add_argument("--participants", type=int, default=None, help="evenly spaced subset (smoke runs)")
    parser.add_argument("--priors", default=",".join(PRIORS))
    parser.add_argument("--output", type=Path, default=None,
                        help=f"default {DIGEST.relative_to(PROJECT)} ({STRICT_DIGEST.relative_to(PROJECT)} with "
                             "--strict-nesting)")
    parser.add_argument("--dynamic-stopping-digest", type=Path, default=DYNAMIC_STOPPING_DIGEST)
    parser.add_argument("--previous-digest", type=Path, default=PREVIOUS_DIGEST,
                        help="with --strict-nesting: the stored digest whose rule arms the stored calibration must "
                             "reproduce")
    parser.add_argument("--strict-nesting", action="store_true",
                        help="strictly nested calibration for every outer fold; writes the strict digest")
    parser.add_argument("--time-folds", default=None,
                        help="with --strict-nesting: run only these outer folds of each prior (comma-separated) "
                             "and print the seconds of each step, for a run-time estimate; writes nothing")
    args = parser.parse_args()
    # Before anything else: a strict rerun never takes the stored digest's name.
    args.output = digest_output(args.output, args.strict_nesting)
    if not 1 <= args.workers <= 4:
        raise SystemExit("use 1 to 4 worker processes")
    threads = {name: os.environ.get(name) for name in ds.BLAS_VARIABLES}
    if any(value != "1" for value in threads.values()):
        raise SystemExit(f"set every BLAS thread variable to 1 before running: {threads}")
    if args.draws < 1:
        raise SystemExit("--draws must be at least 1")
    if not 0 <= args.refit_replicates <= args.replicates:
        raise SystemExit("--refit-replicates must lie in [0, --replicates]")
    models = [m.strip() for m in args.priors.split(",") if m.strip()]
    if set(models) - set(PRIORS) or not models:
        raise SystemExit(f"priors from {list(PRIORS)}")
    started = time.time()
    settings = {"replicates": args.replicates, "draws": args.draws, "participants": args.participants}
    complete = (args.participants is None and args.replicates == N_BOOTSTRAP and args.draws == ds.N_PERMUTED_DRAWS
                and models == list(PRIORS) and args.refit_replicates == REFIT_REPLICATES)
    positions = ds.static_rows(settings)
    _log(f"{len(positions)} static selections, {ds._baseline().iloc[positions][CLUSTER].nunique()} participants")
    draws_check = ds.verify_permutation_draws(args.draws)
    _log(f"permutation draws regenerated identically: {draws_check['n_draws_regenerated_identically']}/{args.draws}")
    if args.strict_nesting:
        strict_main(args, models, settings, complete, threads, started, draws_check)
        return

    results, refit_parts = {}, []
    chunks = [list(range(start, min(start + REFIT_CHUNK, args.refit_replicates)))
              for start in range(0, args.refit_replicates, REFIT_CHUNK)]
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=context) as pool:
        futures = [pool.submit(prior_task, model, settings) for model in models]
        if HEADLINE_PRIOR in models:
            futures += [pool.submit(refit_task, HEADLINE_PRIOR, settings, chunk, args.refit_replicates)
                        for chunk in chunks]
        for future in as_completed(futures):
            kind, model, out, seconds = future.result()
            if kind == "prior":
                results[model] = out
            else:
                refit_parts.append(out)
            _log(f"{kind} {model} done ({seconds:.0f} s); {len(results)} priors, {len(refit_parts)}/{len(chunks)} "
                 f"refit chunks")
    results = {model: results[model] for model in models}
    refit = (refit_summary(refit_parts, results[HEADLINE_PRIOR], args.refit_replicates)
             if refit_parts else None)
    stored_stopping = json.loads(args.dynamic_stopping_digest.read_text()) if complete else None
    previous = json.loads(args.previous_digest.read_text()) if complete and args.previous_digest.exists() else None
    digest = _summarise(results, refit, args, settings, complete, stored_stopping, previous, threads, started, draws_check)
    safe = ds._json_safe(digest)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pending = args.output.with_name(args.output.name + ".pending")
    pending.write_text(json.dumps(safe, indent=1, allow_nan=False) + "\n")
    failures = _failures(safe, draws_check)
    if failures:
        raise SystemExit(f"checks failed (digest left at {pending}): {failures}")
    os.replace(pending, args.output)
    _log(f"wrote {args.output} in {safe['seconds']} s")


if __name__ == "__main__":
    main()
