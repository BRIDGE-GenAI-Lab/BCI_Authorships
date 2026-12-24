"""Dynamic-stopping replay of stopping rules on recorded flash sequences.

P300 spellers use a language prior mainly under dynamic stopping: the speller keeps flashing until
its posterior is confident enough, so a confident prior makes it stop earlier. This script replays
that decision on the recorded flash sequences of every static-collection selection (StudyB CB,
StudyF Static, StudyL CB/CBCol/RC; authorship.validity.STATIC_CELLS). Dynamic-condition recordings
end at the online stop, so they hold no flashes beyond it and are not replayed.

For every selection the neural posterior after each flash (authorship.flashes.posterior_path) is
fused with a language-model prior at every flash, and each stopping rule of
authorship.sequential commits at the first flash that satisfies it, else at the last recorded flash
(a capped commit, kept in every denominator):

* P0 neural only; P1 fused; P1a fused with 0.9 x prior + 0.1 x uniform;
* P2 fused plus neural support of the fused choice at least tau_n;
* P3 fused plus agreement of the neural and fused argmax;
* P4 fused plus a neural contribution fraction (NCF) of at least kappa;
* P5 fused plus a neural top probability of at least tau_c (a neural-confidence floor);
* P6 fused plus a prior's pull D(f||n) of at most delta bits (a cap on the prior's pull; n is the neural
  term as it enters the fusion, the beta-weighted path at beta other than 1).

Thresholds tau in {0.5, ..., 0.99}, tau_n in {0.1, 0.2, 0.3, 0.5}, kappa in {0.5, ..., 0.9} (130
rule-threshold cells). Each source-aware rule also has a neural-fallback twin (P2v, P3v, P4v; 100 more
cells): the same commit condition, but a selection that never meets it emits the neural argmax at its
last flash instead of the fused argmax (sequential.replay_selection(cap_fallback="neural")). P3v is the
rule under which the prior can hasten a commit but never override the neural argmax. P5 and P6, with
tau_c in {0.1, 0.2, 0.3, 0.5} and delta in {0.1, 0.25, 0.5, 1} bits, and their twins P5v and P6v follow
as cells 230-389, so cells 0-229 keep their numbers. Decoders: swlda8 (the reconstruction of the source studies' classifier, every
recorded flash, as online; primary), EEGNet and the logistic decoder (artefact-free flashes; a
rejected flash adds no evidence but still takes time). Priors: the reference prior (Qwen2.5-32B)
and the Kneser-Ney 5-gram, each with that selection's held-out prior temperature
(calibration.calibrated_fusion_frame on the full cohort, t_lm_used). Neural paths are calibrated with
held-out-participant temperatures per 18-flash bin (sequential.fit_partial_temperatures, primary);
the raw swlda8 posterior and a minimum of 18 flashes before any commit are sensitivity variants.

Contexts: the true context and misleading context, the latter from the first 20 stored stratified
permutation draws of Table S29 (seeds 0 to 19; the same strata), each draw's context prior taken
from the already-scored priors with the selection's own prior temperature. A selection's outcomes
are averaged over the 20 draws before any aggregation. Selections in strata that admit no
permutation (every first-position selection, whose context is empty, and one singleton stratum)
keep their own context in every draw, as a stratified permutation leaves them.

Time per selection = flashes x 0.25 s + 3.5 s. Every summary is participant-weighted (mean of
participant means); ITR (Wolpaw) and BCI-Utility use N = 36 and are computed from the
participant-weighted accuracy and mean seconds of a cell. An LM-driven error is a fused emission
that is wrong while the neural argmax at the commit flash is right. Intervals come from the
participant-cluster bootstrap of run_stats (2,000 replicates, seed 20260726); every contrast of one
rule against another uses the same resampled participants in both arms.

Digest sections: curves, matched_speed (each rule interpolated at mean flashes 20, 30, 45, 60, 75, 90),
nested (participant-grouped 5-fold choice of each rule's parameters by BCI-Utility on the training
folds, evaluated on the held-out fold, with the choice redone inside every bootstrap replicate),
archive_validation (simulated neural-only stopping at 0.9 on StudyF Static against the archived
StudyF Dyn) and system_speed (the prior's speed and misleading-context footprint across every
non-uniform prior and fusion exponent, against the copy-spelling statistics of the measure
comparison digest).

Reported numbers come from the pinned environment with single-threaded BLAS
(OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=VECLIB_MAXIMUM_THREADS=MKL_NUM_THREADS=1); parallelism is
worker processes only, and the result does not depend on the number of workers.

The script stops before computing anything unless numpy, scipy, scikit-learn and pandas are the pinned
versions (requirements-pinned.txt, authorship/provenance.PINNED_VERSIONS); --allow-unpinned-environment
runs it anyway and records the mismatch in the digest (``environment_pinned``). The digest in
results/digests/ is not overwritten by a rerun: a rerun at this commit also replays rules P5 and P6, so it
holds more cells than the stored file; --compare-to checks that it reproduces the stored values.

--strict-nesting reruns the nested analyses with strictly nested calibration (strict_grid_task): for each
outer fold of the nested choice, the neural partial-flash temperatures and the prior temperature are fitted on
the outer-training participants only, a training participant's own paths with an inner cross-fit, and every
reading uses that one partition. It writes dynamic_stopping_strict_digest.json and refuses the stored name.

Usage: python scripts/dynamic_stopping.py [--workers 4] [--replicates 2000] [--draws 20]
       [--participants N (evenly spaced subset, for a smoke run)] [--output path]
       [--compare-to results/digests/dynamic_stopping_digest.json] [--allow-unpinned-environment]
       [--strict-nesting]
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing
import os
import platform
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "scripts"))

from authorship.attribution import N_SYMBOLS, PROBABILITY_FLOOR  # noqa: E402
from authorship.calibration import apply_temperature, calibrated_fusion_frame  # noqa: E402
from authorship.flashes import posterior_path, unpack_membership  # noqa: E402
from authorship.grid import symbol_index  # noqa: E402
from authorship.measures import fuse_rows  # noqa: E402
from authorship.paths import companion_root  # noqa: E402
from authorship.sequential import (  # noqa: E402
    _NCF_TOTAL_FLOOR,
    _SUM_TOLERANCE,
    _UNIFORM_TOLERANCE,
    P1A_PRIOR_WEIGHT,
    RULES,
    _as_distribution_rows,
    _prior_pull_rows,
    calibrate_paths,
    fit_partial_temperatures,
    replay_selection,
)
from authorship.validity import DECISION_LAG_FLASHES, STOP_THRESHOLD, collection_stratum  # noqa: E402
from build_permuted_context_prior import DEFAULT_STRATUM_COLUMNS, permute  # noqa: E402
from decoder_validity import selections_path  # noqa: E402
from authorship.provenance import OVERRIDE_FLAG, code_provenance, require_pinned_environment, sha256_file  # noqa: E402
from authorship.strict_calibration import nested_temperatures  # noqa: E402
from run_stats import (  # noqa: E402
    BETA_GRID,
    CLUSTER,
    INTERMEDIATE,
    N_BOOTSTRAP,
    OUTPUT,
    PRIMARY_PRIOR,
    SEED,
    cluster_bootstrap,
    full_prior_frame,
)

DIGEST = OUTPUT / "dynamic_stopping_digest.json"
STRICT_DIGEST = OUTPUT / "dynamic_stopping_strict_digest.json"
MEASURE_DIGEST = PROJECT / "results" / "digests" / "measure_comparison_digest.json"
PERMUTATIONS = INTERMEDIATE / "permuted_context_selections_stratified.parquet"
PRIORS_TABLE = INTERMEDIATE / "priors.parquet"
KEY_COLUMNS = ["relative_path", "trial_number"]

PRIMARY_DECODER = "swlda8"
DECODERS = ("swlda8", "eegnet", "logistic")
# Decoders replayed on every recorded flash, as the online classifier used them (no artefact rejection).
ALL_FLASH_DECODERS = ("swlda8",)
KN_PRIOR = "ngram5_kn"
PRIORS = (PRIMARY_PRIOR, KN_PRIOR)
UNIFORM_PRIOR = "uniform"
HELD_OUT = "held_out_per_bin"
RAW = "raw"
MIN_FLASHES_SENSITIVITY = 18
COMMON_PAUSE = "common"
STUDY_PAUSE = "study"
VARIANTS = {
    "swlda8": {"decoder": "swlda8", "calibration": HELD_OUT, "min_flashes": 0, "pause": COMMON_PAUSE,
               "role": "primary"},
    "swlda8_raw": {"decoder": "swlda8", "calibration": RAW, "min_flashes": 0, "pause": COMMON_PAUSE,
                   "role": "sensitivity: raw online posterior (no temperature)"},
    "swlda8_min18": {"decoder": "swlda8", "calibration": HELD_OUT, "min_flashes": MIN_FLASHES_SENSITIVITY,
                     "pause": COMMON_PAUSE,
                     "role": "sensitivity: no commit before 18 flashes (one checkerboard sequence)"},
    "eegnet": {"decoder": "eegnet", "calibration": HELD_OUT, "min_flashes": 0, "pause": COMMON_PAUSE,
               "role": "sensitivity: decoder"},
    "logistic": {"decoder": "logistic", "calibration": HELD_OUT, "min_flashes": 0, "pause": COMMON_PAUSE,
                 "role": "sensitivity: decoder"},
    "swlda8_pause": {"decoder": "swlda8", "calibration": HELD_OUT, "min_flashes": 0, "pause": STUDY_PAUSE,
                     "role": "sensitivity: each study's measured inter-selection pause instead of 3.5 s"},
}

TAU_GRID = (0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.925, 0.95, 0.975, 0.99)
TAU_N_GRID = (0.1, 0.2, 0.3, 0.5)
KAPPA_GRID = (0.5, 0.6, 0.7, 0.8, 0.9)
TAU_C_GRID = (0.1, 0.2, 0.3, 0.5)
# By Pinsker's inequality a pull of delta bits changes no symbol's probability by more than
# sqrt(delta x ln 2 / 2): 0.19, 0.29, 0.42 and 0.59 here.
DELTA_GRID = (0.1, 0.25, 0.5, 1.0)
SECONDS_PER_FLASH = 0.25
PAUSE_SECONDS = 3.5
FLASHES_PER_BIN = 18
N_FOLDS = 5
NESTED_SEED = 0
MATCHED_FLASHES = (20, 30, 45, 60, 75, 90)
COST_WEIGHTS = (1, 2, 5)
N_PERMUTED_DRAWS = 20
PERMUTATION_SEED_START = 0
PERMUTATION_STRATA = ["position_in_phrase", "study", "context_length_bucket"]
SYSTEM_TAU = 0.9
ARCHIVE_STATIC_CELL = ("StudyF", "Static")
ARCHIVE_DYNAMIC_CELL = ("StudyF", "Dyn")
STUDY_F_CAP = 126
# Archived StudyF Dyn selections that ran to the cap hold 127 recorded flashes.
RECORDED_CAP = 127
# A matched-speed reading or contrast is marked reliable when at least this share of the bootstrap
# replicates reach the target mean flashes (the others are dropped from its interval).
RELIABLE_SHARE = 0.95
REPLAY_CHECK_SELECTIONS = 12
BLAS_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS")
SYSTEM_FOOTPRINTS = ("flashes_saved", "extra_lm_driven_errors_per_100_permuted",
                     "lm_driven_errors_per_100_permuted_minus_true")
SYSTEM_PREDICTORS = ("mean_prior_share", "reversal_rate", "mean_fused_minus_neural_top_p")

# Neural-fallback twins of P2 to P6: the same commit conditions, but a selection that reaches its last
# recorded flash without meeting them emits the neural argmax there instead of the fused argmax.
NEURAL_FALLBACK = {"P2v": "P2", "P3v": "P3", "P4v": "P4", "P5v": "P5", "P6v": "P6"}
# Grid order: the rules of cells 0-229 first (P0 to P4, then the twins P2v to P4v), then P5, P6, P5v and
# P6v, so an earlier cell number still names the same rule and thresholds.
GRID_RULES = ("P0", "P1", "P1a", "P2", "P3", "P4", "P2v", "P3v", "P4v", "P5", "P6", "P5v", "P6v")
BASE_RULE = {**{rule: rule for rule in RULES}, **NEURAL_FALLBACK}
# The extra threshold of each rule that has one (column of the grid, values).
RULE_THRESHOLDS = {"P2": ("tau_n", TAU_N_GRID), "P4": ("kappa", KAPPA_GRID), "P5": ("tau_c", TAU_C_GRID),
                   "P6": ("delta", DELTA_GRID)}

GRID_COLUMNS = ["cell", "rule", "tau", "tau_n", "kappa", "tau_c", "delta"]
THRESHOLD_COLUMNS = ("tau_n", "kappa", "tau_c", "delta")
MEAN_COLUMNS = ("n_flashes", "correct", "neural_correct", "lm_driven_error", "lm_driven_error_capped",
                "phantom_agreement", "phantom_agreement_capped", "prior_hastened", "reversal", "capped")
OUTCOME_COLUMNS = MEAN_COLUMNS + ("hastened_non_reversal", "ncf")
MATCHED_METRICS = ("accuracy", "itr_bits_per_min", "utility_bits_per_min", "lm_driven_errors_per_100",
                   "phantom_agreements_per_100", "prior_hastened_share", "mean_ncf_at_commit",
                   "cost_weighted_error_per_100_w1", "cost_weighted_error_per_100_w2",
                   "cost_weighted_error_per_100_w5", "lm_driven_errors_capped_per_100",
                   "phantom_agreements_capped_per_100")
NESTED_METRICS = ("accuracy", "mean_flashes", "mean_seconds") + MATCHED_METRICS[1:]
CONTEXTS = ("true", "permuted")
NESTED_SCOPES = ("true", "permuted", "true_choice_on_permuted")

_UNIFORM = np.full(N_SYMBOLS, 1.0 / N_SYMBOLS)
_LOG_UNIFORM = np.log(np.maximum(_UNIFORM, PROBABILITY_FLOOR))


def _log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


# ---------------------------------------------------------------- selections and grid


def static_keys(selections: pd.DataFrame) -> pd.Index:
    """(relative_path, trial_number) of every static-collection selection, in table order.

    Raises ValueError on a study x condition cell that is neither static nor dynamic.
    """
    strata = [collection_stratum(s, c) for s, c in zip(selections["study"], selections["condition"])]
    static = np.array([stratum == "static" for stratum in strata], dtype=bool)
    return pd.MultiIndex.from_frame(selections.loc[static, KEY_COLUMNS].reset_index(drop=True))


def rules_grid() -> pd.DataFrame:
    """The 390 rule-threshold cells, in a fixed order (cell = row number).

    Cells 0-129 are the 130 cells of design decision 6 (P0, P1, P1a, P2, P3, P4); cells 130-229 are the
    neural-fallback twins P2v, P3v and P4v on the same grids. Cells 230-309 are the neural-confidence
    floor P5 (tau_c) and the cap on the prior's pull P6 (delta), cells 310-389 their twins P5v and P6v.
    Within a rule, cells run over tau ascending and then its extra threshold ascending, so the first cell
    of a rule is its lowest threshold. A threshold column a rule does not read is NaN.
    """
    rows = []
    for rule in GRID_RULES:
        base = BASE_RULE[rule]
        for tau in TAU_GRID:
            blank = {"rule": rule, "tau": tau, **{column: np.nan for column in THRESHOLD_COLUMNS}}
            if base in RULE_THRESHOLDS:
                column, values = RULE_THRESHOLDS[base]
                rows += [{**blank, column: value} for value in values]
            else:
                rows.append(blank)
    grid = pd.DataFrame(rows)
    grid.insert(0, "cell", np.arange(len(grid)))
    return grid


def _with_threshold_columns(grid: pd.DataFrame) -> pd.DataFrame:
    """The grid with every threshold column; a grid written for the rules of cells 0-229 gets NaN tau_c and delta."""
    missing = [column for column in THRESHOLD_COLUMNS if column not in grid.columns]
    return grid.assign(**{column: np.nan for column in missing}) if missing else grid


class _GridSpec:
    """Positions and thresholds of each rule's cells, for the vectorised commit search."""

    def __init__(self, grid: pd.DataFrame):
        grid = _with_threshold_columns(grid)
        if list(grid["cell"]) != list(range(len(grid))):
            raise ValueError("grid cells must be numbered 0..n-1 in row order")
        unknown = set(grid["rule"]) - set(GRID_RULES)
        if unknown:
            raise ValueError(f"unknown rules in grid: {sorted(unknown)}")
        self.n_cells = len(grid)
        self.tau = grid["tau"].to_numpy(dtype=float)
        if np.isnan(self.tau).any():
            raise ValueError("tau must not be NaN")
        self.rule = np.array([BASE_RULE[rule] for rule in grid["rule"]], dtype=object)
        # Cells whose capped commit emits the neural argmax (the P2v to P6v twins).
        self.neural_fallback = grid["rule"].isin(list(NEURAL_FALLBACK)).to_numpy()
        self.is_p0 = self.rule == "P0"
        # Positions by commit condition: a twin shares its specified rule's condition.
        self.positions = {rule: np.flatnonzero(self.rule == rule) for rule in RULES}
        self.tau_n = grid["tau_n"].to_numpy(dtype=float)
        self.kappa = grid["kappa"].to_numpy(dtype=float)
        self.tau_c = grid["tau_c"].to_numpy(dtype=float)
        self.delta = grid["delta"].to_numpy(dtype=float)
        for rule, (column, _) in RULE_THRESHOLDS.items():
            if np.isnan(getattr(self, column)[self.positions[rule]]).any():
                raise ValueError(f"every {rule} cell needs {column}")
        self.prior_family = np.concatenate([self.positions[r] for r in ("P1", "P2", "P3", "P4", "P5", "P6")])
        self.mixture_family = self.positions["P1a"]


# ---------------------------------------------------------------- engine


def _softmax(log_values: np.ndarray) -> np.ndarray:
    """Normalise exp(log_values) along the last axis, in the order of operations of sequential._fuse_rows."""
    shifted = log_values - log_values.max(axis=-1, keepdims=True)
    weights = np.exp(shifted)
    return weights / weights.sum(axis=-1, keepdims=True)


def _ncf(fused: np.ndarray, neural: np.ndarray, prior: np.ndarray) -> np.ndarray:
    """NCF over the last axis, as sequential._ncf_rows: 1 for a uniform prior, NaN below the total floor.

    ``fused`` is (K, R, 36), ``neural`` (R, 36) and ``prior`` (K, 36).
    """
    f = np.maximum(fused, PROBABILITY_FLOOR)
    n = np.maximum(neural, PROBABILITY_FLOOR)[None]
    p = np.maximum(prior, PROBABILITY_FLOOR)[:, None, :]
    log_f = np.log2(f)
    neural_displacement = np.sum(f * (log_f - np.log2(p)), axis=-1)
    prior_displacement = np.sum(f * (log_f - np.log2(n)), axis=-1)
    total = neural_displacement + prior_displacement
    out = np.full(total.shape, np.nan)
    defined = total > _NCF_TOTAL_FLOOR
    out[defined] = neural_displacement[defined] / total[defined]
    uniform = np.all(np.abs(prior - 1.0 / N_SYMBOLS) <= _UNIFORM_TOLERANCE, axis=-1)
    out[uniform] = 1.0
    return out


def _check_priors(priors) -> np.ndarray:
    array = np.asarray(priors, dtype=float)
    if array.ndim != 2 or array.shape[1] != N_SYMBOLS or len(array) < 1:
        raise ValueError(f"priors must have shape (K >= 1, {N_SYMBOLS})")
    if not np.isfinite(array).all() or (array < 0).any():
        raise ValueError("priors must be finite and non-negative")
    if not np.isclose(array.sum(axis=1), 1.0, atol=_SUM_TOLERANCE).all():
        raise ValueError("every prior must sum to 1")
    return array


def _prepare_path(path, beta: float) -> np.ndarray:
    """The neural path a rule reads: the posterior itself at beta 1, else its beta-weighted version.

    At fusion exponent beta the neural evidence enters as n^beta, so the replay runs on
    n_beta = n^beta / sum(n^beta) (measures.fuse_rows with a uniform prior): P0 at that exponent
    stops on n_beta, and the fused posterior n_beta x prior equals log-linear fusion with exponent
    beta (up to the 1e-12 probability floor).
    """
    rows = _as_distribution_rows(path, "neural_path")
    if beta == 1.0:
        return rows
    if not beta > 0:
        raise ValueError(f"beta must be positive, got {beta}")
    return fuse_rows(rows, np.broadcast_to(_UNIFORM, rows.shape), beta)


def _commit_arrays(path: np.ndarray, priors: np.ndarray, spec: _GridSpec, min_flashes: int = 0) -> dict:
    """Every rule cell replayed on one selection under K priors at once: (K, n_cells) arrays.

    The same decisions as sequential.replay_selection (one call per prior and cell): the commit is
    the first eligible flash satisfying the cell's rule, else the last flash (capped); argmax ties go
    to the lowest index; prior_hastened is never set for P0 or a capped commit.
    """
    if min_flashes < 0:
        raise ValueError(f"min_flashes must be non-negative, got {min_flashes}")
    n_priors = priors.shape[0]
    n_total = path.shape[0]
    start = max(1, int(min_flashes)) - 1
    exhausted = start > n_total - 1
    first = n_total - 1 if exhausted else start
    rows = path[first:]
    n_rows = rows.shape[0]
    log_rows = np.log(np.maximum(rows, PROBABILITY_FLOOR))
    n_max = rows.max(axis=1)
    n_arg = rows.argmax(axis=1)
    tau = spec.tau
    satisfied = np.zeros((n_priors, spec.n_cells, n_rows), dtype=bool)
    emitted = np.empty((n_priors, spec.n_cells), dtype=np.int64)
    fused_top = np.empty((n_priors, spec.n_cells))
    ncf = np.empty((n_priors, spec.n_cells))

    p0 = spec.positions["P0"]
    if p0.size:
        satisfied[:, p0, :] = (n_max[None, :] >= tau[p0][:, None])[None]

    family = {}
    if spec.prior_family.size:
        fused = _softmax(log_rows[None] + np.log(np.maximum(priors, PROBABILITY_FLOOR))[:, None, :])
        f_max, f_arg = fused.max(axis=-1), fused.argmax(axis=-1)
        f_ncf = _ncf(fused, rows, priors)
        family["prior"] = (f_max, f_arg, f_ncf)
        base = f_max[:, None, :]
        for rule in ("P1", "P2", "P3", "P4", "P5", "P6"):
            positions = spec.positions[rule]
            if not positions.size:
                continue
            condition = base >= tau[positions][None, :, None]
            if rule == "P2":
                support = rows[np.arange(n_rows)[None, :], f_arg]
                condition &= support[:, None, :] >= spec.tau_n[positions][None, :, None]
            elif rule == "P3":
                condition &= (f_arg == n_arg[None, :])[:, None, :]
            elif rule == "P4":
                condition &= f_ncf[:, None, :] >= spec.kappa[positions][None, :, None]
            elif rule == "P5":
                condition &= n_max[None, None, :] >= spec.tau_c[positions][None, :, None]
            elif rule == "P6":
                # D(f||n) against the path the rule reads: the neural term as it enters the fusion.
                pull = _prior_pull_rows(fused, rows[None])
                condition &= pull[:, None, :] <= spec.delta[positions][None, :, None]
            satisfied[:, positions, :] = condition
    if spec.mixture_family.size:
        mixture = P1A_PRIOR_WEIGHT * priors + (1.0 - P1A_PRIOR_WEIGHT) / N_SYMBOLS
        fused = _softmax(log_rows[None] + np.log(np.maximum(mixture, PROBABILITY_FLOOR))[:, None, :])
        a_max, a_arg = fused.max(axis=-1), fused.argmax(axis=-1)
        family["mixture"] = (a_max, a_arg, _ncf(fused, rows, mixture))
        positions = spec.mixture_family
        satisfied[:, positions, :] = a_max[:, None, :] >= tau[positions][None, :, None]
    if exhausted:
        satisfied[:] = False

    reached = satisfied.any(axis=-1)
    index = np.where(reached, satisfied.argmax(axis=-1), n_rows - 1)
    capped = ~reached
    neural_argmax = n_arg[index]
    neural_top = n_max[index]
    if p0.size:
        f0_max = _softmax(log_rows + _LOG_UNIFORM).max(axis=-1)
        emitted[:, p0] = n_arg[index[:, p0]]
        fused_top[:, p0] = f0_max[index[:, p0]]
        ncf[:, p0] = 1.0
    for name, positions in (("prior", spec.prior_family), ("mixture", spec.mixture_family)):
        if not positions.size:
            continue
        top, arg, fraction = family[name]
        at = index[:, positions]
        emitted[:, positions] = np.take_along_axis(arg, at, axis=1)
        fused_top[:, positions] = np.take_along_axis(top, at, axis=1)
        ncf[:, positions] = np.take_along_axis(fraction, at, axis=1)
    # Neural fallback: a capped twin emits the neural argmax at its last flash; nothing else changes.
    emitted = np.where(capped & spec.neural_fallback[None, :], neural_argmax, emitted)
    hastened = (~capped & ~spec.is_p0[None, :] & (fused_top >= tau[None, :]) & (neural_top < tau[None, :]))
    return {
        "n_flashes": first + index + 1,
        "emitted": emitted,
        "neural_argmax": neural_argmax,
        "neural_top_p": neural_top,
        "fused_top_p": fused_top,
        "ncf": ncf,
        "prior_hastened": hastened,
        "reversal": emitted != neural_argmax,
        "capped": capped,
    }


def _outcomes(commits: dict, target: int) -> dict[str, np.ndarray]:
    """Per-commit outcomes (float arrays) from _commit_arrays and the intended symbol."""
    correct = commits["emitted"] == target
    neural_correct = commits["neural_argmax"] == target
    return {
        "n_flashes": commits["n_flashes"].astype(float),
        "correct": correct.astype(float),
        "neural_correct": neural_correct.astype(float),
        "lm_driven_error": (~correct & neural_correct).astype(float),
        "lm_driven_error_capped": (~correct & neural_correct & commits["capped"]).astype(float),
        "phantom_agreement": (correct & ~neural_correct).astype(float),
        "phantom_agreement_capped": (correct & ~neural_correct & commits["capped"]).astype(float),
        "prior_hastened": commits["prior_hastened"].astype(float),
        "hastened_non_reversal": (commits["prior_hastened"] & ~commits["reversal"]).astype(float),
        "reversal": commits["reversal"].astype(float),
        "capped": commits["capped"].astype(float),
        "ncf": commits["ncf"].astype(float),
    }


def _check_targets(targets, n: int) -> np.ndarray:
    array = np.asarray(targets)
    if array.shape != (n,):
        raise ValueError("targets must have one symbol index per path")
    as_int = array.astype(int)
    if not np.array_equal(as_int, array) or (as_int < 0).any() or (as_int >= N_SYMBOLS).any():
        raise ValueError(f"targets must be symbol indices in [0, {N_SYMBOLS})")
    return as_int


def run_grid(paths, priors, groups, targets, rules_grid: pd.DataFrame, *, min_flashes: int = 0,
             beta: float = 1.0) -> pd.DataFrame:
    """One row per selection x rule cell: the commit and its outcomes under one prior per selection.

    ``paths`` are the (n_flashes, 36) neural posteriors after each flash, ``priors`` one 36-symbol
    prior per selection, ``groups`` the participant of each selection (column CLUSTER) and
    ``targets`` the intended symbol indices. Outcome columns are 0/1 integers except n_flashes and
    the probabilities: correct (emitted symbol is the target), neural_correct (neural argmax at the
    commit flash is the target), lm_driven_error (wrong emission while the neural argmax at the
    commit flash is right), phantom_agreement (right emission while that neural argmax is wrong),
    lm_driven_error_capped (an LM-driven error at a capped commit), prior_hastened,
    hastened_non_reversal (prior-hastened and the emission is the neural argmax), reversal and capped
    (no flash satisfied the rule; committed at the last flash with the fused argmax, but with the neural
    argmax under P0 and under the neural-fallback rules P2v to P6v).
    """
    rules_grid = _with_threshold_columns(rules_grid)
    spec = _GridSpec(rules_grid)
    prior_rows = _check_priors(priors)
    group_array = np.asarray(groups)
    if not len(paths) == len(prior_rows) == len(group_array):
        raise ValueError("paths, priors and groups must have the same length")
    target_array = _check_targets(targets, len(paths))
    blocks = []
    for i, path in enumerate(paths):
        commits = _commit_arrays(_prepare_path(path, beta), prior_rows[i:i + 1], spec, min_flashes)
        outcomes = _outcomes(commits, int(target_array[i]))
        block = {
            "selection": np.full(spec.n_cells, i),
            CLUSTER: np.full(spec.n_cells, group_array[i], dtype=object),
            "cell": np.arange(spec.n_cells),
            "n_flashes": commits["n_flashes"][0],
            "emitted": commits["emitted"][0],
            "neural_argmax": commits["neural_argmax"][0],
            "neural_top_p": commits["neural_top_p"][0],
            "fused_top_p": commits["fused_top_p"][0],
        }
        for column in OUTCOME_COLUMNS:
            if column in ("n_flashes",):
                continue
            values = outcomes[column][0]
            block[column] = values if column == "ncf" else values.astype(int)
        blocks.append(pd.DataFrame(block))
    cells = pd.concat(blocks, ignore_index=True)
    return cells.merge(rules_grid[GRID_COLUMNS], on="cell", how="left", validate="many_to_one")


def replay_contexts(paths, prior_stacks, targets, rules_grid: pd.DataFrame, *, min_flashes: int = 0,
                    beta: float = 1.0):
    """Outcomes of every selection x cell under its true context and averaged over permuted contexts.

    ``prior_stacks`` is (n_selections, K, 36): index 0 the true-context prior, 1..K-1 the permuted
    draws. Returns ``(true, permuted)``, each a dict of (n_selections, n_cells) float arrays (the
    OUTCOME_COLUMNS); ``permuted`` averages the K-1 draws of each selection (NCF over the draws where it
    is defined) and is None when K is 1. Nothing per draw is kept.
    """
    spec = _GridSpec(rules_grid)
    stacks = np.asarray(prior_stacks, dtype=float)
    if stacks.ndim != 3 or stacks.shape[0] != len(paths) or stacks.shape[2] != N_SYMBOLS:
        raise ValueError("prior_stacks must be (n_selections, K, 36)")
    target_array = _check_targets(targets, len(paths))
    n_draws = stacks.shape[1] - 1
    shape = (len(paths), spec.n_cells)
    true = {column: np.empty(shape) for column in OUTCOME_COLUMNS}
    permuted = {column: np.empty(shape) for column in OUTCOME_COLUMNS} if n_draws else None
    for i, path in enumerate(paths):
        commits = _commit_arrays(_prepare_path(path, beta), _check_priors(stacks[i]), spec, min_flashes)
        outcomes = _outcomes(commits, int(target_array[i]))
        for column, values in outcomes.items():
            true[column][i] = values[0]
            if permuted is not None:
                if column == "ncf":
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", RuntimeWarning)
                        permuted[column][i] = np.nanmean(values[1:], axis=0)
                else:
                    permuted[column][i] = values[1:].mean(axis=0)
    return true, permuted


def cells_frame(outcomes: dict, groups, rules_grid: pd.DataFrame) -> pd.DataFrame:
    """The long selection x cell frame of replay_contexts arrays (the run_grid layout)."""
    n_selections, n_cells = outcomes["correct"].shape
    if n_cells != len(rules_grid):
        raise ValueError("outcome arrays and grid disagree on the number of cells")
    rules_grid = _with_threshold_columns(rules_grid)
    frame = pd.DataFrame({
        "selection": np.repeat(np.arange(n_selections), n_cells),
        CLUSTER: np.repeat(np.asarray(groups, dtype=object), n_cells),
        "cell": np.tile(np.arange(n_cells), n_selections),
    })
    for column in OUTCOME_COLUMNS:
        frame[column] = outcomes[column].ravel()
    grid = rules_grid[GRID_COLUMNS].set_index("cell")
    for column in GRID_COLUMNS[1:]:
        frame[column] = grid[column].to_numpy()[frame["cell"].to_numpy()]
    return frame


# ---------------------------------------------------------------- aggregation


def itr_vector(accuracy, seconds) -> np.ndarray:
    """sequential.wolpaw_itr_bits_per_min (N = 36) on arrays."""
    p, s = _throughput_arguments(accuracy, seconds)
    bits = np.zeros_like(p)
    above = p > 1.0 / N_SYMBOLS
    q = p[above]
    values = np.log2(N_SYMBOLS) + q * np.log2(q)
    inner = q < 1.0
    values[inner] += (1.0 - q[inner]) * np.log2((1.0 - q[inner]) / (N_SYMBOLS - 1))
    bits[above] = values
    return bits * 60.0 / s


def utility_vector(accuracy, seconds) -> np.ndarray:
    """sequential.bci_utility_bits_per_min (N = 36) on arrays."""
    p, s = _throughput_arguments(accuracy, seconds)
    return np.where(p > 0.5, (2.0 * p - 1.0) * np.log2(N_SYMBOLS - 1), 0.0) * 60.0 / s


def _throughput_arguments(accuracy, seconds) -> tuple[np.ndarray, np.ndarray]:
    p = np.array(accuracy, dtype=float, ndmin=1)
    s = np.array(seconds, dtype=float, ndmin=1)
    if p.shape != s.shape:
        raise ValueError("accuracy and seconds must have the same shape")
    if not np.isfinite(p).all() or (p < -1e-12).any() or (p > 1.0 + 1e-12).any():
        raise ValueError("accuracy must lie in [0, 1]")
    if not np.isfinite(s).all() or (s <= 0).any():
        raise ValueError("seconds must be positive")
    return np.clip(p, 0.0, 1.0), s


def _nanmean_columns(values: np.ndarray) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(values, axis=0)


def participant_table(cells: pd.DataFrame) -> pd.DataFrame:
    """One row per participant x cell: means of the outcomes, counts, NCF and the hastened ratio.

    Missing is not zero: a missing outcome raises (NCF alone may be undefined and is averaged where
    defined, its missing count kept). ``non_reversal_share`` is the participant's non-reversal
    hastened commits over its hastened commits, NaN when it has none.
    """
    required = [CLUSTER, "cell", *OUTCOME_COLUMNS]
    missing = [column for column in required if column not in cells]
    if missing:
        raise ValueError(f"cells lacks columns {missing}")
    for column in MEAN_COLUMNS + ("hastened_non_reversal",):
        if cells[column].isna().any():
            raise ValueError(f"{column} has missing values; missing is not zero")
    keys = [cells[CLUSTER], cells["cell"]]
    grouped = cells.groupby(keys, sort=True)
    table = grouped[list(MEAN_COLUMNS)].mean()
    table["n_selections"] = grouped.size()
    table["ncf"] = grouped["ncf"].mean()
    table["n_ncf_missing"] = cells["ncf"].isna().groupby(keys, sort=True).sum()
    hastened = grouped["prior_hastened"].sum()
    table["hastened_sum"] = hastened
    table["non_reversal_share"] = (grouped["hastened_non_reversal"].sum() / hastened).where(hastened > 0)
    table.index.names = [CLUSTER, "cell"]
    return table.reset_index()


_ARRAY_MEASURES = MEAN_COLUMNS + ("ncf", "non_reversal_share", "n_selections", "n_ncf_missing", "hastened_sum")


def participant_arrays(table: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """(participants, cells, {measure: (n_participants, n_cells)}) from participant_table."""
    participants = np.array(sorted(table[CLUSTER].unique(), key=str), dtype=object)
    cell_ids = np.sort(table["cell"].unique())
    arrays = {}
    for measure in _ARRAY_MEASURES:
        wide = table.pivot(index=CLUSTER, columns="cell", values=measure).reindex(index=participants,
                                                                                  columns=cell_ids)
        arrays[measure] = wide.to_numpy(dtype=float)
    if np.isnan(arrays["n_selections"]).any():
        raise ValueError("every participant must have every cell")
    return participants, cell_ids, arrays


def cell_metrics(arrays: dict[str, np.ndarray], rows=None) -> dict[str, np.ndarray]:
    """Participant-weighted metrics of every cell from participant arrays (optionally resampled rows)."""

    def pick(measure: str) -> np.ndarray:
        values = arrays[measure]
        return values if rows is None else values[rows]

    accuracy = pick("correct").mean(axis=0)
    flashes = pick("n_flashes").mean(axis=0)
    # Pause between selections: 3.5 s, or each participant's study pause in the pause sensitivity.
    pause = pick("pause_seconds").mean(axis=0) if "pause_seconds" in arrays else PAUSE_SECONDS
    seconds = flashes * SECONDS_PER_FLASH + pause
    lm_driven = pick("lm_driven_error").mean(axis=0)
    shares = pick("non_reversal_share")
    out = {
        "accuracy": accuracy,
        "neural_accuracy_at_commit": pick("neural_correct").mean(axis=0),
        "mean_flashes": flashes,
        "mean_seconds": seconds,
        "itr_bits_per_min": itr_vector(accuracy, seconds),
        "utility_bits_per_min": utility_vector(accuracy, seconds),
        "lm_driven_errors_per_100": 100.0 * lm_driven,
        "lm_driven_errors_capped_per_100": 100.0 * pick("lm_driven_error_capped").mean(axis=0),
        "phantom_agreements_per_100": 100.0 * pick("phantom_agreement").mean(axis=0),
        "phantom_agreements_capped_per_100": 100.0 * pick("phantom_agreement_capped").mean(axis=0),
        "prior_hastened_share": pick("prior_hastened").mean(axis=0),
        "non_reversal_share_among_hastened": _nanmean_columns(shares),
        "n_participants_with_hastened": np.isfinite(shares).sum(axis=0).astype(float),
        "mean_ncf_at_commit": _nanmean_columns(pick("ncf")),
        "reversal_share": pick("reversal").mean(axis=0),
        "capped_share": pick("capped").mean(axis=0),
    }
    for weight in COST_WEIGHTS:
        out[f"cost_weighted_error_per_100_w{weight}"] = 100.0 * ((1.0 - accuracy) + (weight - 1) * lm_driven)
    return out


def _grid_of(cells: pd.DataFrame) -> pd.DataFrame:
    columns = [column for column in GRID_COLUMNS if column in cells.columns]
    grid = _with_threshold_columns(cells[columns].drop_duplicates().sort_values("cell").reset_index(drop=True))
    grid = grid[GRID_COLUMNS]
    if grid["cell"].duplicated().any():
        raise ValueError("a cell carries two rule definitions")
    return grid


def with_pauses(arrays: dict, participants, pauses: dict | None) -> dict:
    """Add each participant's pause (seconds) as a participant x cell array; no change when pauses is None."""
    if pauses is None:
        return arrays
    values = np.array([float(pauses[p]) for p in participants])
    n_cells = arrays["correct"].shape[1]
    return {**arrays, "pause_seconds": np.repeat(values[:, None], n_cells, axis=1)}


def aggregate(cells: pd.DataFrame, pauses: dict | None = None) -> pd.DataFrame:
    """One row per cell: participant-weighted accuracy, speed, throughput and source measures.

    Every selection of every participant is in every cell's denominator, a capped commit included
    (committed at its last recorded flash). mean_seconds = mean_flashes x 0.25 + 3.5; ITR and
    BCI-Utility (N = 36) come from the cell's participant-weighted accuracy and mean seconds.
    cost_weighted_error_per_100_w{w} counts an LM-driven error w times and any other error once.
    """
    table = participant_table(cells)
    participants, cell_ids, arrays = participant_arrays(table)
    arrays = with_pauses(arrays, participants, pauses)
    metrics = cell_metrics(arrays)
    frame = _grid_of(cells).set_index("cell").loc[cell_ids].reset_index()
    frame["n_selections"] = arrays["n_selections"].sum(axis=0).astype(int)
    frame["n_participants"] = len(participants)
    frame["capped_selections"] = (arrays["capped"] * arrays["n_selections"]).sum(axis=0)
    frame["n_ncf_missing"] = arrays["n_ncf_missing"].sum(axis=0).astype(int)
    for name, values in metrics.items():
        frame[name] = values
    frame["n_participants_with_hastened"] = frame["n_participants_with_hastened"].astype(int)
    return frame


# ---------------------------------------------------------------- matched speed


def _bracket(x: np.ndarray, target: float):
    """(low, high, weight) to read a curve at mean flashes ``target``, or None outside its range.

    ``x`` must be non-decreasing (a stopping rule's mean flashes over increasing thresholds). On a
    flat stretch the first point reaching the target is read.
    """
    if not np.isfinite(x).all():
        raise ValueError("mean flashes must be finite")
    if (np.diff(x) < 0).any():
        raise ValueError("mean flashes must not decrease as the threshold rises")
    if target < x[0] or target > x[-1]:
        return None
    high = int(np.searchsorted(x, target, side="left"))
    if x[high] == target:
        return high, high, 0.0
    low = high - 1
    return low, high, float((target - x[low]) / (x[high] - x[low]))


def _read(values: np.ndarray, bracket) -> np.ndarray:
    """Interpolate the last axis of ``values`` at a bracket (NaN when there is none)."""
    if bracket is None:
        return np.full(values.shape[:-1], np.nan)
    low, high, weight = bracket
    if low == high:
        return values[..., high]
    return values[..., low] + weight * (values[..., high] - values[..., low])


def _throughput_at_target(values: np.ndarray, names, target: float, pause: float) -> np.ndarray:
    """Replace interpolated ITR and BCI-Utility by their values at the interpolated accuracy and the target's seconds."""
    names = list(names)
    if "accuracy" not in names:
        return values
    accuracy = values[names.index("accuracy")]
    if not np.isfinite(accuracy):
        return values
    out = np.array(values, dtype=float, copy=True)
    seconds = target * SECONDS_PER_FLASH + pause
    if "itr_bits_per_min" in names:
        out[names.index("itr_bits_per_min")] = itr_vector(accuracy, seconds)[0]
    if "utility_bits_per_min" in names:
        out[names.index("utility_bits_per_min")] = utility_vector(accuracy, seconds)[0]
    return out


def interpolate_at_flashes(curve: pd.DataFrame, targets, metrics=None, pause: float = PAUSE_SECONDS) -> dict:
    """A stopping rule's metrics at fixed mean flashes, by linear interpolation along its thresholds.

    ``curve`` has one row per threshold with ``tau``, ``mean_flashes`` and metric columns. Returns
    ``{target: {metric: value} or None}``; None when the target lies outside the curve's range of
    mean flashes (no extrapolation). On a flat stretch (several thresholds at the same mean flashes)
    the lowest threshold reaching the target is read. ITR and BCI-Utility are not interpolated: they
    are computed from the interpolated accuracy and the target's seconds (target x 0.25 + ``pause``).
    Raises ValueError when mean flashes decrease as tau rises.
    """
    ordered = curve.sort_values("tau", kind="mergesort")
    if metrics is None:
        excluded = {"cell", "tau", *THRESHOLD_COLUMNS, "mean_flashes", "n_selections", "n_participants"}
        metrics = [c for c in ordered.columns if c not in excluded and pd.api.types.is_numeric_dtype(ordered[c])]
    x = ordered["mean_flashes"].to_numpy(dtype=float)
    values = ordered[list(metrics)].to_numpy(dtype=float).T
    out = {}
    for target in targets:
        bracket = _bracket(x, float(target))
        if bracket is None:
            out[target] = None
            continue
        read = _throughput_at_target(_read(values, bracket), metrics, float(target), pause)
        out[target] = {metric: (None if np.isnan(v) else float(v)) for metric, v in zip(metrics, read)}
    return out


def curve_positions(grid: pd.DataFrame) -> dict[str, np.ndarray]:
    """Cell positions (in grid order) of every curve, sorted by tau.

    A rule with an extra threshold has one curve per value of it: P2 and P2v per tau_n, P4 and P4v per
    kappa, P5 and P5v per tau_c, P6 and P6v per delta (named like P2_tau_n_0.3 or P6v_delta_0.25).
    """
    curves = {}
    for rule in GRID_RULES:
        block = grid[grid["rule"] == rule]
        if not len(block):
            continue
        if BASE_RULE[rule] in RULE_THRESHOLDS:
            column = RULE_THRESHOLDS[BASE_RULE[rule]][0]
            for value in sorted(block[column].unique()):
                sub = block[block[column] == value].sort_values("tau")
                curves[f"{rule}_{column}_{value:g}"] = sub.index.to_numpy()
        else:
            curves[rule] = block.sort_values("tau").index.to_numpy()
    return curves


def fallback_twin(curve: str) -> str:
    """The specified curve a neural-fallback curve is the twin of (P3v -> P3, P2v_tau_n_0.3 -> P2_tau_n_0.3)."""
    rule, _, rest = curve.partition("_")
    if rule not in NEURAL_FALLBACK:
        raise ValueError(f"{curve} is not a neural-fallback curve")
    return NEURAL_FALLBACK[rule] + (f"_{rest}" if rest else "")


def matched_contrasts(curves) -> list[tuple[str, str]]:
    """Every source-aware or mixture curve minus P1, P1 minus P0, and each neural-fallback curve minus its twin."""
    pairs = [(name, "P1") for name in curves if name not in ("P0", "P1")]
    twins = [(name, fallback_twin(name)) for name in curves if name.partition("_")[0] in NEURAL_FALLBACK]
    return pairs + [("P1", "P0")] + twins


def target_reach(low: float, high: float, target: float) -> str:
    """Whether a curve spanning mean flashes [low, high] over its thresholds reaches a target speed."""
    if target < low:
        return "not reached: below the fastest mean flashes of the curve"
    if target > high:
        return "not reached: above the slowest mean flashes of the curve"
    return "reached"


def p3v_reversals(cells: pd.DataFrame) -> float:
    """Sum of reversals over P3v rows: 0 by construction (its emission is always the neural argmax)."""
    return float(cells.loc[cells["rule"] == "P3v", "reversal"].sum())


# ---------------------------------------------------------------- nested selection


def _fold_assignment(labels, n_folds: int, seed: int) -> np.ndarray:
    """Fold of every row: participants (labels) are shuffled with ``seed`` and dealt round robin.

    Copies of one participant (a bootstrap draw) share its label and therefore its fold.
    """
    unique = sorted(set(labels), key=str)
    if len(unique) < n_folds:
        raise ValueError(f"{len(unique)} participants is fewer than n_folds={n_folds}")
    order = np.random.default_rng(seed).permutation(len(unique))
    fold_of = {unique[j]: position % n_folds for position, j in enumerate(order)}
    return np.array([fold_of[label] for label in labels], dtype=int)


def rule_candidates(grid: pd.DataFrame) -> dict[str, np.ndarray]:
    """Cell positions of every rule in grid order (tau, then the rule's extra threshold)."""
    return {rule: np.flatnonzero(grid["rule"].to_numpy() == rule) for rule in GRID_RULES
            if (grid["rule"] == rule).any()}


def _nested_core(select: dict, evaluate: dict, labels, candidates: dict, n_folds: int, seed: int):
    """Choose each rule's cell on the training folds by BCI-Utility; read the held-out rows there.

    ``select`` and ``evaluate`` are participant arrays (rows aligned with ``labels``); the choice
    reads only rows of other folds, the evaluation only the held-out rows. Ties go to the first
    candidate (lowest tau, then the lowest extra threshold). Returns (chosen cell per rule and row,
    per-fold records, metrics per rule pooled over all held-out rows).
    """
    fold = _fold_assignment(labels, n_folds, seed)
    n_rows = len(fold)
    row_index = np.arange(n_rows)
    chosen, records, metrics = {}, {}, {}
    for rule, candidate in candidates.items():
        accuracy = select["correct"][:, candidate]
        flashes = select["n_flashes"][:, candidate]
        pauses = select["pause_seconds"][:, candidate] if "pause_seconds" in select else None
        pick = np.full(n_rows, -1, dtype=int)
        rule_records = []
        for k in range(n_folds):
            held = fold == k
            if not held.any():
                continue
            train = ~held
            if not train.any():
                raise ValueError("a fold has no training participants")
            train_accuracy = accuracy[train].mean(axis=0)
            train_flashes = flashes[train].mean(axis=0)
            train_pause = pauses[train].mean(axis=0) if pauses is not None else PAUSE_SECONDS
            utility = utility_vector(train_accuracy, train_flashes * SECONDS_PER_FLASH + train_pause)
            best = int(np.argmax(utility))
            pick[held] = candidate[best]
            rule_records.append({"fold": k, "position": int(candidate[best]),
                                 "training_utility": float(utility[best]),
                                 "training_accuracy": float(train_accuracy[best]),
                                 "training_mean_flashes": float(train_flashes[best]),
                                 "held_out": np.flatnonzero(held), "training": np.flatnonzero(train)})
        at_choice = {measure: values[row_index, pick][:, None] for measure, values in evaluate.items()}
        values = cell_metrics(at_choice)
        chosen[rule] = pick
        records[rule] = rule_records
        metrics[rule] = {name: float(value[0]) for name, value in values.items()}
    return chosen, records, metrics


def nested_selection(cells: pd.DataFrame, groups, n_folds: int = N_FOLDS, seed: int = NESTED_SEED) -> pd.DataFrame:
    """Participant-grouped choice of every rule's parameters, held-out evaluation, one row per rule x fold.

    ``cells`` is a selection (or participant) x cell frame with the run_grid columns; ``groups`` gives,
    row by row, the participant that decides the fold (in a bootstrap replicate the original
    participant of a relabelled copy, so copies share a fold). For each rule and fold the cell with
    the highest BCI-Utility over the other folds' participants (participant-weighted accuracy and
    mean seconds) is chosen; the held-out participants are then read at that cell. The held-out
    fold's own outcomes never enter its choice.
    """
    group_array = np.asarray(groups)
    if len(group_array) != len(cells):
        raise ValueError("groups must give one label per row of cells")
    mapping = pd.DataFrame({CLUSTER: cells[CLUSTER].to_numpy(), "group": group_array}).drop_duplicates()
    if mapping[CLUSTER].duplicated().any():
        raise ValueError("a participant maps to more than one group")
    group_of = dict(zip(mapping[CLUSTER], mapping["group"]))
    participants, cell_ids, arrays = participant_arrays(participant_table(cells))
    grid = _grid_of(cells).set_index("cell").loc[cell_ids].reset_index()
    labels = [group_of[p] for p in participants]
    _, records, _ = _nested_core(arrays, arrays, labels, rule_candidates(grid), n_folds, seed)
    rows = []
    for rule, rule_records in records.items():
        for record in rule_records:
            cell = grid.iloc[record["position"]]
            held = record["held_out"]
            fold_metrics = cell_metrics({m: arrays[m][held][:, [record["position"]]] for m in _ARRAY_MEASURES})
            rows.append({
                "rule": rule, "fold": record["fold"], "cell": int(cell["cell"]), "tau": float(cell["tau"]),
                **{column: float(cell[column]) for column in THRESHOLD_COLUMNS},
                "training_utility": record["training_utility"],
                "training_accuracy": record["training_accuracy"],
                "training_mean_flashes": record["training_mean_flashes"],
                "n_training": int(len(record["training"])), "n_held_out": int(len(held)),
                "held_out": [str(participants[i]) for i in held],
                "training": [str(participants[i]) for i in record["training"]],
                "held_out_accuracy": float(fold_metrics["accuracy"][0]),
                "held_out_mean_flashes": float(fold_metrics["mean_flashes"][0]),
                "held_out_utility_bits_per_min": float(fold_metrics["utility_bits_per_min"][0]),
            })
    return pd.DataFrame(rows)


NESTED_CONTRASTS = (("P1a", "P1"), ("P2", "P1"), ("P3", "P1"), ("P4", "P1"), ("P1", "P0"),
                    ("P2v", "P1"), ("P3v", "P1"), ("P4v", "P1"), ("P2v", "P2"), ("P3v", "P3"), ("P4v", "P4"))


# ---------------------------------------------------------------- bootstrap


def bootstrap_vector(participants, statistic, names, n_replicates: int = N_BOOTSTRAP, seed: int = SEED) -> dict:
    """Intervals of many statistics from one participant-cluster bootstrap (run_stats.cluster_bootstrap).

    ``statistic(rows)`` returns a vector aligned with ``names`` from the participant rows drawn (a
    participant drawn twice appears twice, as the relabelled clusters of cluster_bootstrap). Every
    statistic sees the same replicates, so a difference between two of them is a paired contrast.
    A point estimate that is undefined (NaN) is reported with no interval.
    """
    frame = pd.DataFrame({CLUSTER: np.asarray(participants, dtype=object), "row": np.arange(len(participants))})
    collected: list[np.ndarray] = []

    def collect(resampled: pd.DataFrame) -> float:
        collected.append(np.asarray(statistic(resampled["row"].to_numpy()), dtype=float))
        return 0.0

    cluster_bootstrap(frame, collect, n_replicates=n_replicates, seed=seed)
    if len(collected) != n_replicates + 1:
        raise RuntimeError("cluster_bootstrap did not call the statistic once per replicate plus once")
    point = collected[-1]
    draws = np.vstack(collected[:-1])
    if point.shape != (len(names),) or draws.shape[1] != len(names):
        raise ValueError("the statistic must return one value per name")
    out = {}
    for j, name in enumerate(names):
        finite = draws[:, j][np.isfinite(draws[:, j])]
        if not np.isfinite(point[j]) or not finite.size:
            out[name] = {"estimate": None if not np.isfinite(point[j]) else float(point[j]),
                         "ci_low": None, "ci_high": None, "bootstrap_replicates": int(finite.size),
                         "replicates_used": int(finite.size)}
            continue
        out[name] = {"estimate": float(point[j]), "ci_low": float(np.percentile(finite, 2.5)),
                     "ci_high": float(np.percentile(finite, 97.5)), "bootstrap_replicates": int(finite.size),
                     "replicates_used": int(finite.size)}
    return out


def _matched_block(metrics: dict, curves: dict, pause: float = PAUSE_SECONDS) -> np.ndarray:
    """(n_curves, n_targets, n_metrics) values of every curve at the matched mean flashes.

    The same reading as interpolate_at_flashes: linear along tau, ITR and BCI-Utility from the
    interpolated accuracy and the target's seconds (target x 0.25 + ``pause``), NaN when not reached.
    """
    stacked = np.vstack([metrics[m] for m in MATCHED_METRICS])
    x = metrics["mean_flashes"]
    out = np.empty((len(curves), len(MATCHED_FLASHES), len(MATCHED_METRICS)))
    for c, positions in enumerate(curves.values()):
        for t, target in enumerate(MATCHED_FLASHES):
            read = _read(stacked[:, positions], _bracket(x[positions], float(target)))
            out[c, t] = _throughput_at_target(read, MATCHED_METRICS, float(target), pause)
    return out


def mark_reliable(tree, n_replicates: int):
    """Add ``reliable`` to every interval of a nested dict: a defined estimate from at least 95% of replicates."""
    needed = math.ceil(RELIABLE_SHARE * n_replicates)
    if isinstance(tree, dict):
        if "estimate" in tree and "replicates_used" in tree:
            tree["reliable"] = bool(tree["estimate"] is not None and tree["replicates_used"] >= needed)
        else:
            for value in tree.values():
                mark_reliable(value, n_replicates)
    return tree


class ConfigStatistic:
    """Matched-speed and nested statistics of one decoder variant x prior, both contexts, as a vector."""

    def __init__(self, participants, arrays: dict[str, dict], grid: pd.DataFrame):
        self.participants = np.asarray(participants, dtype=object)
        self.arrays = arrays
        self.curves = curve_positions(grid)
        self.contrasts = matched_contrasts(self.curves)
        self.candidates = rule_candidates(grid)
        self.curve_index = {name: i for i, name in enumerate(self.curves)}
        self.names = self._names()

    def _names(self) -> list[str]:
        names = []
        for context in CONTEXTS:
            for curve in self.curves:
                names += [f"matched|{context}|{curve}|{t}|{m}" for t in MATCHED_FLASHES for m in MATCHED_METRICS]
            for a, b in self.contrasts:
                names += [f"matched|{context}|{a}-{b}|{t}|{m}" for t in MATCHED_FLASHES for m in MATCHED_METRICS]
        for curve in self.curves:
            names += [f"matched|permuted-true|{curve}|{t}|{m}" for t in MATCHED_FLASHES for m in MATCHED_METRICS]
        for scope in NESTED_SCOPES:
            for rule in self.candidates:
                names += [f"nested|{scope}|{rule}|{m}" for m in NESTED_METRICS]
            for a, b in NESTED_CONTRASTS:
                if a in self.candidates and b in self.candidates:
                    names += [f"nested|{scope}|{a}-{b}|{m}" for m in NESTED_METRICS]
        return names

    def __call__(self, rows: np.ndarray) -> np.ndarray:
        parts = []
        blocks = {}
        for context in CONTEXTS:
            arrays = self.arrays[context]
            pause = float(arrays["pause_seconds"][rows, 0].mean()) if "pause_seconds" in arrays else PAUSE_SECONDS
            block = _matched_block(cell_metrics(arrays, rows), self.curves, pause)
            blocks[context] = block
            parts.append(block.ravel())
            for a, b in self.contrasts:
                parts.append((block[self.curve_index[a]] - block[self.curve_index[b]]).ravel())
        parts.append((blocks["permuted"] - blocks["true"]).ravel())
        labels = self.participants[rows]
        if len(set(labels)) < N_FOLDS:
            # A replicate with fewer distinct participants than folds has no nested estimate; it is
            # left out of the nested intervals (counted in bootstrap_replicates).
            n_nested = sum(1 for name in self.names if name.startswith("nested|"))
            parts.append(np.full(n_nested, np.nan))
            return np.concatenate(parts)
        for scope in NESTED_SCOPES:
            select = self.arrays["true" if scope != "permuted" else "permuted"]
            evaluate = self.arrays["permuted" if scope != "true" else "true"]
            sub_select = {m: v[rows] for m, v in select.items()}
            sub_evaluate = sub_select if evaluate is select else {m: v[rows] for m, v in evaluate.items()}
            _, _, metrics = _nested_core(sub_select, sub_evaluate, labels, self.candidates, N_FOLDS, NESTED_SEED)
            for rule in self.candidates:
                parts.append(np.array([metrics[rule][m] for m in NESTED_METRICS]))
            for a, b in NESTED_CONTRASTS:
                if a in self.candidates and b in self.candidates:
                    parts.append(np.array([metrics[a][m] - metrics[b][m] for m in NESTED_METRICS]))
        return np.concatenate(parts)


def _unflatten(intervals: dict) -> dict:
    """Nest ``a|b|c`` interval names into dictionaries."""
    out: dict = {}
    for name, value in intervals.items():
        node = out
        parts = name.split("|")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = value
    return out


# ---------------------------------------------------------------- data (per worker process)


_CACHE: dict[str, object] = {}


def _baseline() -> pd.DataFrame:
    if "baseline" not in _CACHE:
        _CACHE["baseline"] = pd.read_parquet(selections_path("logistic"))
    return _CACHE["baseline"]


def static_rows(settings: dict) -> np.ndarray:
    """Positions (in selections.parquet) of the static selections replayed, optionally a participant subset."""
    key = "static_rows"
    if key not in _CACHE:
        baseline = _baseline()
        keys = static_keys(baseline)
        positions = np.flatnonzero(baseline.set_index(KEY_COLUMNS).index.isin(keys))
        subset = settings.get("participants")
        if subset:
            everyone = np.array(sorted(baseline[CLUSTER].iloc[positions].unique()), dtype=object)
            if subset < N_FOLDS or subset > len(everyone):
                raise SystemExit(f"--participants must lie in [{N_FOLDS}, {len(everyone)}]")
            keep = set(everyone[np.unique(np.linspace(0, len(everyone) - 1, subset).round().astype(int))])
            positions = positions[baseline[CLUSTER].iloc[positions].isin(keep).to_numpy()]
        _CACHE[key] = positions
    return _CACHE[key]


def _aligned(table: pd.DataFrame, label: str) -> None:
    baseline = _baseline()
    if len(table) != len(baseline) or not (table[KEY_COLUMNS].to_numpy() == baseline[KEY_COLUMNS].to_numpy()).all():
        raise SystemExit(f"{label} is not row-aligned to selections.parquet")


def raw_paths(decoder: str, positions: np.ndarray) -> tuple[list[np.ndarray], float]:
    """Neural posterior after each recorded flash, and the largest gap of the final row to the stored posterior.

    swlda8 uses every recorded flash (as online); the analysis decoders use the artefact-free flashes
    (a rejected flash adds no evidence, so its row repeats the previous one).
    """
    flash = pd.read_parquet(INTERMEDIATE / f"flash_{decoder}.parquet",
                            columns=KEY_COLUMNS + ["flash_scores", "flash_masks", "artifact_free"])
    _aligned(flash, f"flash_{decoder}.parquet")
    paths = []
    for i in positions:
        scores = np.asarray(flash["flash_scores"].iat[i], dtype=float)
        membership = unpack_membership(np.asarray(flash["flash_masks"].iat[i], dtype=np.int64))
        use = (np.ones(len(scores), dtype=bool) if decoder in ALL_FLASH_DECODERS
               else np.asarray(flash["artifact_free"].iat[i], dtype=bool))
        paths.append(posterior_path(scores, membership, use))
    stored_table = pd.read_parquet(selections_path(decoder), columns=KEY_COLUMNS + ["p_neural"])
    _aligned(stored_table, selections_path(decoder).name)
    stored = np.stack(stored_table["p_neural"].to_numpy())[positions]
    gap = float(np.abs(np.stack([path[-1] for path in paths]) - stored).max())
    return paths, gap


def _targets_groups(positions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    baseline = _baseline().iloc[positions]
    return baseline["target_symbol"].map(symbol_index).to_numpy(dtype=int), baseline[CLUSTER].to_numpy()


def variant_paths(variant: str, settings: dict) -> dict:
    """Paths a variant replays (cached per process), with its calibration record."""
    spec = VARIANTS[variant]
    decoder = spec["decoder"]
    positions = static_rows(settings)
    targets, groups = _targets_groups(positions)
    raw_key = f"raw:{decoder}"
    if raw_key not in _CACHE:
        _CACHE[raw_key] = raw_paths(decoder, positions)
    paths, gap = _CACHE[raw_key]
    record = {"decoder": decoder, "calibration": spec["calibration"],
              "full_path_vs_stored_posterior_max_abs_difference": gap}
    if spec["calibration"] == RAW:
        return {"paths": paths, "targets": targets, "groups": groups, "record": record}
    calibrated_key = f"calibrated:{decoder}"
    if calibrated_key not in _CACHE:
        temperatures = fit_partial_temperatures(paths, targets, groups, flashes_per_bin=FLASHES_PER_BIN,
                                                n_folds=N_FOLDS)
        _CACHE[calibrated_key] = (calibrate_paths(paths, groups, temperatures), temperatures)
    calibrated, temperatures = _CACHE[calibrated_key]
    record.update({
        "flashes_per_bin": temperatures.flashes_per_bin, "n_folds": len(temperatures),
        "fold_temperatures_by_bin": [[fold[k] for k in sorted(fold)] for fold in temperatures],
        "fold_of_participant": {str(p): int(f) for p, f in sorted(temperatures.fold_of.items())},
    })
    return {"paths": calibrated, "targets": targets, "groups": groups, "record": record}


def _priors_table() -> pd.DataFrame:
    if "priors" not in _CACHE:
        _CACHE["priors"] = pd.read_parquet(PRIORS_TABLE)
    return _CACHE["priors"]


def permutation_maps(n_draws: int) -> list[dict[int, str]]:
    """Stored stratified draws 0..n_draws-1 as {selection_row_id: permuted context}."""
    key = f"draws:{n_draws}"
    if key not in _CACHE:
        combined = pd.read_parquet(PERMUTATIONS)
        maps = []
        for draw in range(PERMUTATION_SEED_START, PERMUTATION_SEED_START + n_draws):
            rows = combined[combined["permutation_index"] == draw]
            if rows.empty:
                raise SystemExit(f"stored permutation draw {draw} is missing")
            maps.append(dict(zip(rows["selection_row_id"].astype(int), rows["permuted_context_prefix"])))
        _CACHE[key] = maps
    return _CACHE[key]


def prior_stacks(model: str, settings: dict) -> tuple[np.ndarray, dict]:
    """(n_selections, 1 + draws, 36) calibrated priors: true context, then every permuted draw.

    Each selection's prior temperature is the held-out t_lm_used of the calibrated fusion on the full
    cohort (it does not depend on the decoder); the same temperature is applied to the selection's
    prior under every permuted context.
    """
    baseline = _baseline()
    priors = _priors_table()
    calibrated = calibrated_fusion_frame(full_prior_frame(baseline, priors, model), group_column=CLUSTER,
                                         n_folds=N_FOLDS, seed=0)
    t_lm = calibrated["t_lm_used"].to_numpy(dtype=float)
    table = priors[priors["prior_model"] == model]
    lookup = {prefix: np.asarray(p, dtype=float) for prefix, p in zip(table["context_prefix"], table["p_lm"])}
    positions = static_rows(settings)
    maps = permutation_maps(settings["draws"])
    true_prefix = baseline["context_prefix"].to_numpy()
    stacks = np.empty((len(positions), 1 + len(maps), N_SYMBOLS))
    unchanged = 0
    for j, row in enumerate(positions):
        prefix = true_prefix[row]
        stacks[j, 0] = apply_temperature(lookup[prefix], t_lm[row])
        unchanged += int(row not in maps[0]) if maps else 0
        for d, draw in enumerate(maps):
            stacks[j, 1 + d] = apply_temperature(lookup[draw.get(int(row), prefix)], t_lm[row])
    info = {
        "fold_temperatures": [{"t_lm": f["t_lm"], "n_held_out": f["n_held_out"]}
                              for f in calibrated.attrs["fold_temperatures"]],
        "n_selections_context_unchanged_under_permutation": unchanged,
    }
    return stacks, info


def stimulation_gaps(phase, stimulus_begin, sampling_frequency: float) -> list[float]:
    """Pauses between consecutive selections of one run, in seconds.

    A selection's stimulation is a contiguous stretch of PhaseInSequence == 2 holding at least one flash
    onset (a rising edge of StimulusBegin). The pause after a selection is the time from its last flash
    onset to the next selection's first flash onset, minus the 0.25 s onset asynchrony that the time model
    already charges to the last flash (time per selection = flashes x 0.25 s + pause).
    """
    phase_values = np.rint(np.asarray(phase)).astype(int)
    stimulus = np.rint(np.asarray(stimulus_begin)).astype(int)
    if phase_values.shape != stimulus.shape or phase_values.ndim != 1:
        raise ValueError("phase and stimulus streams must be one-dimensional and aligned")
    rising = (stimulus == 1) & np.r_[True, stimulus[:-1] != 1]
    window = phase_values == 2
    starts = np.flatnonzero(window & np.r_[True, ~window[:-1]])
    ends = np.flatnonzero(window & np.r_[~window[1:], True]) + 1
    spans = []
    for start, end in zip(starts, ends):
        onsets = np.flatnonzero(rising[start:end])
        if onsets.size:
            spans.append((start + onsets[0], start + onsets[-1]))
    return [float((after[0] - before[1]) / sampling_frequency - SECONDS_PER_FLASH)
            for before, after in zip(spans[:-1], spans[1:])]


def measure_pauses(settings: dict) -> dict:
    """Median inter-selection pause of every study, from the EDF streams of its static-collection runs."""
    import mne

    baseline = _baseline()
    runs = baseline.iloc[static_rows(settings)][["study", "relative_path"]].drop_duplicates()
    cache = companion_root() / "data" / "source_cache"
    gaps: dict[str, list[float]] = {}
    n_runs: dict[str, int] = {}
    for study, relative_path in runs.itertuples(index=False):
        raw = mne.io.read_raw_edf(cache / relative_path, preload=False, verbose="ERROR")
        phase = raw.get_data(picks=["PhaseInSequence"])[0]
        stimulus = raw.get_data(picks=["StimulusBegin"])[0]
        gaps.setdefault(study, []).extend(stimulation_gaps(phase, stimulus, float(raw.info["sfreq"])))
        n_runs[study] = n_runs.get(study, 0) + 1
    out = {}
    for study in sorted(gaps):
        values = np.asarray(gaps[study])
        if not values.size:
            raise SystemExit(f"no inter-selection gap found for {study}")
        q25, median, q75 = np.percentile(values, [25, 50, 75])
        out[study] = {"median_pause_seconds": float(median), "q25": float(q25), "q75": float(q75),
                      "min": float(values.min()), "max": float(values.max()), "n_gaps": int(values.size),
                      "n_runs": int(n_runs[study])}
    return out


def participant_pauses(participants, pauses: dict) -> dict:
    """Each participant's pause: the median pause of its study (participant labels are 'Study:ID')."""
    return {p: pauses[str(p).split(":", 1)[0]]["median_pause_seconds"] for p in participants}


# ---------------------------------------------------------------- tasks


def _check_engine(paths, stacks, targets, groups, grid, min_flashes) -> dict:
    """Compare the vectorised engine with sequential.replay_selection on the first selections."""
    n = min(REPLAY_CHECK_SELECTIONS, len(paths))
    mismatched, compared = 0, 0
    for k in sorted({0, stacks.shape[1] - 1}):
        cells = run_grid(paths[:n], stacks[:n, k], groups[:n], targets[:n], grid, min_flashes=min_flashes)
        for row in cells.itertuples(index=False):
            thresholds = {column: (None if np.isnan(getattr(row, column)) else getattr(row, column))
                          for column in THRESHOLD_COLUMNS}
            commit = replay_selection(paths[row.selection], stacks[row.selection, k], rule=BASE_RULE[row.rule],
                                      tau=row.tau, min_flashes=min_flashes,
                                      cap_fallback="neural" if row.rule in NEURAL_FALLBACK else "fused", **thresholds)
            same = (row.n_flashes == commit.n_flashes and row.emitted == commit.emitted
                    and row.neural_argmax == commit.neural_argmax and bool(row.capped) == commit.capped
                    and bool(row.prior_hastened) == commit.prior_hastened)
            compared += 1
            mismatched += int(not same)
    return {"n_commits_compared": compared, "n_mismatched": mismatched}


def _curve_rows(frame: pd.DataFrame) -> list[dict]:
    return frame.to_dict(orient="records")


def grid_task(variant: str, model: str, settings: dict):
    """Every rule cell for one decoder variant and prior, true and permuted context, with intervals."""
    started = time.time()
    data = variant_paths(variant, settings)
    stacks, prior_info = prior_stacks(model, settings)
    grid = rules_grid()
    min_flashes = VARIANTS[variant]["min_flashes"]
    engine = _check_engine(data["paths"], stacks, data["targets"], data["groups"], grid, min_flashes)
    true, permuted = replay_contexts(data["paths"], stacks, data["targets"], grid, min_flashes=min_flashes)
    frames = {"true": cells_frame(true, data["groups"], grid), "permuted": cells_frame(permuted, data["groups"], grid)}
    del true, permuted
    curves, arrays, participants = {}, {}, None
    study_pause = VARIANTS[variant]["pause"] == STUDY_PAUSE
    pause_map = None
    for context, frame in frames.items():
        people, cell_ids, context_arrays = participant_arrays(participant_table(frame))
        if participants is not None and not np.array_equal(people, participants):
            raise RuntimeError("contexts disagree on the participants")
        if not np.array_equal(cell_ids, grid["cell"].to_numpy()):
            raise RuntimeError("a context lacks cells of the grid")
        participants = people
        if study_pause:
            pause_map = participant_pauses(people, settings["pauses"])
        curves[context] = aggregate(frame, pauses=pause_map)
        arrays[context] = with_pauses(context_arrays, people, pause_map)
    p3v = {context: {"reversals": p3v_reversals(frame),
                     "lm_driven_errors": float(frame.loc[frame["rule"] == "P3v", "lm_driven_error"].sum())}
           for context, frame in frames.items()}
    del frames
    statistic = ConfigStatistic(participants, arrays, grid)
    intervals = _unflatten(bootstrap_vector(participants, statistic, statistic.names,
                                            n_replicates=settings["replicates"], seed=SEED))
    mark_reliable(intervals["matched"], settings["replicates"])
    chosen, records, _ = _nested_core(arrays["true"], arrays["true"], list(participants), statistic.candidates,
                                      N_FOLDS, NESTED_SEED)
    folds = _fold_assignment(list(participants), N_FOLDS, NESTED_SEED)

    def params(position: int) -> dict:
        cell = grid.iloc[position]
        out = {"cell": int(cell["cell"]), "tau": float(cell["tau"])}
        base = BASE_RULE[cell["rule"]]
        if base in RULE_THRESHOLDS:
            column = RULE_THRESHOLDS[base][0]
            out[column] = float(cell[column])
        return out

    choices = {rule: {"by_fold": [{"fold": r["fold"], **params(r["position"]),
                                   "training_utility_bits_per_min": r["training_utility"],
                                   "training_accuracy": r["training_accuracy"],
                                   "training_mean_flashes": r["training_mean_flashes"],
                                   "n_training_participants": int(len(r["training"])),
                                   "n_held_out_participants": int(len(r["held_out"]))} for r in rule_records],
                      "by_participant": {str(p): {"fold": int(folds[i]), **params(int(chosen[rule][i]))}
                                         for i, p in enumerate(participants)}}
               for rule, rule_records in records.items()}
    extent = {}
    for context in CONTEXTS:
        extent[context] = {}
        for name, pos in statistic.curves.items():
            low = float(curves[context]["mean_flashes"].iloc[pos].min())
            high = float(curves[context]["mean_flashes"].iloc[pos].max())
            extent[context][name] = {"min_mean_flashes": low, "max_mean_flashes": high,
                                     "targets": {str(t): target_reach(low, high, t) for t in MATCHED_FLASHES}}
    denominators = all(bool((curves[c]["n_selections"] == len(data["paths"])).all()) for c in CONTEXTS)
    out = {
        "variant": variant, "prior": model,
        "curves": {context: _curve_rows(curves[context]) for context in CONTEXTS},
        "matched": intervals["matched"],
        "curve_mean_flash_range": extent,
        "nested": intervals["nested"],
        "nested_choices_true_context": choices,
        "prior_calibration": prior_info,
        "path_record": data["record"],
        "engine_check": engine,
        "p3v_check": p3v,
        "participant_pauses": pause_map,
        "every_selection_in_every_denominator": denominators,
        "n_selections": len(data["paths"]),
        "n_participants": int(len(participants)),
    }
    return "grid", (variant, model), out, time.time() - started


def system_task(model: str, settings: dict):
    """P0 and P1 at tau 0.9 for one non-uniform prior at every fusion exponent, true and permuted context."""
    started = time.time()
    data = variant_paths(PRIMARY_DECODER, settings)
    stacks, _ = prior_stacks(model, settings)
    grid = rules_grid()
    grid = grid[((grid["rule"] == "P0") | (grid["rule"] == "P1")) & (grid["tau"] == SYSTEM_TAU)]
    grid = grid.reset_index(drop=True).assign(cell=lambda g: np.arange(len(g)))
    rows = []
    for beta in BETA_GRID:
        true, permuted = replay_contexts(data["paths"], stacks, data["targets"], grid, beta=beta)
        summary = {context: aggregate(cells_frame(values, data["groups"], grid)).set_index("rule")
                   for context, values in (("true", true), ("permuted", permuted))}
        p0, p1 = summary["true"].loc["P0"], summary["true"].loc["P1"]
        p0_perm, p1_perm = summary["permuted"].loc["P0"], summary["permuted"].loc["P1"]
        rows.append({
            "prior_model": model, "beta": float(beta),
            "p0_mean_flashes": float(p0["mean_flashes"]), "p1_mean_flashes": float(p1["mean_flashes"]),
            "flashes_saved": float(p0["mean_flashes"] - p1["mean_flashes"]),
            "p0_accuracy": float(p0["accuracy"]), "p1_accuracy": float(p1["accuracy"]),
            "p1_accuracy_permuted": float(p1_perm["accuracy"]),
            "p1_mean_flashes_permuted": float(p1_perm["mean_flashes"]),
            "lm_driven_errors_per_100_true": float(p1["lm_driven_errors_per_100"]),
            "lm_driven_errors_per_100_permuted": float(p1_perm["lm_driven_errors_per_100"]),
            "extra_lm_driven_errors_per_100_permuted": float(p1_perm["lm_driven_errors_per_100"]
                                                             - p0_perm["lm_driven_errors_per_100"]),
            "lm_driven_errors_per_100_permuted_minus_true": float(p1_perm["lm_driven_errors_per_100"]
                                                                  - p1["lm_driven_errors_per_100"]),
            "p1_prior_hastened_share": float(p1["prior_hastened_share"]),
            "p1_non_reversal_share_among_hastened": (None if pd.isna(p1["non_reversal_share_among_hastened"])
                                                     else float(p1["non_reversal_share_among_hastened"])),
        })
    return "system", model, rows, time.time() - started


def lagged_stop(n_flashes: int, *, capped: bool, cap: int = RECORDED_CAP) -> int:
    """Flashes the online system would have recorded for a replayed stop.

    The online posterior including flash t exists only after three more flashes have started
    (800 ms scoring window, 250 ms onset interval), so a stop at t is recorded as t + 3 flashes, never
    beyond the recorded cap (127: archived StudyF Dyn selections that ran to the 126-flash cap hold 127
    recorded flashes); a selection whose posterior never reaches the threshold runs to that cap.
    """
    if capped:
        return int(cap)
    return int(min(n_flashes + DECISION_LAG_FLASHES, cap))


def archive_task(settings: dict):
    """Simulated neural-only stopping at 0.9 on StudyF Static (swlda8, raw online posterior) vs archived StudyF Dyn."""
    started = time.time()
    baseline = _baseline()
    cell = [(s, c) for s, c in zip(baseline["study"], baseline["condition"])]
    static_mask = np.array([c == ARCHIVE_STATIC_CELL for c in cell])
    dynamic_mask = np.array([c == ARCHIVE_DYNAMIC_CELL for c in cell])
    subset = set(baseline[CLUSTER].iloc[static_rows(settings)])
    both = sorted((set(baseline.loc[static_mask, CLUSTER]) & set(baseline.loc[dynamic_mask, CLUSTER])) & subset)
    if not both:
        return "archive", None, None, time.time() - started
    static_positions = np.flatnonzero(static_mask & baseline[CLUSTER].isin(both).to_numpy())
    dynamic_positions = np.flatnonzero(dynamic_mask & baseline[CLUSTER].isin(both).to_numpy())
    paths, _ = raw_paths(PRIMARY_DECODER, static_positions)
    targets, groups = _targets_groups(static_positions)
    grid = pd.DataFrame([{"cell": 0, "rule": "P0", "tau": STOP_THRESHOLD, "tau_n": np.nan, "kappa": np.nan}])
    cells = run_grid(paths, np.tile(_UNIFORM, (len(paths), 1)), groups, targets, grid)
    recorded = np.array([len(p) for p in paths])
    simulated = pd.DataFrame({
        CLUSTER: groups, "flashes": cells["n_flashes"].to_numpy(dtype=float),
        "flashes_with_lag": [float(lagged_stop(n, capped=bool(c))) for n, c in zip(cells["n_flashes"], cells["capped"])],
        "correct": cells["correct"].to_numpy(dtype=float), "capped": cells["capped"].to_numpy(dtype=float),
        "short_recording_no_crossing": ((cells["capped"] == 1).to_numpy() & (recorded < STUDY_F_CAP)).astype(float),
    })
    dynamic = baseline.iloc[dynamic_positions]
    archived = pd.DataFrame({
        CLUSTER: dynamic[CLUSTER].to_numpy(), "flashes": dynamic["n_flashes"].to_numpy(dtype=float),
        "correct": dynamic["archive_correct"].astype(int).to_numpy(dtype=float),
        "cap_hit": (dynamic["n_flashes"].to_numpy() >= STUDY_F_CAP).astype(float),
    })
    static_archive = baseline.iloc[static_positions]["archive_correct"].astype(int).to_numpy(dtype=float)
    per_sim = simulated.groupby(CLUSTER).mean().reindex(both)
    per_arch = archived.groupby(CLUSTER).mean().reindex(both)
    per_static = pd.Series(static_archive, index=groups).groupby(level=0).mean().reindex(both)
    table = {
        "simulated_flashes": per_sim["flashes"].to_numpy(),
        "simulated_flashes_with_lag": per_sim["flashes_with_lag"].to_numpy(),
        "simulated_accuracy": per_sim["correct"].to_numpy(),
        "simulated_cap_share": per_sim["capped"].to_numpy(),
        "archived_dyn_flashes": per_arch["flashes"].to_numpy(),
        "archived_dyn_accuracy": per_arch["correct"].to_numpy(),
        "archived_dyn_cap_share": per_arch["cap_hit"].to_numpy(),
        "archived_static_accuracy": per_static.to_numpy(),
    }
    table["simulated_minus_archived_flashes"] = table["simulated_flashes"] - table["archived_dyn_flashes"]
    table["simulated_with_lag_minus_archived_flashes"] = (table["simulated_flashes_with_lag"]
                                                         - table["archived_dyn_flashes"])
    table["simulated_minus_archived_accuracy"] = table["simulated_accuracy"] - table["archived_dyn_accuracy"]
    names = list(table)
    matrix = np.column_stack([table[n] for n in names])
    if not np.isfinite(matrix).all():
        raise RuntimeError("a participant lacks a simulated or archived value")
    intervals = bootstrap_vector(np.array(both, dtype=object), lambda rows: matrix[rows].mean(axis=0), names,
                                 n_replicates=settings["replicates"], seed=SEED)

    def quartiles(values) -> dict:
        q = np.percentile(np.asarray(values, dtype=float), [25, 50, 75])
        return {"q25": float(q[0]), "median": float(q[1]), "q75": float(q[2])}

    out = {
        "n_participants": len(both),
        "n_static_selections": int(len(simulated)),
        "n_dynamic_selections": int(len(archived)),
        "threshold": STOP_THRESHOLD,
        "decoder": PRIMARY_DECODER,
        "posterior": "raw kernel-density posterior over every recorded flash, uniform start, no temperature "
                     "(the online rule)",
        "decision_lag_flashes": DECISION_LAG_FLASHES,
        "cap_flashes": STUDY_F_CAP,
        "recorded_cap_flashes": RECORDED_CAP,
        "participant_weighted": intervals,
        "selection_weighted": {
            "simulated_flashes": float(simulated["flashes"].mean()),
            "simulated_flashes_with_lag": float(simulated["flashes_with_lag"].mean()),
            "simulated_accuracy": float(simulated["correct"].mean()),
            "simulated_cap_share": float(simulated["capped"].mean()),
            "archived_dyn_flashes": float(archived["flashes"].mean()),
            "archived_dyn_accuracy": float(archived["correct"].mean()),
            "archived_dyn_cap_share": float(archived["cap_hit"].mean()),
            "archived_static_accuracy": float(static_archive.mean()),
        },
        "distribution": {
            "simulated_flashes": quartiles(simulated["flashes"]),
            "simulated_flashes_with_lag": quartiles(simulated["flashes_with_lag"]),
            "archived_dyn_flashes": quartiles(archived["flashes"]),
        },
        "n_simulated_without_crossing_on_short_recordings": int(simulated["short_recording_no_crossing"].sum()),
        "participants": both,
    }
    return "archive", None, out, time.time() - started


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


def outer_fold_map(participants) -> dict:
    """{participant: outer fold}: the folds of the nested choice (participants sorted, dealt with seed 0)."""
    labels = sorted(set(np.asarray(participants, dtype=object).tolist()), key=str)
    return {label: int(fold) for label, fold in zip(labels, _fold_assignment(labels, N_FOLDS, NESTED_SEED))}


def strict_neural_paths(raw, targets, groups, train_participants) -> tuple[list[np.ndarray], object]:
    """Partial-flash calibration fitted on the training participants only (sequential.fit_partial_temperatures).

    A training participant's paths take the temperatures of the other inner folds; every other path takes those
    fitted on every training path."""
    temperatures = fit_partial_temperatures(raw, targets, groups, flashes_per_bin=FLASHES_PER_BIN, n_folds=N_FOLDS,
                                            train_participants=sorted(train_participants, key=str))
    return calibrate_paths(raw, groups, temperatures), temperatures


def strict_prior_temperatures(frame: pd.DataFrame, train_participants) -> np.ndarray:
    """The prior temperature of every row of a calibration frame, from strict_calibration.nested_temperatures."""
    temperatures = nested_temperatures(frame, "prior", sorted(train_participants, key=str))
    return np.array([temperatures[p] for p in frame[CLUSTER].tolist()], dtype=float)


def stacks_with_temperatures(lookup: dict, prefixes, maps: list[dict], rows, t_lm) -> np.ndarray:
    """(n_rows, 1 + draws, 36) priors of the given rows: true context, then every permuted draw.

    The lookups and apply_temperature calls of prior_stacks, with the prior temperature of each row given."""
    stacks = np.empty((len(rows), 1 + len(maps), N_SYMBOLS))
    for j, row in enumerate(rows):
        prefix = prefixes[row]
        stacks[j, 0] = apply_temperature(lookup[prefix], t_lm[row])
        for d, draw in enumerate(maps):
            stacks[j, 1 + d] = apply_temperature(lookup[draw.get(int(row), prefix)], t_lm[row])
    return stacks


def prior_stacks_with(model: str, settings: dict, t_lm: np.ndarray) -> np.ndarray:
    """prior_stacks with the prior temperature of every selections.parquet row given."""
    table = _priors_table()
    table = table[table["prior_model"] == model]
    lookup = {prefix: np.asarray(p, dtype=float) for prefix, p in zip(table["context_prefix"], table["p_lm"])}
    return stacks_with_temperatures(lookup, _baseline()["context_prefix"].to_numpy(), permutation_maps(settings["draws"]),
                                    static_rows(settings), t_lm)


def fold_arrays(paths, stacks, targets, groups, grid: pd.DataFrame, min_flashes: int = 0,
                pauses: dict | None = None) -> tuple[np.ndarray, dict]:
    """(participants, {context: participant arrays}) of one calibration: every selection replayed on every cell.

    ``pauses`` (study -> measured pause) adds each participant's study pause, as the pause sensitivity does."""
    true, permuted = replay_contexts(paths, stacks, targets, grid, min_flashes=min_flashes)
    participants, out = None, {}
    for context, outcomes in (("true", true), ("permuted", permuted)):
        people, cell_ids, arrays = participant_arrays(participant_table(cells_frame(outcomes, groups, grid)))
        if participants is not None and not np.array_equal(people, participants):
            raise RuntimeError("contexts disagree on the participants")
        if not np.array_equal(cell_ids, grid["cell"].to_numpy()):
            raise RuntimeError("a context lacks cells of the grid")
        participants = people
        out[context] = with_pauses(arrays, people, None if pauses is None else participant_pauses(people, pauses))
    return participants, out


def nested_fixed(select: dict, evaluate: dict, rows, folds, candidates: dict, metrics_of=None):
    """_nested_core on fixed folds, each held-out fold choosing and reading its own version of the arrays.

    ``select[m]`` and ``evaluate[m]`` are (V, n_participants, n_cells): version k (or the only version, V = 1) is
    the arrays as seen from held-out fold k. ``rows`` are the participant rows read (a bootstrap draw; copies
    keep their participant's fold, ``folds[i]`` the fold of ``rows[i]``). For each rule the cell of fold k is
    chosen by BCI-Utility over the other folds' rows of version k and read on fold k's rows of version k. With one
    version and the folds _nested_core deals, the result is _nested_core's (tested). Returns (chosen cell per row,
    per-fold records, metrics per rule).
    """
    metrics_of = metrics_of or cell_metrics
    rows = np.asarray(rows)
    fold = np.asarray(folds, dtype=int)
    n_rows = len(rows)
    present = [k for k in range(N_FOLDS) if (fold == k).any()]

    def version(values: np.ndarray, k: int) -> np.ndarray:
        return values[0 if values.shape[0] == 1 else k]

    chosen, records, metrics = {}, {}, {}
    for rule, candidate in candidates.items():
        pick = np.full(n_rows, -1, dtype=int)
        rule_records = []
        for k in present:
            held = fold == k
            train = ~held
            if not train.any():
                raise ValueError("a fold has no training participants")
            train_rows = rows[train]
            train_accuracy = version(select["correct"], k)[train_rows][:, candidate].mean(axis=0)
            train_flashes = version(select["n_flashes"], k)[train_rows][:, candidate].mean(axis=0)
            train_pause = (version(select["pause_seconds"], k)[train_rows][:, candidate].mean(axis=0)
                           if "pause_seconds" in select else PAUSE_SECONDS)
            utility = utility_vector(train_accuracy, train_flashes * SECONDS_PER_FLASH + train_pause)
            best = int(np.argmax(utility))
            pick[held] = candidate[best]
            rule_records.append({"fold": k, "position": int(candidate[best]),
                                 "training_utility": float(utility[best]),
                                 "training_accuracy": float(train_accuracy[best]),
                                 "training_mean_flashes": float(train_flashes[best]),
                                 "held_out": np.flatnonzero(held), "training": np.flatnonzero(train)})
        at_choice = {measure: np.empty((n_rows, 1)) for measure in evaluate}
        for k in present:
            held = fold == k
            for measure, values in evaluate.items():
                at_choice[measure][held, 0] = version(values, k)[rows[held], pick[held]]
        values = metrics_of(at_choice)
        chosen[rule] = pick
        records[rule] = rule_records
        metrics[rule] = {name: float(value[0]) for name, value in values.items()}
    return chosen, records, metrics


def held_out_versions(versions: dict, folds) -> dict:
    """Participant arrays where each participant row comes from its own outer fold's version."""
    fold = np.asarray(folds, dtype=int)
    return {measure: values[fold, np.arange(len(fold))] for measure, values in versions.items()}


def strict_fold_inputs(variant: str, model: str, settings: dict, k: int) -> tuple[list, np.ndarray, dict]:
    """Neural paths and prior stacks of every static selection calibrated for outer fold k (cached per process).

    The neural partial-flash temperatures are fitted on the replay's participants outside fold k, the prior
    temperature on every cohort participant outside fold k (participants outside the replay are in no outer
    fold and train every fold); training participants' own rows take an inner cross-fit."""
    spec = VARIANTS[variant]
    decoder = spec["decoder"]
    positions = static_rows(settings)
    targets, groups = _targets_groups(positions)
    folds = outer_fold_map(groups)
    test = {p for p, f in folds.items() if f == k}
    raw_key = f"raw:{decoder}"
    if raw_key not in _CACHE:
        _CACHE[raw_key] = raw_paths(decoder, positions)
    raw, _ = _CACHE[raw_key]
    record = {"fold": k, "outer_test_participants": sorted(map(str, test)),
              "n_outer_training_participants": len(folds) - len(test)}
    if spec["calibration"] == RAW:
        paths = raw
        record["neural"] = "raw online posterior, no temperature"
    else:
        neural_key = f"strict_neural:{decoder}:{k}"
        if neural_key not in _CACHE:
            _CACHE[neural_key] = strict_neural_paths(raw, targets, groups, set(folds) - test)
        paths, temperatures = _CACHE[neural_key]
        outer = len(temperatures) - 1
        if set(test) != {p for p, f in temperatures.fold_of.items() if f == outer}:
            raise RuntimeError("an outer-test participant was fitted in the neural temperatures")
        record["neural"] = {
            "inner_fold_temperatures_by_bin": [[fold[b] for b in sorted(fold)] for fold in temperatures[:outer]],
            "outer_temperatures_by_bin": [temperatures[outer][b] for b in sorted(temperatures[outer])],
            "inner_fold_of_participant": {str(p): int(f) for p, f in sorted(temperatures.fold_of.items(),
                                                                            key=lambda item: str(item[0]))
                                          if f < outer},
        }
    prior_key = f"strict_prior:{model}:{k}"
    if prior_key not in _CACHE:
        frame = full_prior_frame(_baseline(), _priors_table(), model)
        cohort = set(frame[CLUSTER].tolist())
        t_lm = strict_prior_temperatures(frame, cohort - test)
        _CACHE[prior_key] = (prior_stacks_with(model, settings, t_lm), t_lm)
    stacks, t_lm = _CACHE[prior_key]
    used = t_lm[positions]
    by_participant = {str(p): float(t) for p, t in zip(groups, used)}
    record["prior"] = {"outer_temperature": sorted({by_participant[str(p)] for p in test}),
                       "temperature_by_participant": dict(sorted(by_participant.items()))}
    return paths, stacks, record


class StrictConfigStatistic:
    """Matched-speed and nested statistics of one decoder variant x prior under strict nesting, as one vector.

    ``versions[context][measure]`` is (folds, participants, cells): fold k's version is every participant
    replayed with the calibration of outer fold k. Matched speed reads each participant at its own fold's
    calibration; ``nested`` chooses and reads each fold on its own version; ``nested_stored_calibration`` is the
    same fixed-fold reading on the stored (once cross-fitted) calibration, which isolates the bootstrap scheme.
    """

    BLOCKS = ("nested", "nested_stored_calibration")

    def __init__(self, participants, folds, versions: dict, stored: dict, grid: pd.DataFrame):
        self.participants = np.asarray(participants, dtype=object)
        self.folds = np.asarray(folds, dtype=int)
        self.versions = versions
        self.held_out = {context: held_out_versions(values, self.folds) for context, values in versions.items()}
        self.stored = {context: {m: v[None] for m, v in arrays.items()} for context, arrays in stored.items()}
        self.curves = curve_positions(grid)
        self.contrasts = matched_contrasts(self.curves)
        self.candidates = rule_candidates(grid)
        self.curve_index = {name: i for i, name in enumerate(self.curves)}
        self.names = self._names()

    def _names(self) -> list[str]:
        names = []
        for context in CONTEXTS:
            for curve in self.curves:
                names += [f"matched|{context}|{curve}|{t}|{m}" for t in MATCHED_FLASHES for m in MATCHED_METRICS]
            for a, b in self.contrasts:
                names += [f"matched|{context}|{a}-{b}|{t}|{m}" for t in MATCHED_FLASHES for m in MATCHED_METRICS]
        for curve in self.curves:
            names += [f"matched|permuted-true|{curve}|{t}|{m}" for t in MATCHED_FLASHES for m in MATCHED_METRICS]
        for block in self.BLOCKS:
            for scope in NESTED_SCOPES:
                for rule in self.candidates:
                    names += [f"{block}|{scope}|{rule}|{m}" for m in NESTED_METRICS]
                for a, b in NESTED_CONTRASTS:
                    if a in self.candidates and b in self.candidates:
                        names += [f"{block}|{scope}|{a}-{b}|{m}" for m in NESTED_METRICS]
        return names

    def __call__(self, rows: np.ndarray) -> np.ndarray:
        parts = []
        blocks = {}
        for context in CONTEXTS:
            arrays = self.held_out[context]
            pause = float(arrays["pause_seconds"][rows, 0].mean()) if "pause_seconds" in arrays else PAUSE_SECONDS
            block = _matched_block(cell_metrics(arrays, rows), self.curves, pause)
            blocks[context] = block
            parts.append(block.ravel())
            for a, b in self.contrasts:
                parts.append((block[self.curve_index[a]] - block[self.curve_index[b]]).ravel())
        parts.append((blocks["permuted"] - blocks["true"]).ravel())
        folds = self.folds[rows]
        for source in (self.versions, self.stored):
            for scope in NESTED_SCOPES:
                select = source["true" if scope != "permuted" else "permuted"]
                evaluate = source["permuted" if scope != "true" else "true"]
                _, _, metrics = nested_fixed(select, evaluate, rows, folds, self.candidates)
                for rule in self.candidates:
                    parts.append(np.array([metrics[rule][m] for m in NESTED_METRICS]))
                for a, b in NESTED_CONTRASTS:
                    if a in self.candidates and b in self.candidates:
                        parts.append(np.array([metrics[a][m] - metrics[b][m] for m in NESTED_METRICS]))
        return np.concatenate(parts)


def _choice_params(grid: pd.DataFrame, position: int) -> dict:
    cell = grid.iloc[position]
    out = {"cell": int(cell["cell"]), "tau": float(cell["tau"])}
    base = BASE_RULE[cell["rule"]]
    if base in RULE_THRESHOLDS:
        column = RULE_THRESHOLDS[base][0]
        out[column] = float(cell[column])
    return out


def strict_grid_task(variant: str, model: str, settings: dict, folds_only=None):
    """The nested and matched-speed readings of one decoder variant and prior under strict nesting.

    Every outer fold gets its own calibration (strict_fold_inputs) and every static selection is replayed with
    it. The stored calibration is replayed too: its nested point estimates must reproduce the stored digest, and
    its fixed-fold reading separates the bootstrap scheme from the calibration. ``folds_only`` (a list of fold
    numbers) replays only those folds and returns their seconds, for a run-time estimate; nothing else is read.
    """
    started = time.time()
    spec = VARIANTS[variant]
    positions = static_rows(settings)
    targets, groups = _targets_groups(positions)
    grid = rules_grid()
    min_flashes = spec["min_flashes"]
    pauses = settings["pauses"] if spec["pause"] == STUDY_PAUSE else None
    if folds_only is not None:
        timing = {}
        for k in folds_only:
            fold_started = time.time()
            paths_k, stacks_k, _ = strict_fold_inputs(variant, model, settings, k)
            calibrated = time.time()
            fold_arrays(paths_k, stacks_k, targets, groups, grid, min_flashes, pauses)
            timing[k] = {"calibration_seconds": calibrated - fold_started,
                         "replay_seconds": time.time() - calibrated}
        return "timing", (variant, model), timing, time.time() - started
    data = variant_paths(variant, settings)
    stacks, prior_info = prior_stacks(model, settings)
    participants, stored = fold_arrays(data["paths"], stacks, targets, groups, grid, min_flashes, pauses)
    fold_of = outer_fold_map(groups)
    folds = np.array([fold_of[p] for p in participants], dtype=int)
    versions = {context: {m: np.empty((N_FOLDS,) + v.shape) for m, v in arrays.items()}
                for context, arrays in stored.items()}
    records = []
    t_lm_used = calibrated_fusion_frame(full_prior_frame(_baseline(), _priors_table(), model), group_column=CLUSTER,
                                        n_folds=N_FOLDS, seed=0)["t_lm_used"].to_numpy(dtype=float)
    stacks_gap = float(np.abs(prior_stacks_with(model, settings, t_lm_used) - stacks).max())
    for k in range(N_FOLDS):
        paths_k, stacks_k, record = strict_fold_inputs(variant, model, settings, k)
        people, arrays_k = fold_arrays(paths_k, stacks_k, targets, groups, grid, min_flashes, pauses)
        if not np.array_equal(people, participants):
            raise RuntimeError("a fold's replay disagrees on the participants")
        for context in CONTEXTS:
            for measure, values in arrays_k[context].items():
                versions[context][measure][k] = values
        records.append(record)
        _log(f"{variant} {model}: outer fold {k} replayed ({time.time() - started:.0f} s)")
    statistic = StrictConfigStatistic(participants, folds, versions, stored, grid)
    intervals = _unflatten(bootstrap_vector(participants, statistic, statistic.names,
                                            n_replicates=settings["replicates"], seed=SEED))
    mark_reliable(intervals["matched"], settings["replicates"])
    everyone = np.arange(len(participants))
    chosen, choice_records, _ = nested_fixed(versions["true"], versions["true"], everyone, folds, statistic.candidates)
    choices = {rule: {"by_fold": [{"fold": r["fold"], **_choice_params(grid, r["position"]),
                                   "training_utility_bits_per_min": r["training_utility"],
                                   "training_accuracy": r["training_accuracy"],
                                   "training_mean_flashes": r["training_mean_flashes"],
                                   "n_training_participants": int(len(r["training"])),
                                   "n_held_out_participants": int(len(r["held_out"]))} for r in rule_records],
                      "by_participant": {str(p): {"fold": int(folds[i]), **_choice_params(grid, int(chosen[rule][i]))}
                                         for i, p in enumerate(participants)}}
               for rule, rule_records in choice_records.items()}
    # The stored scheme's point estimates on the stored calibration (folds dealt over the full cohort).
    stored_point = {}
    for scope in NESTED_SCOPES:
        select = stored["true" if scope != "permuted" else "permuted"]
        evaluate = stored["permuted" if scope != "true" else "true"]
        _, _, metrics = _nested_core(select, evaluate, list(participants), statistic.candidates, N_FOLDS,
                                     NESTED_SEED)
        stored_point[scope] = {**metrics, **{f"{a}-{b}": {m: metrics[a][m] - metrics[b][m] for m in metrics[a]}
                                             for a, b in NESTED_CONTRASTS
                                             if a in statistic.candidates and b in statistic.candidates}}
    held_metrics = {context: cell_metrics(statistic.held_out[context]) for context in CONTEXTS}
    extent = {}
    for context in CONTEXTS:
        extent[context] = {}
        for name, pos in statistic.curves.items():
            low = float(held_metrics[context]["mean_flashes"][pos].min())
            high = float(held_metrics[context]["mean_flashes"][pos].max())
            extent[context][name] = {"min_mean_flashes": low, "max_mean_flashes": high,
                                     "targets": {str(t): target_reach(low, high, t) for t in MATCHED_FLASHES}}
    out = {
        "variant": variant, "prior": model,
        "matched": intervals["matched"],
        "curve_mean_flash_range": extent,
        "nested": intervals["nested"],
        "nested_stored_calibration": intervals["nested_stored_calibration"],
        "nested_choices_true_context": choices,
        "stored_scheme_point_estimates": stored_point,
        "calibration_by_fold": records,
        "prior_calibration_stored": prior_info,
        "prior_stacks_reproduced_max_abs_difference": stacks_gap,
        "every_selection_in_every_denominator": bool(all(
            (versions[c]["n_selections"].sum(axis=1) == len(positions)).all() for c in CONTEXTS)),
        "outer_folds": {str(p): int(f) for p, f in zip(participants, folds)},
        "n_selections": int(len(positions)),
        "n_participants": int(len(participants)),
    }
    return "strict_grid", (variant, model), out, time.time() - started


# ---------------------------------------------------------------- system level


def system_correlations(table: pd.DataFrame, n_replicates: int = N_BOOTSTRAP, seed: int = SEED) -> dict:
    """Spearman correlation of each footprint with each copy-spelling statistic across prior x beta cells.

    Intervals resample priors with replacement (every beta of a drawn prior together), 2,000
    replicates; the difference between the prior-share and reversal-rate correlations is taken
    within each replicate.
    """
    models = sorted(table["prior_model"].unique())
    by_model = {m: table[table["prior_model"] == m] for m in models}

    def correlations(frame: pd.DataFrame) -> dict:
        out = {}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for footprint in SYSTEM_FOOTPRINTS:
                for predictor in SYSTEM_PREDICTORS:
                    out[(footprint, predictor)] = float(spearmanr(frame[predictor], frame[footprint]).correlation)
                out[(footprint, "difference")] = (out[(footprint, "mean_prior_share")]
                                                  - out[(footprint, "reversal_rate")])
        return out

    point = correlations(table)
    rng = np.random.default_rng(seed)
    draws = {key: [] for key in point}
    for _ in range(n_replicates):
        drawn = rng.choice(len(models), size=len(models), replace=True)
        values = correlations(pd.concat([by_model[models[i]] for i in drawn], ignore_index=True))
        for key, value in values.items():
            draws[key].append(value)
    out: dict = {"n_priors": len(models), "n_cells": int(len(table)), "replicates": n_replicates, "seed": seed,
                 "resampling": "priors with replacement, every fusion exponent of a drawn prior together"}
    for (footprint, predictor), estimate in point.items():
        values = np.asarray(draws[(footprint, predictor)])
        finite = values[np.isfinite(values)]
        name = "mean_prior_share_minus_reversal_rate" if predictor == "difference" else predictor
        out.setdefault(footprint, {})[name] = {
            "estimate": estimate if np.isfinite(estimate) else None,
            "ci_low": float(np.percentile(finite, 2.5)) if finite.size else None,
            "ci_high": float(np.percentile(finite, 97.5)) if finite.size else None,
            "bootstrap_replicates": int(finite.size),
        }
    return out


def system_speed(rows: list[dict], copy_spelling: list[dict], n_replicates: int) -> dict:
    """Join the replayed footprints with the copy-spelling statistics of the same decoder, prior and beta."""
    replay = pd.DataFrame(rows)
    copy = pd.DataFrame([r for r in copy_spelling if r["decoder"] == PRIMARY_DECODER])
    needed = {"prior_model", "beta", *SYSTEM_PREDICTORS}
    if not needed <= set(copy.columns):
        raise SystemExit(f"system_copy_spelling lacks {sorted(needed - set(copy.columns))}")
    merged = replay.merge(copy[["prior_model", "beta", *SYSTEM_PREDICTORS]], on=["prior_model", "beta"],
                          how="left", validate="one_to_one")
    if merged[list(SYSTEM_PREDICTORS)].isna().any().any():
        missing = merged.loc[merged[list(SYSTEM_PREDICTORS)].isna().any(axis=1), ["prior_model", "beta"]]
        raise SystemExit(f"no copy-spelling statistics for {missing.to_dict(orient='records')}")
    merged = merged.sort_values(["prior_model", "beta"]).reset_index(drop=True)
    return {
        "decoder": PRIMARY_DECODER, "rule": "P1", "tau": SYSTEM_TAU, "reference_rule": "P0 at the same beta",
        "cells": merged.to_dict(orient="records"),
        "spearman": system_correlations(merged, n_replicates=n_replicates, seed=SEED),
    }


# ---------------------------------------------------------------- digest


def verify_permutation_draws(n_draws: int) -> dict:
    """Regenerate the stored draws used here from their seeds and compare them with the stored table."""
    base = _baseline().reset_index(drop=True)
    maps = permutation_maps(n_draws)
    mismatched = []
    for offset, stored in enumerate(maps):
        seed = PERMUTATION_SEED_START + offset
        permuted = permute(base, seed=seed, stratum_columns=DEFAULT_STRATUM_COLUMNS)
        permuted = permuted[permuted["permutable"]]
        regenerated = dict(zip(permuted.index.astype(int), permuted["permuted_context_prefix"]))
        if regenerated != stored:
            mismatched.append(seed)
    return {"n_draws_used": n_draws,
            "seeds": f"{PERMUTATION_SEED_START} to {PERMUTATION_SEED_START + n_draws - 1}",
            "n_draws_regenerated_identically": n_draws - len(mismatched), "mismatched_seeds": mismatched,
            "stratum_columns": PERMUTATION_STRATA, "source": str(PERMUTATIONS.relative_to(PROJECT))}


def _json_safe(value):
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return [_json_safe(item) for item in value.tolist()]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (float, np.floating)):
        value = float(value)
        return None if not math.isfinite(value) else value
    return value


def _environment() -> dict:
    import scipy
    import sklearn

    return {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
            "scipy": scipy.__version__, "scikit_learn": sklearn.__version__, "machine": platform.machine()}


# Blocks of an earlier digest that a rerun must reproduce (--compare-to). The archive validation is left out
# (its recorded cap changed) and so are matched-speed ITR and BCI-Utility (now computed at the target).
PREVIOUS_SECTIONS = ("cohort", "permutation_draws", "calibration", "prior_calibration", "curves", "matched_speed",
                     "nested", "system_speed")
PREVIOUS_UNCOMPARED_METRICS = ("itr_bits_per_min", "utility_bits_per_min")
PREVIOUS_TOLERANCE = 1e-12


def _numeric_differences(stored, computed, path: str = ""):
    """(path, |stored - computed|) for every numeric leaf of ``stored``; inf when ``computed`` lacks it."""
    if isinstance(stored, dict):
        for key, value in stored.items():
            sub = f"{path}.{key}" if path else str(key)
            if isinstance(computed, dict) and key in computed:
                yield from _numeric_differences(value, computed[key], sub)
            elif isinstance(value, (dict, list, int, float)) and not isinstance(value, bool):
                yield sub, math.inf
    elif isinstance(stored, list):
        if not isinstance(computed, list) or len(computed) != len(stored):
            yield path, math.inf
            return
        for index, (value, other) in enumerate(zip(stored, computed)):
            yield from _numeric_differences(value, other, f"{path}[{index}]")
    elif isinstance(stored, (int, float)) and not isinstance(stored, bool):
        if isinstance(computed, (int, float)) and not isinstance(computed, bool):
            yield path, abs(float(stored) - float(computed))
        else:
            yield path, math.inf


def _drop_keys(tree, keys):
    if isinstance(tree, dict):
        return {k: _drop_keys(v, keys) for k, v in tree.items() if k not in keys}
    if isinstance(tree, list):
        return [_drop_keys(v, keys) for v in tree]
    return tree


def _comparable(digest: dict) -> dict:
    """The sections an earlier digest shares with this one, in one shape.

    Curves are keyed by cell (cells 0-129 are the specified rules in both), the matched-speed target
    list is dropped (it grew), a curve's [min, max] mean flashes becomes the min/max entries, and the
    matched-speed ITR and BCI-Utility readings are dropped (they are now computed at the target).
    """
    out = {}
    for section in PREVIOUS_SECTIONS:
        value = json.loads(json.dumps(digest.get(section)))
        if section == "curves" and value:
            value = {v: {p: {c: {str(row["cell"]): row for row in rows} for c, rows in by_context.items()}
                         for p, by_context in by_prior.items()} for v, by_prior in value.items()}
        if section == "matched_speed" and value:
            for by_prior in value.values():
                for block in by_prior.values():
                    block.pop("targets_mean_flashes", None)
                    for by_curve in block.get("curve_mean_flash_range", {}).values():
                        for curve, extent in list(by_curve.items()):
                            if isinstance(extent, list):
                                by_curve[curve] = {"min_mean_flashes": extent[0], "max_mean_flashes": extent[1]}
            value = _drop_keys(value, PREVIOUS_UNCOMPARED_METRICS)
        out[section] = value
    return out


def compare_with_previous(digest: dict, settings: dict, complete: bool, path: Path | None) -> dict:
    """Every numeric value of an earlier digest (``--compare-to``) in the blocks that must not change, reproduced."""
    if path is None:
        return {"compared": False, "reason": "no --compare-to digest given"}
    if not Path(path).exists():
        raise SystemExit(f"--compare-to digest not found: {path}")
    previous = json.loads(Path(path).read_text())
    if previous.get("settings") != settings or not previous.get("complete_run") or not complete:
        return {"compared": False, "reason": "settings differ from the earlier digest"}
    differences = list(_numeric_differences(_comparable(previous), _comparable(digest)))
    worst = max(differences, key=lambda item: item[1]) if differences else ("", 0.0)
    return {"compared": True, "earlier_digest": str(path), "earlier_digest_sha256": sha256_file(Path(path)),
            "earlier_code_sha": previous.get("code_sha"), "sections": list(PREVIOUS_SECTIONS),
            "uncompared_metrics": list(PREVIOUS_UNCOMPARED_METRICS),
            "n_values": len(differences), "n_differing": int(sum(d > 0 for _, d in differences)),
            "max_abs_difference": worst[1], "worst_path": worst[0], "tolerance": PREVIOUS_TOLERANCE,
            "within_tolerance": bool(differences) and worst[1] <= PREVIOUS_TOLERANCE}


DEFINITIONS = {
    "commit": "first flash (1-based count, at least max(1, min_flashes)) at which the rule is satisfied; "
              "else the last recorded flash (capped), emitting the fused argmax there, except the neural argmax "
              "under P0 and under the neural-fallback rules P2v to P6v; a capped commit stays in every "
              "denominator",
    "rules": {
        "P0": "neural only: max neural posterior >= tau, emit the neural argmax",
        "P1": "fused: max fused posterior >= tau, emit the fused argmax",
        "P1a": "as P1 with the prior replaced by 0.9 x prior + 0.1 / 36",
        "P2": "P1 and the neural probability of the fused argmax >= tau_n",
        "P3": "P1 and neural argmax == fused argmax",
        "P4": "P1 and NCF of the fused posterior >= kappa",
        "P2v": "P2's commit condition; a selection that reaches its last recorded flash without meeting it emits "
               "the neural argmax there instead of the fused argmax",
        "P3v": "P3's commit condition with the neural fallback at the cap: the prior can hasten a commit but never "
               "override the neural argmax (no P3v commit is a reversal)",
        "P4v": "P4's commit condition with the neural fallback at the cap",
        "P5": "P1 and the neural top probability >= tau_c (a neural-confidence floor)",
        "P6": "P1 and the prior's pull D(fused || neural) <= delta bits, on probabilities floored at 1e-12, with "
              "the neural term as it enters the fusion (the beta-weighted path at beta other than 1); by "
              "Pinsker's inequality no symbol's probability moves by more than sqrt(delta x ln 2 / 2)",
        "P5v": "P5's commit condition with the neural fallback at the cap",
        "P6v": "P6's commit condition with the neural fallback at the cap",
    },
    "argmax_ties": "lowest symbol index, as authorship.attribution",
    "accuracy": "emitted symbol equals the intended symbol",
    "mean_seconds": "mean flashes x 0.25 s + 3.5 s pause; in the pause sensitivity (variant swlda8_pause) each "
                    "participant's study pause replaces 3.5 s (pause_sensitivity.measured)",
    "itr_bits_per_min": "Wolpaw ITR, N = 36, from the cell's participant-weighted accuracy and mean seconds",
    "utility_bits_per_min": "BCI-Utility (2p - 1) log2(35) / seconds for p > 0.5, else 0, same inputs",
    "lm_driven_errors_per_100": "fused emission wrong while the neural argmax at the commit flash is right, per 100 "
                                "selections (never under P0)",
    "lm_driven_errors_capped_per_100": "the LM-driven errors that were capped commits, per 100 selections; a P3 commit "
                                       "the rule triggered emits the neural argmax, so every P3 LM-driven error is capped",
    "phantom_agreements_per_100": "fused emission right while the neural argmax at the commit flash is wrong, per 100",
    "phantom_agreements_capped_per_100": "the phantom agreements that were capped commits, per 100 selections (none "
                                         "for P2v to P6v, whose capped commits emit the neural argmax)",
    "prior_hastened_share": "share of selections committed (not capped) at a flash where the fused top "
                            "probability is >= tau while the neural top probability is < tau",
    "non_reversal_share_among_hastened": "per participant, prior-hastened commits whose emission equals the neural "
                                         "argmax over its prior-hastened commits, averaged over participants with "
                                         "at least one (participants with none are left out, not counted as zero)",
    "mean_ncf_at_commit": "NCF of the fused posterior in force at the commit flash (1 under P0), mean where defined",
    "cost_weighted_error_per_100_w": "100 x (errors that are not LM-driven + w x LM-driven errors) / selections",
    "reversal_share": "emission differs from the neural argmax at the commit flash",
    "capped_share": "no flash satisfied the rule; committed at the last recorded flash",
    "participant_weighting": "mean over participants of each participant's mean over its selections",
    "permuted_context": "first 20 stored stratified draws of Table S29 (seeds 0 to 19); each selection's outcomes "
                        "averaged over the draws before aggregation; same prior temperature as the true context",
    "matched_speed": "each rule's curve over tau (per tau_n for P2 and P2v, per kappa for P4 and P4v, per tau_c for "
                     "P5 and P5v, per delta for P6 and P6v) read at mean "
                     "flashes 20, 30, 45, 60, 75 and 90 by linear interpolation; no extrapolation: a target outside a "
                     "curve's range of mean flashes (curve_mean_flash_range: min, max and each target's status) is "
                     "not reached and its value is null; on a flat stretch (several thresholds at the same mean "
                     "flashes) the lowest threshold reaching the target is read; ITR and BCI-Utility are not "
                     "interpolated but computed from the interpolated accuracy and the target's seconds (target x "
                     "0.25 + the pause); contrasts are paired (same bootstrap participants), recomputed with the "
                     "interpolation in every replicate: every curve minus P1, P1 minus P0, and each neural-fallback "
                     "curve minus its fused-fallback twin",
    "matched_speed_conditioning": "a bootstrap replicate whose resampled curve (or, for a contrast, either curve) does "
                                  "not reach the target has no reading and is dropped, so a matched-speed interval is "
                                  "conditional on the replicates that reach the target; replicates_used counts them "
                                  "and reliable is true when the estimate is defined and replicates_used is at least "
                                  "95% of the replicates (1,900 of 2,000); nested intervals always use every replicate",
    "nested": "participants dealt into 5 folds (shuffled with seed 0); for each rule the parameters with the highest "
              "BCI-Utility over the training folds' participants are chosen and the held-out participants are read "
              "there; metrics pool every participant at its own fold's choice; inside every bootstrap replicate the "
              "folds are dealt again over the drawn participants (copies of a participant share a fold) and the "
              "choice is redone. true_choice_on_permuted: chosen under true context, read under permuted context",
    "nested_calibration_note": "the neural and prior temperatures of a training participant are themselves held out "
                               "from that participant but may include the held-out participant's rows; the choice "
                               "never reads the held-out participant's outcomes",
    "beta": "fusion exponent on the neural evidence: the replay runs on n^beta / sum(n^beta), so P0 at that "
            "exponent stops on it and P1 fuses it with the prior (log-linear fusion with exponent beta)",
    "system_speed": "footprints come from this replay (swlda8, static collection, 2,196 selections, held-out per-bin "
                    "neural calibration, P1 and P0 at tau 0.9 and the same beta): flashes saved, extra LM-driven "
                    "errors under permuted context (P1 minus P0, which has none) and LM-driven errors permuted "
                    "minus true; the predictors (mean prior share, reversal rate, mean fused-minus-neural top-p) "
                    "come from system_copy_spelling of the measure comparison digest: all 3,373 selections of the "
                    "full cohort, single-shot posteriors under that digest's own held-out calibration",
    "archive_validation": "simulated neural-only stopping at 0.9 on the raw online swlda8 posterior of StudyF Static; "
                          "with the decision lag a stop at flash t is recorded as min(t + 3, 127) and a selection "
                          "that never crosses as 127, the recorded count of archived StudyF Dyn selections at the cap",
}


STRICT_DEFINITIONS = {
    "strict_nesting": "every temperature that builds a participant's features is fitted without the outer-test "
                      "participants of the outer fold that reads it: for outer fold k (the folds of the nested "
                      "choice, participants dealt with seed 0) the neural partial-flash temperatures are fitted on "
                      "the replay's participants outside fold k and the prior temperature on every cohort "
                      "participant outside fold k (participants outside the replay are in no outer fold and train "
                      "every fold); a training participant's own rows take the temperatures of an inner "
                      "participant-grouped 5-fold cross-fit over the training participants, and fold k's "
                      "participants take those fitted on every training participant. One partition throughout: "
                      "calibration, choice and reading use the same outer folds",
    "nested": "for each outer fold k and rule, the parameters with the highest BCI-Utility over the training "
              "participants replayed with fold k's calibration are chosen and read on fold k's participants "
              "replayed with the same calibration; metrics pool every participant at its own fold's choice. Fixed "
              "folds: in every bootstrap replicate a drawn participant keeps its outer fold, because each fold's "
              "calibration is fitted once on that fold's training participants. true_choice_on_permuted: chosen "
              "under true context, read under permuted context",
    "nested_calibration_note": "no temperature applied to a training participant's rows was fitted on an outer-test "
                               "participant's rows, and the choice never reads the outer-test participants' outcomes",
    "nested_stored_calibration_fixed_folds": "the same fixed-fold reading on the stored calibration (cross-fitted "
                                             "once on the full cohort before the outer split); its point estimates "
                                             "equal the stored digest's, and its intervals differ from the stored "
                                             "ones only by the bootstrap scheme (fixed folds instead of folds dealt "
                                             "again in every replicate)",
    "matched_speed_calibration": "matched speed has no outer split; here every participant is read at its own outer "
                                 "fold's calibration (temperatures fitted on the other four outer folds' "
                                 "participants), so a change from the stored reading reflects the calibration "
                                 "partition only",
    "archive_validation": "unchanged by construction (the raw online posterior, no temperature); recomputed as "
                          "stored",
    "not_rerun": {
        "curves": "per-cell curves are not stored here; the matched-speed readings and curve ranges are",
        "system_speed": "P0 and P1 at tau 0.9 across priors and fusion exponents: no outer split and no choice, "
                        "so strict nesting does not apply",
    },
}


def stored_point_check(stored_digest: dict, results: dict) -> dict:
    """Every nested point estimate of the stored digest against the stored calibration replayed here."""
    differences = []
    for (variant, model), out in results.items():
        stored_scopes = stored_digest.get("nested", {}).get(variant, {}).get(model, {}).get("scopes", {})
        for scope, by_key in stored_scopes.items():
            mine = out["stored_scheme_point_estimates"].get(scope, {})
            for key, by_metric in by_key.items():
                for metric, block in by_metric.items():
                    path = f"nested.{variant}.{model}.scopes.{scope}.{key}.{metric}.estimate"
                    value = mine.get(key, {}).get(metric)
                    estimate = block.get("estimate") if isinstance(block, dict) else None
                    if estimate is None and (value is None or not np.isfinite(value)):
                        differences.append((path, 0.0))
                    elif estimate is None or value is None or not np.isfinite(value):
                        differences.append((path, math.inf))
                    else:
                        differences.append((path, abs(float(estimate) - float(value))))
    worst = max(differences, key=lambda item: item[1]) if differences else ("", 0.0)
    return {"n_values": len(differences), "n_differing": int(sum(d > PREVIOUS_TOLERANCE for _, d in differences)),
            "max_abs_difference": worst[1], "worst_path": worst[0], "tolerance": PREVIOUS_TOLERANCE,
            "within_tolerance": bool(differences) and worst[1] <= PREVIOUS_TOLERANCE}


def strict_main(args, settings: dict, variants: list, models: list, pinned_environment, threads: dict,
                started: float) -> None:
    """--strict-nesting: every grid task under strictly nested calibration, written to the strict digest."""
    complete = (args.participants is None and args.replicates == N_BOOTSTRAP and args.draws == N_PERMUTED_DRAWS
                and variants == list(VARIANTS) and models == list(PRIORS))
    positions = static_rows(settings)
    static = _baseline().iloc[positions]
    _log(f"strict nesting: {len(positions)} static selections, {static[CLUSTER].nunique()} participants")
    draws_check = verify_permutation_draws(args.draws)
    pauses = measure_pauses(settings) if any(VARIANTS[v]["pause"] == STUDY_PAUSE for v in variants) else None
    task_settings = {**settings, "pauses": pauses}
    if args.time_folds is not None:
        folds = [int(value) for value in args.time_folds.split(",") if value.strip()]
        for variant in variants:
            for model in models:
                _, key, timing, seconds = strict_grid_task(variant, model, task_settings, folds_only=folds)
                _log(f"timing {key}: {json.dumps(timing)} ({seconds:.0f} s)")
        return
    results, archive, task_seconds = {}, None, []
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=context) as pool:
        futures = [pool.submit(strict_grid_task, v, m, task_settings) for m in models for v in variants]
        futures.append(pool.submit(archive_task, task_settings))
        for n_done, future in enumerate(as_completed(futures), start=1):
            kind, key, out, seconds = future.result()
            task_seconds.append(seconds)
            if kind == "strict_grid":
                results[key] = out
            else:
                archive = out
            _log(f"{n_done}/{len(futures)} {kind} {key if key is not None else ''} ({seconds:.0f} s)")
    results = {(v, m): results[(v, m)] for m in models for v in variants}
    matched, nested, nested_stored, calibration = {}, {}, {}, {}
    for (variant, model), out in results.items():
        matched.setdefault(variant, {})[model] = {"targets_mean_flashes": list(MATCHED_FLASHES),
                                                  "curve_mean_flash_range": out["curve_mean_flash_range"],
                                                  **out["matched"]}
        nested.setdefault(variant, {})[model] = {"scopes": out["nested"],
                                                 "choices_true_context": out["nested_choices_true_context"]}
        nested_stored.setdefault(variant, {})[model] = {"scopes": out["nested_stored_calibration"]}
        calibration.setdefault(variant, {})[model] = {"outer_folds": out["outer_folds"],
                                                      "by_fold": out["calibration_by_fold"],
                                                      "stored_prior_calibration": out["prior_calibration_stored"]}
    stored_path = args.compare_to or (PROJECT / "results" / "digests" / DIGEST.name)
    comparable = args.participants is None and args.draws == N_PERMUTED_DRAWS and Path(stored_path).exists()
    if comparable:
        reproduction = {"compared": True, "stored_digest": Path(stored_path).name,
                        "stored_digest_sha256": sha256_file(Path(stored_path)),
                        **stored_point_check(json.loads(Path(stored_path).read_text()),
                                             {key: _json_safe(out) for key, out in results.items()})}
    else:
        reproduction = {"compared": False, "reason": "participant subset, other permutation draws or no stored digest"}
    stacks_gap = max(out["prior_stacks_reproduced_max_abs_difference"] for out in results.values())
    denominators = all(out["every_selection_in_every_denominator"] for out in results.values())
    draws_ok = not draws_check["mismatched_seeds"]
    by_cell = static.groupby(["study", "condition"]).agg(n_selections=(CLUSTER, "size"),
                                                         n_participants=(CLUSTER, "nunique"))
    inputs = ([INTERMEDIATE / f"flash_{d}.parquet" for d in DECODERS] + [selections_path(d) for d in DECODERS]
              + [PRIORS_TABLE, PERMUTATIONS])
    participants = sorted(static[CLUSTER].unique(), key=str)
    digest = {
        "description": "Dynamic-stopping replay with strictly nested calibration: the nested and matched-speed "
                       "readings of the stored digest, every outer fold calibrated on its training participants only",
        **code_provenance(),
        "environment": _environment(),
        "environment_pinned": pinned_environment,
        "blas_threads": threads,
        "workers": args.workers,
        "complete_run": complete,
        "settings": settings,
        "inputs_sha256": {str(path.relative_to(PROJECT)): sha256_file(path) for path in inputs},
        "bootstrap": {"replicates": args.replicates, "seed": SEED, "cluster": CLUSTER,
                      "weighting": "participant-weighted (mean of participant means)",
                      "folds": "fixed: a drawn participant keeps its outer fold in every replicate"},
        "design": {
            "decoders": {name: VARIANTS[name] for name in variants},
            "primary_variant": PRIMARY_DECODER, "priors": models, "reference_prior": PRIMARY_PRIOR,
            "contexts": list(CONTEXTS), "tau_grid": list(TAU_GRID), "tau_n_grid": list(TAU_N_GRID),
            "kappa_grid": list(KAPPA_GRID), "tau_c_grid": list(TAU_C_GRID), "delta_grid": list(DELTA_GRID),
            "n_cells": len(rules_grid()), "rules": list(GRID_RULES), "matched_mean_flashes": list(MATCHED_FLASHES),
            "nested_folds": N_FOLDS, "nested_seed": NESTED_SEED,
            "outer_fold_of_participant": {str(p): f for p, f in outer_fold_map(participants).items()},
            "inner_folds": N_FOLDS, "flashes_per_bin": FLASHES_PER_BIN,
            "stored_digest": DIGEST.name,
        },
        "definitions": {**DEFINITIONS, **STRICT_DEFINITIONS},
        "cohort": {
            "n_static_selections": int(len(static)), "n_participants": int(static[CLUSTER].nunique()),
            "by_study_condition": {f"{s}_{c}": {k: int(v) for k, v in row.items()}
                                   for (s, c), row in by_cell.iterrows()},
        },
        "permutation_draws": draws_check,
        "pause_sensitivity": None if pauses is None else {"variant": "swlda8_pause",
                                                          "common_pause_seconds": PAUSE_SECONDS, "measured": pauses},
        "calibration": calibration,
        "matched_speed": matched,
        "nested": nested,
        "nested_stored_calibration_fixed_folds": nested_stored,
        "archive_validation": archive,
        "checks": {
            "stored_calibration_reproduces_stored_nested_point_estimates": reproduction,
            "prior_stacks_from_stored_temperatures_max_abs_difference": stacks_gap,
            "every_selection_in_every_denominator": denominators,
            "permutation_draws_regenerate": draws_ok,
            "outer_test_participants_never_fitted": True,
        },
        "task_seconds_total": round(float(sum(task_seconds)), 1),
        "seconds": round(time.time() - started, 1),
    }
    safe = _json_safe(digest)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Compact separators: the strict digest holds every matched-speed curve of the 390-cell grid.
    args.output.write_text(json.dumps(safe, separators=(",", ":"), allow_nan=False) + "\n")
    _log(f"wrote {args.output} in {digest['seconds']} s; stored point estimates: {reproduction}")
    failures = [name for name, ok in (("prior stacks", stacks_gap == 0.0), ("denominators", denominators),
                                      ("permutation draws", draws_ok),
                                      ("stored point estimates", reproduction.get("within_tolerance", True)))
                if not ok]
    if failures:
        raise SystemExit(f"checks failed: {failures}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--replicates", type=int, default=N_BOOTSTRAP)
    parser.add_argument("--draws", type=int, default=N_PERMUTED_DRAWS)
    parser.add_argument("--participants", type=int, default=None, help="evenly spaced subset (smoke runs)")
    parser.add_argument("--variants", default=",".join(VARIANTS))
    parser.add_argument("--priors", default=",".join(PRIORS))
    parser.add_argument("--system-priors", default=None, help="comma-separated subset (default: every non-uniform prior)")
    parser.add_argument("--output", type=Path, default=None,
                        help=f"default {DIGEST.relative_to(PROJECT)} ({STRICT_DIGEST.relative_to(PROJECT)} with "
                             "--strict-nesting)")
    parser.add_argument("--compare-to", type=Path, default=None,
                        help="earlier digest whose curves, matched speed (except ITR and utility), nested, "
                             "calibration and system blocks this run must reproduce; with --strict-nesting, the "
                             "stored digest whose nested point estimates the stored calibration must reproduce")
    parser.add_argument(OVERRIDE_FLAG, action="store_true",
                        help="write the digest from an environment other than the pinned one (recorded in it)")
    parser.add_argument("--strict-nesting", action="store_true",
                        help="strictly nested calibration for every outer fold; writes the strict digest")
    parser.add_argument("--time-folds", default=None,
                        help="with --strict-nesting: replay only these outer folds of one variant and prior "
                             "(comma-separated) and print the seconds, for a run-time estimate; writes nothing")
    args = parser.parse_args()
    # Before anything else: a strict rerun never takes the stored digest's name.
    args.output = digest_output(args.output, args.strict_nesting)
    # Before anything is computed or written: the stored digest comes from the pinned environment, and the
    # calibrated frames it rests on drift in newer releases of these libraries.
    pinned_environment = require_pinned_environment(allow=args.allow_unpinned_environment)
    if not 1 <= args.workers <= 4:
        raise SystemExit("use 1 to 4 worker processes")
    threads = {name: os.environ.get(name) for name in BLAS_VARIABLES}
    if any(value != "1" for value in threads.values()):
        raise SystemExit(f"set every BLAS thread variable to 1 before running: {threads}")
    if args.draws < 1:
        raise SystemExit("--draws must be at least 1")
    started = time.time()
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    models = [m.strip() for m in args.priors.split(",") if m.strip()]
    if set(variants) - set(VARIANTS) or set(models) - set(PRIORS) or not variants or not models:
        raise SystemExit(f"variants from {list(VARIANTS)}, priors from {list(PRIORS)}")
    all_priors = sorted(pd.read_parquet(PRIORS_TABLE, columns=["prior_model"])["prior_model"].unique())
    non_uniform = [m for m in all_priors if m != UNIFORM_PRIOR]
    system_models = non_uniform if args.system_priors is None else [
        m.strip() for m in args.system_priors.split(",") if m.strip()]
    if set(system_models) - set(non_uniform):
        raise SystemExit("system priors must be non-uniform priors of priors.parquet")
    measure_digest = json.loads(MEASURE_DIGEST.read_text())
    copy_spelling = measure_digest["system_copy_spelling"]
    settings = {"replicates": args.replicates, "draws": args.draws, "participants": args.participants}
    complete = (args.participants is None and args.replicates == N_BOOTSTRAP and args.draws == N_PERMUTED_DRAWS
                and variants == list(VARIANTS) and models == list(PRIORS) and system_models == non_uniform)

    if args.strict_nesting:
        strict_main(args, settings, variants, models, pinned_environment, threads, started)
        return
    positions = static_rows(settings)
    baseline = _baseline()
    static = baseline.iloc[positions]
    _log(f"{len(positions)} static selections, {static[CLUSTER].nunique()} participants")
    draws_check = verify_permutation_draws(args.draws)
    _log(f"permutation draws regenerated identically: {draws_check['n_draws_regenerated_identically']}/{args.draws}")

    pauses = None
    if any(VARIANTS[v]["pause"] == STUDY_PAUSE for v in variants):
        pauses = measure_pauses(settings)
        _log("measured pauses: " + ", ".join(f"{k} {v['median_pause_seconds']:.3f} s" for k, v in pauses.items()))
    task_settings = {**settings, "pauses": pauses}

    results = {"grid": {}, "system": {}, "archive": None}
    task_seconds = []
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=context) as pool:
        futures = [pool.submit(grid_task, v, m, task_settings) for m in models for v in variants]
        futures += [pool.submit(system_task, m, task_settings) for m in system_models]
        futures.append(pool.submit(archive_task, task_settings))
        for n_done, future in enumerate(as_completed(futures), start=1):
            kind, key, out, seconds = future.result()
            task_seconds.append(seconds)
            if kind == "grid":
                results["grid"][key] = out
            elif kind == "system":
                results["system"][key] = out
            else:
                results["archive"] = out
            _log(f"{n_done}/{len(futures)} {kind} {key if key is not None else ''} ({seconds:.0f} s)")

    curves, matched, nested, calibration, prior_calibration, checks_engine = {}, {}, {}, {}, {}, {}
    checks_p3v = {}
    denominators = True
    for variant in variants:
        curves[variant], matched[variant], nested[variant] = {}, {}, {}
        for model in models:
            out = results["grid"][(variant, model)]
            curves[variant][model] = out["curves"]
            matched[variant][model] = {"targets_mean_flashes": list(MATCHED_FLASHES),
                                       "curve_mean_flash_range": out["curve_mean_flash_range"], **out["matched"]}
            nested[variant][model] = {"scopes": out["nested"], "choices_true_context": out["nested_choices_true_context"]}
            calibration[variant] = out["path_record"]
            prior_calibration[model] = out["prior_calibration"]
            checks_engine[f"{variant}|{model}"] = out["engine_check"]
            checks_p3v[f"{variant}|{model}"] = out["p3v_check"]
            denominators &= out["every_selection_in_every_denominator"]
    system_rows = [row for model in system_models for row in results["system"][model]]
    system = system_speed(system_rows, copy_spelling, n_replicates=args.replicates)

    # The system replay at beta 1 must reproduce the curves' P0 and P1 at tau 0.9 for the grid priors.
    curve_gap = 0.0
    if PRIMARY_DECODER in variants:
        for model in models:
            if model not in system_models:
                continue
            frame = {c: pd.DataFrame(curves[PRIMARY_DECODER][model][c]) for c in CONTEXTS}
            row = next(r for r in system["cells"] if r["prior_model"] == model and r["beta"] == 1.0)

            def at(context: str, rule: str, column: str) -> float:
                block = frame[context]
                return float(block[(block["rule"] == rule) & (block["tau"] == SYSTEM_TAU)][column].iloc[0])

            pairs = [(row["p0_mean_flashes"], at("true", "P0", "mean_flashes")),
                     (row["p1_mean_flashes"], at("true", "P1", "mean_flashes")),
                     (row["p1_accuracy"], at("true", "P1", "accuracy")),
                     (row["lm_driven_errors_per_100_true"], at("true", "P1", "lm_driven_errors_per_100")),
                     (row["lm_driven_errors_per_100_permuted"], at("permuted", "P1", "lm_driven_errors_per_100"))]
            curve_gap = max(curve_gap, max(abs(a - b) for a, b in pairs))

    engine_ok = all(check["n_mismatched"] == 0 for check in checks_engine.values())
    draws_ok = not draws_check["mismatched_seeds"]
    p3v_ok = all(value == 0.0 for check in checks_p3v.values() for context in check.values()
                 for value in context.values())
    checks = {
        "p3v_never_reverses": checks_p3v,
        "p3v_reversals_and_lm_driven_errors_all_zero": p3v_ok,
        "engine_vs_replay_selection": checks_engine,
        "engine_matches_replay_selection": engine_ok,
        "every_selection_in_every_denominator": denominators,
        "system_beta_1_vs_curves_max_abs_difference": curve_gap,
        "permutation_draws_regenerate": draws_ok,
    }
    by_cell = static.groupby(["study", "condition"]).agg(n_selections=(CLUSTER, "size"),
                                                         n_participants=(CLUSTER, "nunique"))
    inputs = ([INTERMEDIATE / f"flash_{d}.parquet" for d in DECODERS] + [selections_path(d) for d in DECODERS]
              + [PRIORS_TABLE, PERMUTATIONS, MEASURE_DIGEST])
    digest = {
        "description": "Dynamic-stopping replay of stopping rules on recorded flash sequences (static collection)",
        **code_provenance(),
        "environment": _environment(),
        "environment_pinned": pinned_environment,
        "blas_threads": threads,
        "workers": args.workers,
        "complete_run": complete,
        "settings": settings,
        "inputs_sha256": {str(path.relative_to(PROJECT)): sha256_file(path) for path in inputs},
        "bootstrap": {"replicates": args.replicates, "seed": SEED, "cluster": CLUSTER,
                      "weighting": "participant-weighted (mean of participant means)"},
        "design": {
            "decoders": {name: VARIANTS[name] for name in variants},
            "primary_variant": PRIMARY_DECODER,
            "priors": models,
            "reference_prior": PRIMARY_PRIOR,
            "contexts": list(CONTEXTS),
            "tau_grid": list(TAU_GRID), "tau_n_grid": list(TAU_N_GRID), "kappa_grid": list(KAPPA_GRID),
            "tau_c_grid": list(TAU_C_GRID), "delta_grid": list(DELTA_GRID),
            "n_cells": len(rules_grid()),
            "rules": list(GRID_RULES),
            "neural_fallback_twins": NEURAL_FALLBACK,
            "seconds_per_flash": SECONDS_PER_FLASH, "pause_seconds": PAUSE_SECONDS, "n_symbols": N_SYMBOLS,
            "matched_mean_flashes": list(MATCHED_FLASHES), "cost_weights": list(COST_WEIGHTS),
            "nested_folds": N_FOLDS, "nested_seed": NESTED_SEED,
            "nested_fold_of_participant": {str(p): int(f) for p, f in zip(
                sorted(static[CLUSTER].unique()),
                _fold_assignment(sorted(static[CLUSTER].unique()), N_FOLDS, NESTED_SEED))},
            "partial_flash_calibration": f"held-out participant temperatures per {FLASHES_PER_BIN}-flash bin, "
                                         f"{N_FOLDS} participant-grouped folds",
            "prior_calibration": "held-out t_lm_used of calibration.calibrated_fusion_frame on the full cohort "
                                 "(5 participant-grouped folds), applied to true and permuted contexts alike",
        },
        "definitions": DEFINITIONS,
        "cohort": {
            "n_static_selections": int(len(static)), "n_participants": int(static[CLUSTER].nunique()),
            "by_study_condition": {f"{s}_{c}": {k: int(v) for k, v in row.items()}
                                   for (s, c), row in by_cell.iterrows()},
            "excluded": "dynamic-stopping conditions (StudyF Dyn/DynBigram, StudyN Dry/Wet): recordings end at the "
                        "online stop",
        },
        "permutation_draws": draws_check,
        "pause_sensitivity": None if pauses is None else {
            "variant": "swlda8_pause",
            "common_pause_seconds": PAUSE_SECONDS,
            "method": "per study, the median over its static-collection Test runs of the time from the last flash "
                      "onset of one selection to the first flash onset of the next within a run (StimulusBegin "
                      "rising edges inside PhaseInSequence == 2 stretches of the EDF), minus the 0.25 s onset "
                      "asynchrony; each participant takes its study's pause in mean seconds, ITR, BCI-Utility and "
                      "the nested BCI-Utility choice",
            "measured": pauses,
        },
        "calibration": calibration,
        "prior_calibration": prior_calibration,
        "curves": curves,
        "matched_speed": matched,
        "nested": nested,
        "archive_validation": results["archive"],
        "system_speed": system,
        "checks": checks,
        "task_seconds_total": round(float(sum(task_seconds)), 1),
        "seconds": round(time.time() - started, 1),
    }
    safe = _json_safe(digest)
    previous = compare_with_previous(safe, settings, complete, args.compare_to)
    safe["checks"]["previous_digest_reproduced"] = previous
    previous_ok = previous.get("within_tolerance", True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(safe, indent=1, allow_nan=False) + "\n")
    _log(f"wrote {args.output} in {digest['seconds']} s; previous digest: {previous}")
    failures = [name for name, ok in (("engine", engine_ok), ("denominators", denominators),
                                      ("system vs curves", curve_gap <= 1e-12), ("permutation draws", draws_ok),
                                      ("P3v reversals", p3v_ok), ("previous digest", previous_ok))
                if not ok]
    if failures:
        raise SystemExit(f"checks failed: {failures}")


if __name__ == "__main__":
    main()
