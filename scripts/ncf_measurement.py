"""Measurement properties of the prior share (1 - NCF) beside simpler label-free measures.

(A) Completeness of the head-to-head: fused-posterior entropy and fused margin as single signals
    for the four outcomes of measure_comparison, with the same bootstrap and orientation.
(B) Reliability: split-half (odd and even positions in recorded order within each participant),
    Spearman-Brown corrected Pearson r across participants, with a random-split sensitivity check.
(C) Sensitivity to differences between systems: paired per-participant differences between the
    reference prior and every other non-uniform prior (beta 1), and between fusion exponents 0.5 or
    2 and 1 (reference prior); standardized effect, detection by bootstrap CI, participants needed.
(D) The label-free property, stated in the digest definitions.

Frames are measure_comparison's (reference_frame, split_flash_frame) and its system-row machinery,
for the logistic decoder and the headline decoder (swlda8). Intervals use run_stats.cluster_bootstrap's
participant draws (2,000 replicates, seed 20260726). Writes output/ncf_measurement_digest.json.

Usage: python scripts/ncf_measurement.py [--workers 2]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import re
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, nct, rankdata, spearmanr
from scipy.stats import t as student_t
from sklearn.metrics import average_precision_score, roc_auc_score

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "scripts"))

from authorship.attribution import PROBABILITY_FLOOR  # noqa: E402
from authorship.calibration import calibrated_fusion_frame  # noqa: E402
from authorship.grid import symbol_index  # noqa: E402
from authorship.measures import (  # noqa: E402
    CONCERN_SIGN,
    fuse_rows,
    prior_share_variants,
    replicate_draws,
    replicate_rows_and_groups,
    split_sequence_posteriors,
)
from decoder_validity import _clean  # noqa: E402
from authorship.provenance import code_provenance, sha256_file  # noqa: E402
from dynamic_stopping import SYSTEM_FOOTPRINTS, SYSTEM_PREDICTORS  # noqa: E402
from measure_comparison import (  # noqa: E402
    OUTCOMES,
    SPLIT_OUTCOME,
    UNIFORM_PRIOR,
    VALIDITY_DIGEST,
    _calibrated_signal_frame,
    _interval,
    _load_selections,
    _stack,
    reference_frame,
    split_flash_frame,
)
from run_stats import (  # noqa: E402
    BETA_GRID,
    CLUSTER,
    INTERMEDIATE,
    N_BOOTSTRAP,
    OUTPUT,
    PRIMARY_PRIOR,
    SEED,
    calibrated_attribution_frame,
    calibrated_fusion_exponent_points,
    cluster_bootstrap,
    full_prior_frame,
    participant_mean,
)

DIGEST = OUTPUT / "ncf_measurement_digest.json"
MEASURE_DIGEST = PROJECT / "results" / "digests" / "measure_comparison_digest.json"
NEW_SIGNAL_SIGN = {"fused_entropy_bits": 1, "fused_margin": -1}
ALL_SIGNAL_SIGN = {**CONCERN_SIGN, **NEW_SIGNAL_SIGN}
ORDER_COLUMNS = ["session_id", "relative_path", "trial_number"]
# Measures of (B) and (C): column of system_selection_measures -> reported name.
MEASURES = {
    "prior_share": "prior_share",
    "reversal": "disagreement_rate",
    "fused_minus_neural_top_p": "mean_fused_minus_neural_top_p",
    "neural_top_p": "mean_neural_top_p",
    "neural_entropy_bits": "mean_neural_entropy_bits",
    "phantom": "phantom_rate",
    "capture": "capture_rate",
    "fused_entropy_bits": "mean_fused_entropy_bits",
    "prior_entropy_bits": "mean_prior_entropy_bits",
}
LABEL_FREE = ("prior_share", "reversal", "fused_minus_neural_top_p", "neural_top_p", "neural_entropy_bits",
              "fused_entropy_bits", "prior_entropy_bits", "prior_share_tempered")
LABELLED = ("phantom", "capture")
NEURAL_ONLY = ("neural_top_p", "neural_entropy_bits")
# Constant across systems by construction: across priors only the neural measures; across fusion
# exponents also the calibrated prior entropy (the prior does not depend on the exponent).
CONSTANT_ACROSS_PRIORS = NEURAL_ONLY
CONSTANT_ACROSS_EXPONENTS = NEURAL_ONLY + ("prior_entropy_bits",)
# The tempered-reference prior share equals prior_share at beta 1, so it differs only across exponents.
EXPONENT_MEASURES = {**MEASURES, "prior_share_tempered": "prior_share_tempered"}
STATS_DIGEST = PROJECT / "results" / "digests" / "stats_digest.json"
SYSTEM_COLUMNS = {"prior_share": "mean_prior_share", "reversal": "reversal_rate",
                  "fused_minus_neural_top_p": "mean_fused_minus_neural_top_p", "phantom": "phantom_rate",
                  "capture": "capture_rate"}
OTHER_BETAS = (0.5, 2.0)
N_RANDOM_SPLITS = 200
MIN_SELECTIONS_FOR_SPLIT = 2
Z_ALPHA, Z_POWER = 1.96, 0.8416
ALPHA, POWER = 0.05, 0.80
CHECK_TOLERANCE = 1e-12
_UNIFORM_ROW = np.full(36, 1.0 / 36)
N_SYMBOLS_GRID = 36

DEFINITIONS_VERBATIM = """The neural contribution fraction as a measurement, tested on the properties a measurement needs against simpler measures that are also label-free (computable when the intended message is unknown, unlike phantom agreement and capture). Logistic and SWLDA, reference prior, calibrated beta 1, 3,373 selections, 47 participants unless stated.
  (A) Single signals: fused-posterior entropy (bits) and fused margin for the four outcomes of measure_comparison.py, with contrasts against prior share (same bootstrap).
  (B) Reliability: per-participant split-half reliability (selections in recorded order, odd vs even, and contiguous halves; Spearman-Brown corrected Pearson r across participants), participant-cluster bootstrap CIs and paired differences prior share minus each; measures: prior share, disagreement rate, mean fused-minus-neural top-p, mean neural top-p, mean neural entropy, mean fused entropy and calibrated prior entropy (label-free); phantom rate, capture rate (labelled). Sensitivity: mean over 200 random half-splits (seed 20260726).
  (C) Sensitivity to differences between systems: for each of the 23 non-reference non-uniform priors against the reference prior, and fusion exponents 0.5 and 2 against 1 (reference prior), per-participant paired differences of each measure; standardized effect d = mean/SD of participant differences; number of comparisons whose participant-cluster bootstrap 95% CI of the participant-weighted difference excludes 0; participants needed for 80% power at two-sided 0.05 from d. Summary per measure: comparisons detected (of 23), median |d|, median participants needed. Neural top-p and entropy are identical across priors by construction (d = 0).
  (D) System level: across the 120 (prior x beta) cells for SWLDA, Spearman of tempered prior share, untempered prior share, reversal rate, mean fused entropy and mean fused-minus-neural top-p with the three footprints of dynamic_stopping_digest.system_speed (flashes saved; errors driven by the language model under permuted context; permuted-minus-true difference), bootstrap over priors, paired differences tempered prior share minus each; also within one exponent, for the prior alone, and for the other rules and thresholds.
  Tempered prior share uses the neural posterior raised to the fusion exponent and renormalized as reference; it equals prior share at exponent 1. The label-free property is stated, not tested."""

LABEL_FREE_STATEMENT = (
    "Label-free means computable during use, without the intended character, once the temperatures are "
    "calibrated; the calibration temperatures were fitted on labelled selections of other participants "
    "(participant-grouped held-out folds). Prior share (untempered and tempered), disagreement, "
    "fused-minus-neural top-p, fused entropy, calibrated prior entropy and neural confidence (neural top-p, "
    "neural entropy) are label-free in this sense; phantom agreement and prior capture are not, because both "
    "compare an argmax with the intended character.")
OUTCOME_LABEL_STATUS = {
    "fused_error": "labelled: the emitted symbol is compared with the intended character",
    "prior_capture": "labelled: needs the intended character",
    "phantom_agreement": "labelled: needs the intended character",
    "split_flash_contradiction": "label-free: compares the decoder's own two halves of the flashes",
}
PRIOR_ENTROPY_DEFINITION = (
    "Calibrated prior entropy (bits): entropy of the language-model prior for the selection's context after "
    "its held-out temperature. It is a property of the prior alone: it never reads the EEG, so it is identical "
    "for every decoder (asserted), and for a given context it differs between participants only through the "
    "held-out fold temperature. It describes the language model, not the model's influence on a user's "
    "decisions.")
TEMPERED_DEFINITION = (
    "prior_share_tempered: the prior share measured against the neural posterior raised to the fusion exponent "
    "and renormalized, n^beta / sum(n^beta) (computed as the neural posterior fused with a uniform prior at that "
    "exponent), instead of the untempered neural posterior. At beta = 1 the reference is the neural posterior "
    "itself, so it equals prior_share exactly (asserted). With a uniform prior it is 0 at every exponent up to "
    "floating-point rounding, while the untempered prior share is not (uniform_prior_check).")
PARTICIPANTS_NEEDED_NOTE = (
    "Participants needed come from a replay on identical EEG: both systems are scored on the same recorded "
    "selections, so the paired differences contain no session-to-session or new-user variability. Primary: "
    "smallest n with paired (one-sample) t-test power >= 0.80 at two-sided 0.05 from the noncentral t "
    "distribution (scipy); the normal approximation ((1.96 + 0.8416) / |d|)^2 is kept, labelled normal_approx.")
# D: system-level predictors across the prior x beta cells of dynamic_stopping's system_speed.
DYNAMIC_DIGEST = PROJECT / "results" / "digests" / "dynamic_stopping_digest.json"
D_PREDICTORS = {"prior_share_tempered": "mean_prior_share_tempered", "prior_share": "mean_prior_share",
                "reversal": "reversal_rate", "fused_entropy_bits": "mean_fused_entropy_bits",
                "fused_minus_neural_top_p": "mean_fused_minus_neural_top_p"}
D_PREDICTOR_NAMES = tuple(D_PREDICTORS.values())
D_REFERENCE = "mean_prior_share_tempered"
D_RESAMPLING = "priors with replacement, every fusion exponent of a drawn prior together"
# Rule sensitivity: the replay settings of the stored dynamic-stopping digest.
RULE_SET = ("P1", "P2", "P3")
RULE_TAUS = (0.8, 0.9, 0.95, 0.99)
P2_TAU_N = 0.3
REPLAY_SETTINGS = {"replicates": N_BOOTSTRAP, "draws": 20, "participants": None, "pauses": None}

# Keys of the earlier digest renamed in this version (values unchanged) and paths changed by design.
RENAMED_KEYS = {"participants_needed_80_power": "participants_needed_80_power_normal_approx",
                "median_participants_needed": "median_participants_needed_normal_approx"}
CHANGED_BY_DESIGN = (
    r"^/code_sha$", r"^/code_dirty", r"^/code_files_sha256", r"^/environment/", r"(^|/)seconds$", r"^/definitions_verbatim$",
    r"^/label_free_statement$", r"^/implementation_notes/",
    r"/C_sensitivity/summary/[^/]+/exponents/median_",
    # The earlier digest's record of its own comparison is replaced by this run's record.
    r"^/checks/earlier_digest_values_unchanged/",
    # This version extends the description to the sign-aware differences.
    r"^/D_system_level/paired_differences$",
)
SPLIT_LABELS = {
    "internal_consistency": "interleaved odd/even positions within each participant's recorded order",
    "across_the_recording": "first versus second half of each participant's recorded order",
}


def _log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


# ---------------------------------------------------------------- (A) fused-posterior signals


def fused_signals(fused) -> pd.DataFrame:
    """Entropy (bits) and top1 - top2 margin of fused posterior rows (floored at 1e-12 as elsewhere)."""
    rows = np.maximum(np.asarray(fused, dtype=float), PROBABILITY_FLOOR)
    if rows.ndim == 1:
        rows = rows[None, :]
    top_two = -np.sort(-rows, axis=1)[:, :2]
    return pd.DataFrame({"fused_entropy_bits": -np.sum(rows * np.log2(rows), axis=1),
                         "fused_margin": top_two[:, 0] - top_two[:, 1]})


def _auroc_or_nan(y: np.ndarray, score: np.ndarray) -> float:
    return float(roc_auc_score(y, score)) if np.unique(y).size == 2 else float("nan")


def single_signal_draws(frame: pd.DataFrame, signs: dict[str, int], outcomes, n_replicates: int, seed: int,
                        cluster: str = CLUSTER) -> dict[str, dict[str, np.ndarray]]:
    """Per-replicate AUROC of sign * signal, built exactly as measures.bootstrap_cv_auroc builds its
    single-signal draws (same participant draws, same row order), without the cross-validation refits."""
    clusters, draws = replicate_draws(frame[cluster].to_numpy(), n_replicates, seed)
    position = {name: index for index, name in enumerate(clusters)}
    codes = frame[cluster].map(position).to_numpy(dtype=np.int64)
    blocks = [np.flatnonzero(codes == index) for index in range(len(clusters))]
    values = {name: sign * frame[name].to_numpy(dtype=float) for name, sign in signs.items()}
    targets = {name: frame[name].to_numpy(dtype=np.int64) for name in outcomes}
    out = {name: {signal: np.empty(n_replicates) for signal in signs} for name in outcomes}
    for replicate in range(n_replicates):
        rows, _ = replicate_rows_and_groups(blocks, draws[replicate], codes)
        for name, outcome in targets.items():
            y = outcome[rows]
            for signal, score in values.items():
                out[name][signal][replicate] = _auroc_or_nan(y, score[rows])
    return out


def single_signal_section(frame: pd.DataFrame, outcomes, n_replicates: int) -> dict[str, object]:
    draws = single_signal_draws(frame, ALL_SIGNAL_SIGN, outcomes, n_replicates, SEED)
    result = {}
    for outcome in outcomes:
        y = frame[outcome].to_numpy(dtype=int)
        point = {name: float(roc_auc_score(y, sign * frame[name].to_numpy(dtype=float)))
                 for name, sign in ALL_SIGNAL_SIGN.items()}
        block = {}
        for name, sign in ALL_SIGNAL_SIGN.items():
            entry = {"auroc": _interval(draws[outcome][name], point[name]),
                     "auprc": float(average_precision_score(y, sign * frame[name].to_numpy(dtype=float)))}
            if name != "prior_share":
                entry["auroc_minus_prior_share"] = _interval(
                    draws[outcome][name] - draws[outcome]["prior_share"], point[name] - point["prior_share"])
            block[name] = entry
        result[outcome] = {"n": int(len(frame)), "n_positive": int(y.sum()), "single_signal": block}
    return result


def check_old_signals(section: dict, stored: dict) -> dict[str, object]:
    """Old signals' AUROC intervals and contrasts must equal measure_comparison_digest's exactly."""
    compared, mismatches = 0, []
    for outcome, entry in section.items():
        for name in CONCERN_SIGN:
            mine, theirs = entry["single_signal"][name], stored[outcome]["single_signal"][name]
            for key in ("auroc", "auroc_minus_prior_share"):
                if key not in theirs:
                    continue
                for field in ("estimate", "ci_low", "ci_high", "bootstrap_replicates"):
                    compared += 1
                    if mine[key][field] != theirs[key][field]:
                        mismatches.append(f"{outcome}.{name}.{key}.{field}")
            compared += 1
            if mine["auprc"] != theirs["auprc"]:
                mismatches.append(f"{outcome}.{name}.auprc")
    if mismatches:
        raise RuntimeError(f"single-signal values differ from measure_comparison_digest: {mismatches[:10]}")
    return {"n_values_compared": compared, "n_mismatches": 0}


def split_flash_fused(decoder: str, selections: pd.DataFrame, priors: pd.DataFrame,
                      split: pd.DataFrame) -> np.ndarray:
    """Fused posteriors of measure_comparison.split_flash_frame's rows (second, fourth, ... sequences),
    rebuilt with the same steps and checked against that frame's signals."""
    flashes = pd.read_parquet(INTERMEDIATE / f"flash_{decoder}.parquet")
    odd_rows, keep = [], []
    for position, row in enumerate(flashes.itertuples(index=False)):
        odd, even, _, _ = split_sequence_posteriors(row.flash_scores, row.flash_masks, row.sequence_index,
                                                    row.artifact_free)
        if odd is None or even is None:
            continue
        top_two = np.sort(even)[-2:]
        if top_two[0] == top_two[1]:
            continue
        keep.append(position)
        odd_rows.append(odd)
    kept = selections.iloc[keep].reset_index(drop=True).copy()
    kept["p_neural"] = odd_rows
    calibrated = calibrated_attribution_frame(full_prior_frame(kept, priors, PRIMARY_PRIOR),
                                              group_column=CLUSTER, n_folds=5, seed=0)
    rebuilt = _calibrated_signal_frame(calibrated)
    if not rebuilt.equals(split[rebuilt.columns]):
        raise RuntimeError("rebuilt split-flash frame differs from measure_comparison.split_flash_frame")
    return fuse_rows(_stack(calibrated["p_neural_calibrated"]), _stack(calibrated["p_lm_calibrated"]), 1.0)


# ---------------------------------------------------------------- (B) reliability


def recorded_order_halves(frame: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Half 0 / 1 for the odd / even positions (1st, 3rd, ... / 2nd, 4th, ...) of each participant's
    selections sorted by (session_id, relative_path, trial_number); -1 for participants with fewer
    than MIN_SELECTIONS_FOR_SPLIT selections, which are returned as excluded."""
    halves = np.full(len(frame), -1, dtype=np.int64)
    excluded = []
    ordered = frame.reset_index(drop=True).assign(_row=np.arange(len(frame)))
    for participant, block in ordered.groupby(CLUSTER, sort=False):
        if len(block) < MIN_SELECTIONS_FOR_SPLIT:
            excluded.append(participant)
            continue
        rows = block.sort_values(ORDER_COLUMNS, kind="stable")["_row"].to_numpy()
        halves[rows] = np.arange(len(rows)) % 2
    return halves, excluded


def contiguous_halves(frame: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Half 0 / 1 for the first / second half of each participant's selections in recorded order
    (positions below n / 2 form the first half); -1 and excluded as in recorded_order_halves."""
    halves = np.full(len(frame), -1, dtype=np.int64)
    excluded = []
    ordered = frame.reset_index(drop=True).assign(_row=np.arange(len(frame)))
    for participant, block in ordered.groupby(CLUSTER, sort=False):
        if len(block) < MIN_SELECTIONS_FOR_SPLIT:
            excluded.append(participant)
            continue
        rows = block.sort_values(ORDER_COLUMNS, kind="stable")["_row"].to_numpy()
        halves[rows] = (np.arange(len(rows)) >= len(rows) / 2).astype(np.int64)
    return halves, excluded


def spearman_brown(r: float) -> float:
    return float(2.0 * r / (1.0 + r)) if r != -1 else float("-inf")


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    if np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def split_half_reliability(mean_a: np.ndarray, mean_b: np.ndarray) -> np.ndarray:
    """Spearman-Brown corrected Pearson r between half means, one value per measure (column)."""
    return np.array([spearman_brown(_pearson(mean_a[:, m], mean_b[:, m])) for m in range(mean_a.shape[1])])


def half_means(values: pd.DataFrame, clusters, halves, order) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(order, half-0 means, half-1 means): participant x measure means, participants in `order`."""
    clusters = np.asarray(clusters)
    halves = np.asarray(halves)
    matrix = values.to_numpy(dtype=float)
    order = np.asarray(order)
    mean_a = np.empty((len(order), matrix.shape[1]))
    mean_b = np.empty((len(order), matrix.shape[1]))
    for index, participant in enumerate(order):
        mine = clusters == participant
        mean_a[index] = matrix[mine & (halves == 0)].mean(axis=0)
        mean_b[index] = matrix[mine & (halves == 1)].mean(axis=0)
    return order, mean_a, mean_b


def reliability_draws(mean_a: np.ndarray, mean_b: np.ndarray, draws: np.ndarray) -> np.ndarray:
    """(replicates, measures) split-half reliability over resampled participants (duplicates kept)."""
    return np.stack([split_half_reliability(mean_a[drawn], mean_b[drawn]) for drawn in draws])


def paired_reliability_differences(draws: np.ndarray, reference_column: int) -> np.ndarray:
    return draws[:, [reference_column]] - draws


def random_halves(indices: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    permuted = rng.permutation(indices)
    return permuted[::2], permuted[1::2]


def random_half_sizes(cluster_values: np.ndarray, rng: np.random.Generator) -> tuple[int, int]:
    first, second = random_halves(np.arange(len(cluster_values)), rng)
    return len(first), len(second)


def random_split_reliability(values: pd.DataFrame, clusters, n_splits: int, seed: int) -> np.ndarray:
    """(n_splits, measures) reliability over random half-splits within each participant."""
    clusters = np.asarray(clusters)
    matrix = values.to_numpy(dtype=float)
    participants = [p for p in pd.unique(pd.Series(clusters)) if (clusters == p).sum() >= MIN_SELECTIONS_FOR_SPLIT]
    indices = [np.flatnonzero(clusters == p) for p in participants]
    rng = np.random.default_rng(seed)
    out = np.empty((n_splits, matrix.shape[1]))
    for split in range(n_splits):
        mean_a = np.empty((len(participants), matrix.shape[1]))
        mean_b = np.empty_like(mean_a)
        for index, rows in enumerate(indices):
            first, second = random_halves(rows, rng)
            mean_a[index] = matrix[first].mean(axis=0)
            mean_b[index] = matrix[second].mean(axis=0)
        out[split] = split_half_reliability(mean_a, mean_b)
    return out


# ---------------------------------------------------------------- (C) sensitivity


def tempered_reference(neural, beta: float) -> np.ndarray:
    """The neural posterior raised to beta and renormalized (the neural posterior fused with a uniform prior at
    beta). At beta 1 the neural posterior is returned unchanged: renormalizing an already normalized row is the
    identity, and skipping it keeps the beta-1 value bit-identical to prior_share."""
    if beta == 1.0:
        return neural
    return fuse_rows(neural, np.tile(_UNIFORM_ROW, (len(neural), 1)), beta)


def prior_share_tempered(fused, neural, prior, beta: float) -> np.ndarray:
    """KL prior share with the tempered neural reference: d(f, n_beta) / (d(f, n_beta) + d(f, p))."""
    return prior_share_variants(fused, tempered_reference(np.asarray(neural, dtype=float), beta), prior, "kl")


def _entropy_bits(rows) -> np.ndarray:
    floored = np.maximum(np.asarray(rows, dtype=float), PROBABILITY_FLOOR)
    return -np.sum(floored * np.log2(floored), axis=1)


def system_selection_measures(neural, prior, targets, beta: float) -> pd.DataFrame:
    """Per-selection values behind measure_comparison.system_rows_for_decoder (same operations), plus the
    fused-posterior entropy, the calibrated prior entropy and the tempered-reference prior share."""
    neural = np.asarray(neural, dtype=float)
    targets = np.asarray(targets)
    index = np.arange(len(neural))
    floored = np.maximum(neural, PROBABILITY_FLOOR)
    neural_argmax = floored.argmax(axis=1)
    neural_top = floored[index, neural_argmax]
    neural_correct = neural_argmax == targets
    fused = fuse_rows(neural, prior, beta)
    fused_argmax = fused.argmax(axis=1)
    fused_correct = fused_argmax == targets
    return pd.DataFrame({
        "prior_share": prior_share_variants(fused, neural, prior, "kl"),
        "reversal": (fused_argmax != neural_argmax).astype(float),
        "fused_minus_neural_top_p": fused[index, fused_argmax] - neural_top,
        "neural_top_p": neural_top,
        "neural_entropy_bits": -np.sum(floored * np.log2(floored), axis=1),
        "phantom": (fused_correct & ~neural_correct).astype(float),
        "capture": (neural_correct & ~fused_correct).astype(float),
        "fused_entropy_bits": fused_signals(fused)["fused_entropy_bits"].to_numpy(),
        "prior_entropy_bits": _entropy_bits(prior),
        "prior_share_tempered": prior_share_tempered(fused, neural, prior, beta),
    })


def participant_means(values, clusters, order) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    clusters = np.asarray(clusters)
    return np.array([values[clusters == participant].mean() for participant in order])


def mean_difference_draws(per_participant: np.ndarray, draws: np.ndarray) -> np.ndarray:
    """Participant-weighted mean over each replicate's drawn participants (relabelled duplicates count)."""
    return np.asarray(per_participant)[draws].mean(axis=1)


def paired_effect(differences) -> float:
    differences = np.asarray(differences, dtype=float)
    spread = differences.std(ddof=1)
    return float(differences.mean() / spread) if spread > 0 else float("nan")


def participants_for_power(d: float) -> float:
    """Normal approximation ((1.96 + 0.8416) / |d|)^2, reported as participants_needed_..._normal_approx."""
    return float("inf") if d == 0 else float(((Z_ALPHA + Z_POWER) / abs(d)) ** 2)


def paired_t_power(n: int, d: float, alpha: float = ALPHA) -> float:
    """Two-sided power of the paired (one-sample) t test with n participants and standardized effect d."""
    df = n - 1
    critical = student_t.ppf(1 - alpha / 2, df)
    shift = abs(d) * math.sqrt(n)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        return float(nct.sf(critical, df, shift) + nct.cdf(-critical, df, shift))


def participants_needed_paired_t(d: float, alpha: float = ALPHA, power: float = POWER) -> float:
    """Smallest n >= 2 whose paired t-test power reaches `power` (noncentral t); inf when d is 0."""
    if not np.isfinite(d):
        return float("nan")
    if d == 0:
        return float("inf")
    low, high = 2, 2
    while paired_t_power(high, d, alpha) < power:
        low, high = high, high * 2
    if paired_t_power(low, d, alpha) >= power:
        return float(low)
    while high - low > 1:
        middle = (low + high) // 2
        if paired_t_power(middle, d, alpha) >= power:
            high = middle
        else:
            low = middle
    return float(high)


def abs_d_sign_test(prior_share_d, other_d) -> dict[str, object]:
    """Across comparisons, how often |d| of prior share exceeds the other measure's, with a two-sided sign test."""
    a, b = np.abs(np.asarray(prior_share_d, dtype=float)), np.abs(np.asarray(other_d, dtype=float))
    larger, smaller = int(np.sum(a > b)), int(np.sum(a < b))
    ties = int(len(a) - larger - smaller)
    p = float(binomtest(larger, larger + smaller, 0.5).pvalue) if larger + smaller else float("nan")
    return {"n_comparisons": int(len(a)), "n_prior_share_larger": larger, "n_other_larger": smaller,
            "n_ties": ties, "p_two_sided": p}


def _leaves(value, path=""):
    if isinstance(value, dict):
        for key, item in value.items():
            yield from _leaves(item, f"{path}/{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from _leaves(item, f"{path}[{index}]")
    else:
        yield path, value


def compare_with_previous(old: dict, new: dict, renamed: dict[str, str], dropped) -> dict[str, int]:
    """Every leaf of the earlier digest must equal the same leaf of the new one. A leaf whose last key is in
    `renamed` is looked up under the new name; a leaf matching one of the `dropped` patterns is skipped (its
    change is intended and stated). Raises on any other difference or missing leaf."""
    new_leaves = dict(_leaves(new))
    unchanged = n_renamed = n_dropped = 0
    problems = []
    for path, value in _leaves(old):
        if any(re.search(pattern, path) for pattern in dropped):
            n_dropped += 1
            continue
        head, _, last = path.rpartition("/")
        target = path
        if last in renamed:
            target = f"{head}/{renamed[last]}"
            n_renamed += 1
        if target not in new_leaves:
            problems.append(f"missing {target}")
        elif new_leaves[target] != value:
            problems.append(f"changed {target}: {value} -> {new_leaves[target]}")
        elif target == path:
            unchanged += 1
    if problems:
        raise RuntimeError(f"{len(problems)} earlier digest values changed: {problems[:10]}")
    return {"n_unchanged": unchanged, "n_renamed": n_renamed, "n_dropped": n_dropped}


def system_tables(selections: pd.DataFrame, priors: pd.DataFrame
                  ) -> tuple[dict[tuple[str, float], pd.DataFrame], pd.DataFrame]:
    """Per-selection measures for every non-uniform prior at beta 1 and the reference at 0.5 and 2, and the
    reference prior's calibrated frame."""
    tables = {}
    reference_calibrated = None
    for model in sorted(set(priors["prior_model"]) - {UNIFORM_PRIOR}):
        frame = full_prior_frame(selections, priors, model)
        calibrated = calibrated_fusion_frame(frame, group_column=CLUSTER, n_folds=5, seed=0)
        neural = _stack(calibrated["p_neural_calibrated"])
        prior = _stack(calibrated["p_lm_calibrated"])
        targets = calibrated["target_index"].to_numpy(dtype=int)
        betas = (1.0,) + (OTHER_BETAS if model == PRIMARY_PRIOR else ())
        for beta in betas:
            tables[(model, beta)] = system_selection_measures(neural, prior, targets, beta)
        if model == PRIMARY_PRIOR:
            reference_calibrated = calibrated
    return tables, reference_calibrated


def check_system_rows(decoder: str, tables: dict, clusters: np.ndarray, stored_rows: list[dict]) -> dict[str, object]:
    stored = {(row["prior_model"], row["beta"]): row for row in stored_rows if row["decoder"] == decoder}
    compared, mismatches = 0, []
    for (model, beta), table in tables.items():
        data = table.assign(**{CLUSTER: clusters})
        for column, stored_column in SYSTEM_COLUMNS.items():
            compared += 1
            if participant_mean(data, column) != stored[(model, beta)][stored_column]:
                mismatches.append(f"{model}@{beta}.{stored_column}")
        if beta == 1.0 and not np.array_equal(table["prior_share_tempered"].to_numpy(),
                                              table["prior_share"].to_numpy(), equal_nan=True):
            mismatches.append(f"{model}@1.0 prior_share_tempered differs from prior_share")
    if mismatches:
        raise RuntimeError(f"{decoder}: system tables differ from system_copy_spelling: {mismatches[:10]}")
    return {"n_values_compared": compared, "n_mismatches": 0, "cells": len(tables),
            "prior_share_tempered_equals_prior_share_at_beta_1": True}


NEURAL_NOTE = "identical across priors and fusion exponents by construction; not computed"
NEURAL_SUMMARY_NOTE = "identical across priors and fusion exponents by construction"
PRIOR_ENTROPY_EXPONENT_NOTE = ("identical across fusion exponents by construction (the calibrated prior does not "
                               "depend on the exponent); not computed")


def _constant_note(column: str) -> str:
    return NEURAL_NOTE if column in NEURAL_ONLY else PRIOR_ENTROPY_EXPONENT_NOTE


def comparison_entry(reference: pd.DataFrame, other: pd.DataFrame, clusters, order, draws,
                     measures=MEASURES, constant=CONSTANT_ACROSS_PRIORS) -> dict[str, object]:
    out = {}
    for column, name in measures.items():
        if column in constant:
            if not np.array_equal(reference[column].to_numpy(), other[column].to_numpy()):
                raise RuntimeError(f"{column} differs between systems, contrary to its construction")
            out[name] = {"d": 0.0, "note": _constant_note(column)}
            continue
        per_participant = participant_means(other[column].to_numpy() - reference[column].to_numpy(), clusters, order)
        d = paired_effect(per_participant)
        interval = _interval(mean_difference_draws(per_participant, draws), float(per_participant.mean()))
        out[name] = {
            "mean_difference_participant_weighted": interval,
            "sd_of_participant_differences": float(per_participant.std(ddof=1)),
            "d": d,
            "detected": bool(interval["ci_low"] > 0 or interval["ci_high"] < 0),
            "participants_needed_80_power_paired_t": participants_needed_paired_t(d),
            "participants_needed_80_power_normal_approx": participants_for_power(d) if np.isfinite(d) else float("nan"),
        }
    return out


def sensitivity_summary(comparisons: dict[str, dict], measures=None, constant=None) -> dict[str, object]:
    """Per measure: comparisons detected and, over the priors only, median |d| and median participants needed.
    Exponents get counts only: a median of two effects of very different size describes neither."""
    measures = EXPONENT_MEASURES if measures is None else measures
    constant = {column: NEURAL_SUMMARY_NOTE for column in NEURAL_ONLY} if constant is None else constant
    groups = {"priors": [key for key in comparisons if key.startswith("prior:")],
              "exponents": [key for key in comparisons if key.startswith("beta:")]}
    out = {}
    for column, name in measures.items():
        if column in constant:
            out[name] = {"d": 0.0, "note": constant[column]}
            continue
        entry = {}
        for group, keys in groups.items():
            keys = [key for key in keys if name in comparisons[key]]
            if not keys:
                continue
            if all("note" in comparisons[key][name] for key in keys):
                entry[group] = {"d": 0.0, "note": comparisons[keys[0]][name]["note"]}
                continue
            block = {"n_comparisons": len(keys),
                     "n_detected": int(sum(comparisons[key][name]["detected"] for key in keys))}
            if group == "priors":
                ds = np.array([comparisons[key][name]["d"] for key in keys])
                block["median_abs_d"] = float(np.median(np.abs(ds)))
                block["median_participants_needed_paired_t"] = float(np.median(
                    [comparisons[key][name]["participants_needed_80_power_paired_t"] for key in keys]))
                block["median_participants_needed_normal_approx"] = float(np.median(
                    [comparisons[key][name]["participants_needed_80_power_normal_approx"] for key in keys]))
            entry[group] = block
        out[name] = entry
    return out


def uniform_prior_check(selections: pd.DataFrame, priors: pd.DataFrame) -> dict[str, object]:
    """Prior share with a uniform prior at every exponent: the tempered reference gives 0, the untempered not."""
    calibrated = calibrated_fusion_frame(full_prior_frame(selections, priors, UNIFORM_PRIOR),
                                         group_column=CLUSTER, n_folds=5, seed=0)
    neural = _stack(calibrated["p_neural_calibrated"])
    prior = _stack(calibrated["p_lm_calibrated"])
    clusters = calibrated[CLUSTER].to_numpy()
    out = {}
    for beta in BETA_GRID:
        fused = fuse_rows(neural, prior, beta)
        entry = {}
        for name, values in (("prior_share_untempered", prior_share_variants(fused, neural, prior, "kl")),
                             ("prior_share_tempered", prior_share_tempered(fused, neural, prior, beta))):
            finite = values[np.isfinite(values)]
            entry[name] = {
                "participant_mean": participant_mean(pd.DataFrame({CLUSTER: clusters, "v": values}), "v"),
                "max_abs": float(np.abs(finite).max()) if len(finite) else float("nan"),
                "n_missing": int((~np.isfinite(values)).sum()),
            }
        if not entry["prior_share_tempered"]["max_abs"] <= CHECK_TOLERANCE:
            raise RuntimeError(f"tempered prior share is not 0 with a uniform prior at beta {beta}: {entry}")
        out[str(beta)] = entry
    return out


def fusion_exponent_grid(decoder: str, calibrated: pd.DataFrame, stored_rows: list[dict], order, draws
                         ) -> tuple[dict[str, object], dict[str, object]]:
    """Figure S1's calibrated grid (reference prior) with the untempered and the tempered prior share."""
    points = calibrated_fusion_exponent_points(calibrated)
    neural = _stack(calibrated["p_neural_calibrated"])
    prior = _stack(calibrated["p_lm_calibrated"])
    targets = calibrated["target_index"].to_numpy(dtype=int)
    clusters = calibrated[CLUSTER].to_numpy()
    stored = {row["beta"]: row["mean_prior_share"] for row in stored_rows
              if row["decoder"] == decoder and row["prior_model"] == PRIMARY_PRIOR}
    grid, worst_vs_ncf, mismatches = {}, 0.0, []
    for beta in BETA_GRID:
        table = system_selection_measures(neural, prior, targets, beta).assign(**{CLUSTER: clusters})
        entry = {"prior_share_untempered_as_figure_s1": 1.0 - points[str(beta)]["ncf"],
                 "phantom_agreement": points[str(beta)]["phantom_agreement"],
                 "prior_capture": points[str(beta)]["prior_capture"]}
        for column in ("prior_share", "prior_share_tempered"):
            point = participant_mean(table, column)
            entry[f"{column}_participant_mean"] = _interval(
                mean_difference_draws(participant_means(table[column].to_numpy(), clusters, order), draws), point)
        untempered = entry["prior_share_participant_mean"]["estimate"]
        worst_vs_ncf = max(worst_vs_ncf, abs(untempered - entry["prior_share_untempered_as_figure_s1"]))
        if untempered != stored[float(beta)]:
            mismatches.append(f"beta {beta}: {untempered} vs system_copy_spelling {stored[float(beta)]}")
        grid[str(beta)] = entry
    checks = {"untempered_equals_system_copy_spelling": not mismatches,
              "untempered_vs_one_minus_participant_mean_ncf_max_abs_difference": worst_vs_ncf}
    if decoder == "logistic":
        figure = json.loads(STATS_DIGEST.read_text())["sensitivity"]["fusion_exponent_calibrated"]
        checks["run_stats_points_equal_stats_digest_fusion_exponent_calibrated"] = points == figure
        if points != figure:
            mismatches.append("calibrated_fusion_exponent_points differ from stats_digest")
    if mismatches or worst_vs_ncf > CHECK_TOLERANCE:
        raise RuntimeError(f"{decoder}: fusion-exponent grid not reproduced: {mismatches} {worst_vs_ncf}")
    return grid, checks


# ---------------------------------------------------------------- D: system level


def system_level_correlations(table: pd.DataFrame, predictors=D_PREDICTOR_NAMES, n_replicates: int = N_BOOTSTRAP,
                              seed: int = SEED, keep_draws: bool = False) -> dict:
    """dynamic_stopping.system_correlations, mirrored line for line (same prior resampling, same generator, same
    concatenation and spearmanr calls), for more predictors and with the paired differences tempered prior
    share minus each other predictor taken within each replicate."""
    models = sorted(table["prior_model"].unique())
    by_model = {m: table[table["prior_model"] == m] for m in models}

    def correlations(frame: pd.DataFrame) -> dict:
        out = {}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for footprint in SYSTEM_FOOTPRINTS:
                for predictor in predictors:
                    out[(footprint, predictor)] = float(spearmanr(frame[predictor], frame[footprint]).correlation)
                out[(footprint, "mean_prior_share_minus_reversal_rate")] = (
                    out[(footprint, "mean_prior_share")] - out[(footprint, "reversal_rate")])
                for other in predictors:
                    if other != D_REFERENCE:
                        out[(footprint, f"{D_REFERENCE}_minus_{other}")] = (
                            out[(footprint, D_REFERENCE)] - out[(footprint, other)])
                        out[(footprint, f"{D_REFERENCE}_abs_minus_abs_{other}")] = (
                            abs(out[(footprint, D_REFERENCE)]) - abs(out[(footprint, other)]))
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
                 "resampling": D_RESAMPLING, "spearman": {},
                 "sign": {footprint: {name: float(np.sign(point[(footprint, name)])) for name in predictors}
                          for footprint in SYSTEM_FOOTPRINTS}}
    for (footprint, name), estimate in point.items():
        values = np.asarray(draws[(footprint, name)])
        finite = values[np.isfinite(values)]
        out["spearman"].setdefault(footprint, {})[name] = {
            "estimate": estimate if np.isfinite(estimate) else None,
            "ci_low": float(np.percentile(finite, 2.5)) if finite.size else None,
            "ci_high": float(np.percentile(finite, 97.5)) if finite.size else None,
            "bootstrap_replicates": int(finite.size),
        }
    if keep_draws:
        out["_draws"] = {key: np.asarray(values) for key, values in draws.items()}
    return out


def prior_bootstrap(table: pd.DataFrame, statistic, n_replicates: int = N_BOOTSTRAP, seed: int = SEED) -> dict:
    """Intervals of every value `statistic(frame)` returns, resampling language models (priors) with replacement
    exactly as dynamic_stopping.system_correlations does (same generator, draws and concatenation)."""
    models = sorted(table["prior_model"].unique())
    by_model = {m: table[table["prior_model"] == m] for m in models}
    point = statistic(table)
    rng = np.random.default_rng(seed)
    draws = {key: [] for key in point}
    for _ in range(n_replicates):
        drawn = rng.choice(len(models), size=len(models), replace=True)
        values = statistic(pd.concat([by_model[models[i]] for i in drawn], ignore_index=True))
        for key, value in values.items():
            draws[key].append(value)
    out = {}
    for key, estimate in point.items():
        values = np.asarray(draws[key])
        finite = values[np.isfinite(values)]
        out[key] = {
            "estimate": estimate if np.isfinite(estimate) else None,
            "ci_low": float(np.percentile(finite, 2.5)) if finite.size else None,
            "ci_high": float(np.percentile(finite, 97.5)) if finite.size else None,
            "bootstrap_replicates": int(finite.size),
        }
    return out


def _spearman(x, y) -> float:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return float(spearmanr(x, y).correlation)


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    denominator = math.sqrt(float(a @ a) * float(b @ b))
    return float(a @ b / denominator) if denominator > 0 else float("nan")


def within_exponent_statistics(frame: pd.DataFrame, predictors, footprints=SYSTEM_FOOTPRINTS,
                               reference: str = D_REFERENCE) -> dict:
    """Per footprint and predictor: the mean over exponents of the Spearman correlation across language models
    ("mean_within"), and the partial Spearman on the exponent (ranks over all cells, residualized on exponent
    indicators, then Pearson; "partial_on_beta"); with |rho| differences of the reference against each."""
    out = {}
    groups = [group for _, group in frame.groupby("beta")]
    dummies = pd.get_dummies(frame["beta"]).to_numpy(dtype=float)

    def residual(values):
        return values - dummies @ np.linalg.lstsq(dummies, values, rcond=None)[0]

    for footprint in footprints:
        footprint_residual = residual(rankdata(frame[footprint]))
        for predictor in predictors:
            out[("mean_within", footprint, predictor)] = float(np.mean(
                [_spearman(group[predictor], group[footprint]) for group in groups]))
            out[("partial_on_beta", footprint, predictor)] = _cosine(residual(rankdata(frame[predictor])),
                                                                       footprint_residual)
        for predictor in predictors:
            if predictor == reference:
                continue
            for kind in ("mean_within", "partial_on_beta"):
                out[(f"{kind}_abs_difference", footprint, predictor)] = (
                    abs(out[(kind, footprint, reference)]) - abs(out[(kind, footprint, predictor)]))
    return out


def _centred_ranks_within_beta(frame: pd.DataFrame, column: str) -> np.ndarray:
    ranks = frame.groupby("beta")[column].rank()
    return (ranks - ranks.groupby(frame["beta"]).transform("mean")).to_numpy()


def within_exponent_rank_correlation(frame: pd.DataFrame, x: str, y: str) -> float:
    """Pearson correlation of ranks taken and centred within each exponent (pooled within-exponent rank r)."""
    return _cosine(_centred_ranks_within_beta(frame, x), _centred_ranks_within_beta(frame, y))


def within_exponent_partial(frame: pd.DataFrame, x: str, y: str, given: str) -> float:
    """Within-exponent rank correlation of x and y after removing their linear dependence on `given`."""
    a, b, z = (_centred_ranks_within_beta(frame, column) for column in (x, y, given))
    design = np.column_stack([np.ones(len(z)), z])
    ra = a - design @ np.linalg.lstsq(design, a, rcond=None)[0]
    rb = b - design @ np.linalg.lstsq(design, b, rcond=None)[0]
    return _cosine(ra, rb)


def prior_kl_from_uniform_bits(prior_rows) -> np.ndarray:
    """KL divergence of each calibrated prior row from the uniform distribution, in bits (log2 36 - entropy)."""
    return math.log2(N_SYMBOLS_GRID) - _entropy_bits(prior_rows)


def system_level_predictors(selections: pd.DataFrame, priors: pd.DataFrame, subset: np.ndarray | None = None
                            ) -> pd.DataFrame | tuple[pd.DataFrame, pd.DataFrame]:
    """Per (non-uniform prior, beta) cell: participant-weighted means of the D predictors, calibrated basis,
    the system rows of system_copy_spelling, plus the calibrated prior's KL from uniform and the prior-only
    peakedness (that KL divided by beta). With `subset` (row positions), also the same means over those rows."""
    clusters = selections[CLUSTER].to_numpy()
    expected_targets = selections["target_symbol"].map(symbol_index).to_numpy()
    rows, subset_rows = [], []
    for model in sorted(set(priors["prior_model"]) - {UNIFORM_PRIOR}):
        calibrated = calibrated_fusion_frame(full_prior_frame(selections, priors, model),
                                             group_column=CLUSTER, n_folds=5, seed=0)
        if not (np.array_equal(calibrated[CLUSTER].to_numpy(), clusters)
                and np.array_equal(calibrated["target_index"].to_numpy(), expected_targets)):
            raise RuntimeError(f"{model}: calibrated rows are not in the selections' order")
        neural = _stack(calibrated["p_neural_calibrated"])
        prior = _stack(calibrated["p_lm_calibrated"])
        targets = calibrated["target_index"].to_numpy(dtype=int)
        kl = prior_kl_from_uniform_bits(prior)
        for beta in BETA_GRID:
            table = system_selection_measures(neural, prior, targets, beta).assign(
                **{CLUSTER: clusters, "prior_kl_from_uniform_bits": kl})
            for target, data in ((rows, table), (subset_rows, table.iloc[subset] if subset is not None else None)):
                if data is None:
                    continue
                kl_mean = participant_mean(data, "prior_kl_from_uniform_bits")
                target.append({"prior_model": model, "beta": float(beta),
                               **{name: participant_mean(data, column) for column, name in D_PREDICTORS.items()},
                               "prior_kl_from_uniform_bits": kl_mean, "prior_peakedness": kl_mean / float(beta)})
    full = pd.DataFrame(rows)
    return full if subset is None else (full, pd.DataFrame(subset_rows))


def _flatten(statistics: dict) -> dict:
    return {"|".join(str(part) for part in key): value for key, value in statistics.items()}


def _nest(intervals: dict) -> dict:
    out: dict = {}
    for key, value in intervals.items():
        node = out
        parts = key.split("|")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = value
    return out


def scoping_statistics(frame: pd.DataFrame) -> dict:
    """Within-exponent and prior-only statistics for one (resampled) cell table."""
    predictors = (*D_PREDICTOR_NAMES, "prior_peakedness")
    out = _flatten(within_exponent_statistics(frame, predictors))
    tempered = D_REFERENCE
    out["within_rank_correlation|prior_share_vs_peakedness|mean_prior_share_tempered"] = \
        within_exponent_rank_correlation(frame, tempered, "prior_peakedness")
    for footprint in SYSTEM_FOOTPRINTS:
        pooled_tempered = _spearman(frame[tempered], frame[footprint])
        pooled_peak = _spearman(frame["prior_peakedness"], frame[footprint])
        out[f"pooled|{footprint}|exponent_only"] = _spearman(-frame["beta"], frame[footprint])
        out[f"pooled|{footprint}|prior_peakedness"] = pooled_peak
        out[f"pooled|{footprint}|{tempered}"] = pooled_tempered
        out[f"pooled_abs_difference|{footprint}|prior_peakedness"] = abs(pooled_tempered) - abs(pooled_peak)
        out[f"within_partial_given_peakedness|{footprint}|{tempered}"] = within_exponent_partial(
            frame, tempered, footprint, "prior_peakedness")
        out[f"within_partial_given_prior_share|{footprint}|prior_peakedness"] = within_exponent_partial(
            frame, "prior_peakedness", footprint, tempered)
    return out


def rule_footprint_task(model: str) -> tuple[str, list[dict]]:
    """Footprints of P1, P2 (tau_n 0.3) and P3 against P0 at each threshold and exponent, true and permuted
    context, with the dynamic_stopping engine and the stored digest's replay settings (system_task's recipe)."""
    import dynamic_stopping as ds

    data = ds.variant_paths(ds.PRIMARY_DECODER, dict(REPLAY_SETTINGS))
    stacks, _ = ds.prior_stacks(model, dict(REPLAY_SETTINGS))
    grid = ds.rules_grid()
    keep = (grid["rule"].isin(("P0",) + RULE_SET) & grid["tau"].isin(RULE_TAUS)
            & (grid["tau_n"].isna() | (grid["tau_n"] == P2_TAU_N)))
    grid = grid[keep].reset_index(drop=True).assign(cell=lambda g: np.arange(len(g)))
    rows = []
    for beta in BETA_GRID:
        true, permuted = ds.replay_contexts(data["paths"], stacks, data["targets"], grid, beta=beta)
        summary = {context: ds.aggregate(ds.cells_frame(values, data["groups"], grid)).set_index(["rule", "tau"])
                   for context, values in (("true", true), ("permuted", permuted))}
        for tau in RULE_TAUS:
            p0_permuted = summary["permuted"].loc[("P0", tau)]
            p0 = summary["true"].loc[("P0", tau)]
            for rule in RULE_SET:
                fused, fused_permuted = summary["true"].loc[(rule, tau)], summary["permuted"].loc[(rule, tau)]
                rows.append({
                    "prior_model": model, "beta": float(beta), "rule": rule, "tau": float(tau),
                    "flashes_saved": float(p0["mean_flashes"] - fused["mean_flashes"]),
                    "extra_lm_driven_errors_per_100_permuted": float(
                        fused_permuted["lm_driven_errors_per_100"] - p0_permuted["lm_driven_errors_per_100"]),
                    "lm_driven_errors_per_100_permuted_minus_true": float(
                        fused_permuted["lm_driven_errors_per_100"] - fused["lm_driven_errors_per_100"]),
                })
    return model, rows


def _setting_correlations(args: tuple[str, float, pd.DataFrame]) -> tuple[str, float, dict, dict]:
    rule, tau, table = args
    result = system_level_correlations(table, D_PREDICTOR_NAMES, n_replicates=N_BOOTSTRAP, seed=SEED)
    within = within_exponent_statistics(table, D_PREDICTOR_NAMES)
    return rule, tau, result, within


def rule_sensitivity(predictors: pd.DataFrame, stored_cells: pd.DataFrame, models: list[str], workers: int) -> dict:
    """The system-level correlations under P1, P2 (tau_n 0.3) and P3 at tau 0.8, 0.9, 0.95 and 0.99."""
    started = time.time()
    rows: list[dict] = []
    if workers <= 1:
        for model in models:
            rows += rule_footprint_task(model)[1]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for _, part in pool.map(rule_footprint_task, models):
                rows += part
    footprints = pd.DataFrame(rows)
    replay_seconds = time.time() - started
    check = footprints[(footprints["rule"] == "P1") & (footprints["tau"] == 0.9)].merge(
        stored_cells[["prior_model", "beta", *SYSTEM_FOOTPRINTS]], on=["prior_model", "beta"],
        suffixes=("", "_stored"), validate="one_to_one")
    worst = {name: float((check[name] - check[f"{name}_stored"]).abs().max()) for name in SYSTEM_FOOTPRINTS}
    if len(check) != len(stored_cells) or max(worst.values()) > CHECK_TOLERANCE:
        raise RuntimeError(f"P1 at tau 0.9 does not reproduce the stored footprints: {worst}")
    jobs = []
    for (rule, tau), block in footprints.groupby(["rule", "tau"], sort=True):
        table = block[["prior_model", "beta", *SYSTEM_FOOTPRINTS]].merge(
            predictors[["prior_model", "beta", *D_PREDICTOR_NAMES]], on=["prior_model", "beta"], validate="one_to_one")
        jobs.append((rule, float(tau), table.sort_values(["prior_model", "beta"]).reset_index(drop=True)))
    if workers <= 1:
        results = [_setting_correlations(job) for job in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_setting_correlations, jobs))
    settings, counts = {}, {}
    for rule, tau, result, within in results:
        settings[f"{rule}@{tau}"] = {
            "rule": rule, "tau": tau, "tau_n": P2_TAU_N if rule == "P2" else None,
            "spearman": result["spearman"], "sign": result["sign"],
            "within_exponent_mean": {footprint: {name: within[("mean_within", footprint, name)]
                                                 for name in D_PREDICTOR_NAMES} for footprint in SYSTEM_FOOTPRINTS},
        }
        for footprint in SYSTEM_FOOTPRINTS:
            for other in D_PREDICTOR_NAMES:
                if other == D_REFERENCE:
                    continue
                for kind in ("minus", "abs_minus_abs"):
                    interval = result["spearman"][footprint][f"{D_REFERENCE}_{kind}_{other}"]
                    entry = counts.setdefault(footprint, {}).setdefault(f"{kind}_{other}", {
                        "n_settings": 0, "n_interval_above_0": 0, "n_interval_below_0": 0})
                    entry["n_settings"] += 1
                    entry["n_interval_above_0"] += int(interval["ci_low"] > 0)
                    entry["n_interval_below_0"] += int(interval["ci_high"] < 0)
    return {
        "rules": list(RULE_SET), "taus": list(RULE_TAUS), "p2_tau_n": P2_TAU_N, "context": "true and permuted",
        "replay_settings": {key: value for key, value in REPLAY_SETTINGS.items()},
        "p1_tau_0.9_vs_stored_footprints_max_abs_difference": worst,
        "settings": settings,
        "tempered_minus_other_interval_counts": counts,
        "footprints": footprints.to_dict(orient="records"),
        "replay_seconds": round(replay_seconds, 1),
    }


def system_level_block(priors: pd.DataFrame, n_replicates: int = N_BOOTSTRAP, workers: int = 1) -> dict:
    """The system-speed correlations of dynamic_stopping.py with the tempered prior share and fused entropy added, and the
    within-exponent, prior-only, rule-sensitivity and replayed-subset blocks that scope them."""
    import dynamic_stopping as ds

    digest = json.loads(DYNAMIC_DIGEST.read_text())
    stored = digest["system_speed"]
    for key, value in (("draws", REPLAY_SETTINGS["draws"]), ("participants", REPLAY_SETTINGS["participants"])):
        if digest["settings"][key] != value:
            raise RuntimeError(f"replay setting {key} differs from the dynamic-stopping digest")
    decoder = stored["decoder"]
    cells = pd.DataFrame(stored["cells"])
    selections = _load_selections(decoder)
    replayed = ds.static_rows({"participants": None})
    predictors, predictors_replayed = system_level_predictors(selections, priors, subset=replayed)
    merged = cells[["prior_model", "beta", *SYSTEM_FOOTPRINTS, *SYSTEM_PREDICTORS]].rename(
        columns={name: f"stored_{name}" for name in SYSTEM_PREDICTORS}).merge(
        predictors, on=["prior_model", "beta"], how="left", validate="one_to_one")
    for name in SYSTEM_PREDICTORS:
        if not np.array_equal(merged[f"stored_{name}"].to_numpy(), merged[name].to_numpy()):
            raise RuntimeError(f"{name} does not reproduce dynamic_stopping_digest system_speed cells")
    table = merged[["prior_model", "beta", *SYSTEM_FOOTPRINTS, *D_PREDICTOR_NAMES]]
    result = system_level_correlations(table, D_PREDICTOR_NAMES, n_replicates=n_replicates, seed=SEED)
    compared, mismatches = 0, []
    for footprint in SYSTEM_FOOTPRINTS:
        for name in (*SYSTEM_PREDICTORS, "mean_prior_share_minus_reversal_rate"):
            compared += 1
            if result["spearman"][footprint][name] != stored["spearman"][footprint][name]:
                mismatches.append(f"{footprint}.{name}")
    if mismatches or result["n_cells"] != stored["spearman"]["n_cells"]:
        raise RuntimeError(f"system_speed correlations not reproduced: {mismatches}")

    _log("D: within-exponent and prior-only statistics")
    scoped = merged[["prior_model", "beta", *SYSTEM_FOOTPRINTS, *D_PREDICTOR_NAMES,
                     "prior_kl_from_uniform_bits", "prior_peakedness"]]
    intervals = _nest(prior_bootstrap(scoped, scoping_statistics, n_replicates=n_replicates, seed=SEED))
    within_exponent = {
        "definition": "for each exponent, Spearman across the 24 language models; pooled as the mean over the five "
                      "exponents (mean_within); partial_on_beta = Pearson of all-cell ranks after removing exponent "
                      "indicators; *_abs_difference = |rho| of the tempered prior share minus |rho| of the other "
                      "predictor (sign-aware); signs are recorded separately",
        "mean_within": intervals["mean_within"],
        "partial_on_beta": intervals["partial_on_beta"],
        "mean_within_abs_difference": intervals["mean_within_abs_difference"],
        "partial_on_beta_abs_difference": intervals["partial_on_beta_abs_difference"],
        "sign_within": {footprint: {name: float(np.sign(intervals["mean_within"][footprint][name]["estimate"]))
                                    for name in (*D_PREDICTOR_NAMES, "prior_peakedness")}
                        for footprint in SYSTEM_FOOTPRINTS},
        "sign_pooled_120_cells": result["sign"],
        "exponent_only_reference_120_cells": {
            footprint: intervals["pooled"][footprint]["exponent_only"] for footprint in SYSTEM_FOOTPRINTS},
        "exponent_only_definition": "Spearman of -beta with the footprint across the 120 cells (undefined within "
                                    "an exponent)",
    }
    prior_only = {
        "definition": "prior peakedness = participant-weighted mean KL of the calibrated prior from uniform (bits), "
                      "divided by beta; it never reads the EEG. Within an exponent its ranks equal those of the KL.",
        "pooled_120_cells": {footprint: {name: intervals["pooled"][footprint][name]
                                         for name in ("prior_peakedness", D_REFERENCE)}
                             for footprint in SYSTEM_FOOTPRINTS},
        "pooled_abs_difference_tempered_minus_peakedness": {
            footprint: intervals["pooled_abs_difference"][footprint]["prior_peakedness"]
            for footprint in SYSTEM_FOOTPRINTS},
        "within_exponent_mean": {footprint: {name: intervals["mean_within"][footprint][name]
                                             for name in ("prior_peakedness", D_REFERENCE, "mean_prior_share")}
                                 for footprint in SYSTEM_FOOTPRINTS},
        "within_exponent_rank_correlation_prior_share_vs_peakedness":
            intervals["within_rank_correlation"]["prior_share_vs_peakedness"][D_REFERENCE],
        "within_exponent_partial_prior_share_given_peakedness": {
            footprint: intervals["within_partial_given_peakedness"][footprint][D_REFERENCE]
            for footprint in SYSTEM_FOOTPRINTS},
        "within_exponent_partial_peakedness_given_prior_share": {
            footprint: intervals["within_partial_given_prior_share"][footprint]["prior_peakedness"]
            for footprint in SYSTEM_FOOTPRINTS},
        "cells": scoped[["prior_model", "beta", "prior_kl_from_uniform_bits", "prior_peakedness"]].to_dict(
            orient="records"),
    }

    _log("D: replayed-subset check")
    replayed_table = cells[["prior_model", "beta", *SYSTEM_FOOTPRINTS]].merge(
        predictors_replayed, on=["prior_model", "beta"], validate="one_to_one")
    within_full = within_exponent_statistics(table, D_PREDICTOR_NAMES)
    within_replayed = within_exponent_statistics(replayed_table, D_PREDICTOR_NAMES)
    subset_rows = {}
    for footprint in SYSTEM_FOOTPRINTS:
        for name in D_PREDICTOR_NAMES:
            pooled_full = result["spearman"][footprint][name]["estimate"]
            pooled_replayed = _spearman(replayed_table[name], replayed_table[footprint])
            subset_rows.setdefault(footprint, {})[name] = {
                "pooled_full_cohort": pooled_full, "pooled_replayed": pooled_replayed,
                "within_full_cohort": within_full[("mean_within", footprint, name)],
                "within_replayed": within_replayed[("mean_within", footprint, name)],
            }
    max_pooled = {name: max(abs(subset_rows[f][name]["pooled_full_cohort"] - subset_rows[f][name]["pooled_replayed"])
                            for f in SYSTEM_FOOTPRINTS) for name in D_PREDICTOR_NAMES}
    max_within = {name: max(abs(subset_rows[f][name]["within_full_cohort"] - subset_rows[f][name]["within_replayed"])
                            for f in SYSTEM_FOOTPRINTS) for name in D_PREDICTOR_NAMES}
    replayed_participants = int(len(set(selections[CLUSTER].to_numpy()[replayed])))
    replayed_check = {
        "n_selections_replayed": int(len(replayed)), "n_participants_replayed": replayed_participants,
        "by_footprint": subset_rows,
        "max_abs_rho_change_pooled": max_pooled, "max_abs_rho_change_within_exponent": max_within,
    }
    cohort_note = (
        f"Predictors use the full cohort ({len(selections):,} selections, {len(set(selections[CLUSTER])):d} "
        f"participants); footprints use the {len(replayed):,} static-collection selections from "
        f"{replayed_participants} participants that the replay uses. Restricting the predictors to the replayed "
        f"selections moves the pooled 120-cell rho of the tempered prior share by at most "
        f"{max_pooled[D_REFERENCE]:.3f} (within an exponent {max_within[D_REFERENCE]:.3f}); over all five "
        f"predictors by at most {max(max_pooled.values()):.3f} pooled and {max(max_within.values()):.3f} within "
        f"(replayed_subset_check).")

    _log("D: rule sensitivity (replays)")
    rules = rule_sensitivity(predictors, cells, sorted(cells["prior_model"].unique()), workers)
    return {
        "decoder": decoder, "rule": stored["rule"], "tau": stored["tau"], "context": "true",
        "footprints_source": "dynamic_stopping_digest.system_speed.cells (read, not recomputed)",
        "predictors": {name: column for column, name in D_PREDICTORS.items()},
        "paired_differences": f"{D_REFERENCE} minus each other predictor, within each replicate; "
                              f"*_abs_minus_abs_* compare |rho| (sign-aware for negatively oriented predictors)",
        "cells": table.to_dict(orient="records"),
        **result,
        "checks": {"stored_predictor_columns_reproduced_exactly": list(SYSTEM_PREDICTORS),
                   "system_speed_spearman_values_compared": compared, "mismatches": 0,
                   "dynamic_stopping_digest_code_sha": digest.get("code_sha"),
                   "rows_in_selection_order": True,
                   "p1_tau_0.9_footprints_reproduced_within": CHECK_TOLERANCE},
        "within_exponent": within_exponent,
        "prior_only_baseline": prior_only,
        "rule_sensitivity": rules,
        "replayed_subset_check": replayed_check,
        "notes": {
            "cohort": cohort_note,
            "bootstrap": "Intervals resample language models (priors, every exponent of a drawn prior together); "
                         "they cover language-model sampling only, not participant or EEG sampling.",
            "pooled_vs_within": "The pooled 120-cell correlation is largely carried by the exponent (see "
                                "exponent_only_reference_120_cells); quote it only with the within-exponent value.",
        },
    }


# ---------------------------------------------------------------- per decoder


def decoder_block(decoder: str, n_replicates: int = N_BOOTSTRAP) -> dict[str, object]:
    started = time.time()
    priors = pd.read_parquet(INTERMEDIATE / "priors.parquet")
    stored = json.loads(MEASURE_DIGEST.read_text())
    stored_block = stored if decoder == "logistic" else stored["headline_block"]
    if stored_block.get("decoder", decoder) != decoder:
        raise RuntimeError(f"measure_comparison_digest block is for {stored_block.get('decoder')}")
    selections = _load_selections(decoder)
    clusters_all = selections[CLUSTER].to_numpy()

    _log(f"{decoder}: (A) frames")
    frame, arrays = reference_frame(selections, priors)
    fused = fuse_rows(arrays["calibrated_neural"], arrays["calibrated_prior"], 1.0)
    frame = pd.concat([frame, fused_signals(fused)], axis=1)
    split, _ = split_flash_frame(decoder, selections, priors)
    split = pd.concat([split, fused_signals(split_flash_fused(decoder, selections, priors, split))], axis=1)
    _log(f"{decoder}: (A) single-signal bootstrap")
    section_a = {**single_signal_section(frame, OUTCOMES, n_replicates),
                 **single_signal_section(split, (SPLIT_OUTCOME,), n_replicates)}
    checks = {"single_signals_vs_measure_comparison_digest": check_old_signals(section_a, stored_block["discrimination"])}

    _log(f"{decoder}: (C) system tables")
    tables, reference_calibrated = system_tables(selections, priors)
    checks["system_copy_spelling"] = check_system_rows(decoder, tables, clusters_all, stored["system_copy_spelling"])
    reference = tables[(PRIMARY_PRIOR, 1.0)]
    if not np.array_equal(reference["prior_share"].to_numpy(), frame["prior_share"].to_numpy(), equal_nan=True):
        raise RuntimeError("reference system table prior share differs from reference_frame")
    if not np.array_equal(reference["reversal"].to_numpy(), frame["disagreement"].to_numpy(dtype=float)):
        raise RuntimeError("reference system table reversals differ from reference_frame disagreement")

    _log(f"{decoder}: (B) reliability")
    halves, excluded = recorded_order_halves(selections)
    included = halves >= 0
    values = reference[list(MEASURES)]
    clusters, draws_b = replicate_draws(clusters_all[included], n_replicates, SEED)
    order, mean_a, mean_b = half_means(values[included], clusters_all[included], halves[included], order=clusters)
    point = split_half_reliability(mean_a, mean_b)
    boot = reliability_draws(mean_a, mean_b, draws_b)
    paired = paired_reliability_differences(boot, reference_column=0)
    random_splits = random_split_reliability(values[included], clusters_all[included], N_RANDOM_SPLITS, SEED)

    # One statistic recomputed through run_stats.cluster_bootstrap must agree with the fast path.
    data = values[included].assign(**{CLUSTER: clusters_all[included], "half": halves[included]})

    def share_reliability(sample: pd.DataFrame) -> float:
        means = sample.groupby([CLUSTER, "half"])["prior_share"].mean().unstack("half")
        return spearman_brown(_pearson(means[0].to_numpy(), means[1].to_numpy()))

    via = cluster_bootstrap(data[[CLUSTER, "half", "prior_share"]], share_reliability,
                            n_replicates=n_replicates, seed=SEED)
    agree = bool(np.allclose(boot[:, 0][np.isfinite(boot[:, 0])], via["_draws"], rtol=0, atol=1e-12))
    if not agree:
        raise RuntimeError("reliability replicates differ from run_stats.cluster_bootstrap")
    checks["reliability_bootstrap_matches_cluster_bootstrap"] = agree
    counts = pd.Series(clusters_all).value_counts()
    section_b = {
        "order": "within participant by (session_id, relative_path, trial_number); half 1 = 1st, 3rd, ... "
                 "positions, half 2 = 2nd, 4th, ...",
        "min_selections_for_split": MIN_SELECTIONS_FOR_SPLIT,
        "n_participants_included": int(len(order)),
        "n_participants_excluded": len(excluded),
        "excluded_participants": excluded,
        "smallest_participant": {"participant": str(counts.idxmin()), "n_selections": int(counts.min())},
        "measures": {},
    }
    # Across the recording: first versus second half, same participants and the same replicate draws.
    halves_c, excluded_c = contiguous_halves(selections)
    if excluded_c != excluded or not np.array_equal(halves_c >= 0, included):
        raise RuntimeError("the contiguous split excludes different participants")
    _, mean_a_c, mean_b_c = half_means(values[included], clusters_all[included], halves_c[included], order=clusters)
    point_c = split_half_reliability(mean_a_c, mean_b_c)
    boot_c = reliability_draws(mean_a_c, mean_b_c, draws_b)
    paired_c = paired_reliability_differences(boot_c, reference_column=0)
    section_b["splits"] = SPLIT_LABELS
    for index, (column, name) in enumerate(MEASURES.items()):
        entry = {
            "label_free": column in LABEL_FREE,
            "reliability": _interval(boot[:, index], point[index]),
            "random_split_mean": float(np.nanmean(random_splits[:, index])),
            "random_split_2.5_97.5": [float(np.nanpercentile(random_splits[:, index], 2.5)),
                                      float(np.nanpercentile(random_splits[:, index], 97.5))],
        }
        if column != "prior_share":
            entry["prior_share_minus_this"] = _interval(paired[:, index], point[0] - point[index])
        entry["reliability_split"] = "internal consistency: " + SPLIT_LABELS["internal_consistency"]
        across = {"reliability": _interval(boot_c[:, index], point_c[index])}
        if column != "prior_share":
            across["prior_share_minus_this"] = _interval(paired_c[:, index], point_c[0] - point_c[index])
        entry["across_the_recording"] = across
        if column == "prior_entropy_bits":
            entry["definition"] = PRIOR_ENTROPY_DEFINITION
        section_b["measures"][name] = entry

    _log(f"{decoder}: (C) comparisons")
    clusters_c, draws_c = replicate_draws(clusters_all, n_replicates, SEED)
    comparisons = {}
    for (model, beta), table in tables.items():
        if model == PRIMARY_PRIOR and beta == 1.0:
            continue
        if beta == 1.0:
            comparisons[f"prior:{model}"] = comparison_entry(reference, table, clusters_all, clusters_c, draws_c)
        else:
            comparisons[f"beta:{beta}"] = comparison_entry(reference, table, clusters_all, clusters_c, draws_c,
                                                           measures=EXPONENT_MEASURES,
                                                           constant=CONSTANT_ACROSS_EXPONENTS)
    first_key = sorted(key for key in comparisons if key.startswith("prior:"))[0]
    diff = tables[(first_key.split(":", 1)[1], 1.0)]["prior_share"].to_numpy() - reference["prior_share"].to_numpy()
    via_c = cluster_bootstrap(pd.DataFrame({CLUSTER: clusters_all, "diff": diff}),
                              lambda sample: participant_mean(sample, "diff"), n_replicates=n_replicates, seed=SEED)
    fast_c = mean_difference_draws(participant_means(diff, clusters_all, clusters_c), draws_c)
    agree_c = bool(np.allclose(fast_c, via_c["_draws"], rtol=0, atol=1e-12))
    if not agree_c:
        raise RuntimeError("mean-difference replicates differ from run_stats.cluster_bootstrap")
    checks["mean_difference_bootstrap_matches_cluster_bootstrap"] = {"comparison": first_key, "agree": agree_c}
    prior_keys = sorted(key for key in comparisons if key.startswith("prior:"))
    sign_test = abs_d_sign_test([comparisons[key]["prior_share"]["d"] for key in prior_keys],
                                [comparisons[key]["mean_fused_entropy_bits"]["d"] for key in prior_keys])
    _log(f"{decoder}: uniform-prior check and fusion-exponent grid")
    uniform = uniform_prior_check(selections, priors)
    grid, grid_checks = fusion_exponent_grid(decoder, reference_calibrated, stored["system_copy_spelling"],
                                             clusters_c, draws_c)
    checks["fusion_exponent_grid"] = grid_checks
    section_c = {
        "n_priors_compared": sum(key.startswith("prior:") for key in comparisons),
        "exponents_compared": list(OTHER_BETAS),
        "difference": "comparison system minus reference (reference prior at beta 1)",
        "comparisons": comparisons,
        "summary": sensitivity_summary(comparisons),
        "abs_d_prior_share_vs_fused_entropy_over_priors": sign_test,
        "participants_needed_note": PARTICIPANTS_NEEDED_NOTE,
        "prior_entropy_definition": PRIOR_ENTROPY_DEFINITION,
        "prior_share_tempered_definition": TEMPERED_DEFINITION,
    }
    entropy_hashes = {model: hashlib.sha256(np.ascontiguousarray(
        table["prior_entropy_bits"].to_numpy()).tobytes()).hexdigest()
        for (model, beta), table in tables.items() if beta == 1.0}
    _log(f"{decoder}: done in {time.time() - started:.0f} s")
    return {"decoder": decoder, "n_selections": int(len(selections)), "n_participants": int(len(set(clusters_all))),
            "A_completeness": section_a, "B_reliability": section_b, "C_sensitivity": section_c,
            "uniform_prior_check": uniform, "fusion_exponent_grid_reference_prior": grid,
            "checks": checks, "seconds": round(time.time() - started, 1), "_prior_entropy_sha256": entropy_hashes}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--compare-with", type=Path, default=None,
                        help="an earlier ncf_measurement digest whose values must all be unchanged")
    args = parser.parse_args()
    started = time.time()
    headline = json.loads(VALIDITY_DIGEST.read_text())["headline_decoder"]
    decoders = ["logistic", headline]
    if args.workers <= 1:
        blocks = [decoder_block(decoder) for decoder in decoders]
    else:
        with ProcessPoolExecutor(max_workers=min(args.workers, 2)) as pool:
            blocks = list(pool.map(decoder_block, decoders))
    hashes = [block.pop("_prior_entropy_sha256") for block in blocks]
    if hashes[0] != hashes[1]:
        raise RuntimeError("calibrated prior entropy differs between decoders")
    _log("D: system level")
    system_level = system_level_block(pd.read_parquet(INTERMEDIATE / "priors.parquet"), workers=args.workers)

    import scipy
    import sklearn

    inputs = sorted({"selections.parquet", f"selections_{headline}.parquet", "priors.parquet",
                     "flash_logistic.parquet", f"flash_{headline}.parquet"})
    digest = {
        "description": "Measurement properties of the prior share beside simpler label-free measures",
        **code_provenance(),
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                        "scipy": scipy.__version__, "scikit_learn": sklearn.__version__,
                        "machine": platform.machine(), "workers": args.workers},
        "inputs_sha256": {name: sha256_file(INTERMEDIATE / name) for name in inputs},
        "stored_digests_sha256": {MEASURE_DIGEST.name: sha256_file(MEASURE_DIGEST),
                                  DYNAMIC_DIGEST.name: sha256_file(DYNAMIC_DIGEST)},
        "definitions_verbatim": DEFINITIONS_VERBATIM,
        "label_free_statement": LABEL_FREE_STATEMENT,
        "outcome_label_status": OUTCOME_LABEL_STATUS,
        "prior_entropy_definition": PRIOR_ENTROPY_DEFINITION,
        "prior_share_tempered_definition": TEMPERED_DEFINITION,
        "participants_needed_note": PARTICIPANTS_NEEDED_NOTE,
        "reliability_splits": SPLIT_LABELS,
        "checks": {"prior_entropy_identical_across_decoders": True,
                   "prior_entropy_sha256_by_prior": hashes[0]},
        "implementation_notes": {
            "signal_orientation": ALL_SIGNAL_SIGN,
            "single_signal_bootstrap": "participant draws and row order of measures.bootstrap_cv_auroc; the old "
                                       "signals reproduce measure_comparison_digest exactly",
            "split_half": "Spearman-Brown 2r / (1 + r) of the Pearson r across participants between half means",
            "random_splits": f"{N_RANDOM_SPLITS} splits, numpy default_rng({SEED}); each participant's selections "
                             "permuted and alternated into halves",
            "sensitivity": "d = mean / SD (ddof 1) of per-participant mean differences; detected = participant-"
                           "cluster bootstrap 95% CI of the participant-weighted mean difference excludes 0; "
                           "participants needed from the paired t test (noncentral t, scipy), with the normal "
                           "approximation ((1.96 + 0.8416) / |d|)^2 kept as *_normal_approx; exponent summaries "
                           "give counts only",
            "sign_test": "per prior, |d| of prior share against |d| of fused entropy; two-sided binomial sign test "
                         "(ties dropped)",
            "measures": {column: {"name": name, "label_free": column in LABEL_FREE}
                         for column, name in EXPONENT_MEASURES.items()},
            "bootstrap": f"{N_BOOTSTRAP} replicates, seed {SEED}, run_stats.cluster_bootstrap participant draws "
                         "(checked against cluster_bootstrap itself in (B) and (C))",
        },
        "headline_decoder": headline,
        "logistic": blocks[0],
        "headline_block": blocks[1],
        "D_system_level": system_level,
    }
    if args.compare_with is not None:
        earlier = json.loads(args.compare_with.read_text())
        current = json.loads(json.dumps(_clean(digest), allow_nan=False))
        digest["checks"]["earlier_digest_values_unchanged"] = {
            "compared_with_code_sha": earlier.get("code_sha"),
            **compare_with_previous(earlier, current, renamed=RENAMED_KEYS, dropped=CHANGED_BY_DESIGN),
            "renamed_keys": RENAMED_KEYS,
            "changed_by_design": list(CHANGED_BY_DESIGN),
        }
    digest["seconds"] = round(time.time() - started, 1)
    DIGEST.parent.mkdir(parents=True, exist_ok=True)
    DIGEST.write_text(json.dumps(_clean(digest), indent=2, allow_nan=False) + "\n")
    _log(f"wrote {DIGEST} in {digest['seconds']} s")


if __name__ == "__main__":
    main()
