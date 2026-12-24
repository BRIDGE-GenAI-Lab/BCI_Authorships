"""Flag-and-confirm policies scored in correct characters per minute.

A selection is flagged by a run-time signal (``authorship.measures``: fused confidence, neural
support, disagreement, reversal margin, prior share = 1 - NCF). A flagged selection is not emitted at
once: the user is shown two candidates and confirms one or rejects both. The policy is scored in the
unit a communicator lives in: correct characters per minute, with the residual errors and the
residual prior captures (a prior capture: the neural argmax is the intended symbol and the fused
argmax is not) that remain in the written text.

Cost model (``expected_selection_cost``; all costs are in selections, one selection lasting
``recorded flashes x 0.25 s + 3.5 s``):

* An unflagged correct selection costs 1 and delivers a correct character.
* An unflagged wrong selection is noticed with probability ``p_notice``. A noticed error is deleted
  (``delete_cost`` selections, 1 by default) and reselected until correct (``1 / a`` selections for a
  user whose selections are right with probability ``a``, the participant's fused accuracy), so the
  character costs ``1 + delete_cost + 1 / a`` selections and is correct; an error that goes
  unnoticed costs 1 and stays a residual error.
* A flagged selection costs ``1 + c`` (``c`` is the confirmation cost). When the intended symbol is
  among the two candidates the user confirms it with probability ``p_confirm`` and the character is
  correct; otherwise, and whenever the intended symbol is not among the candidates, the user rejects
  and reselects until correct, which adds ``1 / a`` selections. A rejection emits no wrong
  character, so nothing is deleted and ``delete_cost`` does not enter. Flagged selections never
  leave a residual error.

``delete_cost`` is 1 in the primary scoring and enters noticed unflagged errors only; 0 is the
sensitivity in which a deletion is free. The reselection accuracy ``a`` is the participant's own
fused accuracy; the sensitivity ``accuracy_basis="leave_one_out"`` uses the pooled fused accuracy of
the other participants instead.

Two candidate pairs: ``sources`` (the fused argmax and the neural argmax, one symbol when they agree)
and ``fused_top2`` (the two most probable symbols of the fused posterior).

Flag thresholds for a target flag rate are the ``1 - rate`` quantile of the signal in the other folds
(participant-grouped), so a participant's selections never set their own threshold; a selection is
flagged when its concern score is strictly above its threshold and a missing signal is never
flagged. Disagreement flags exactly the selections where the two argmax symbols differ (its own
rate). Realized flag rates are reported beside the target.

All estimates are participant-weighted. Intervals are percentile intervals of participant-cluster
bootstrap replicates drawn exactly as ``run_stats.cluster_bootstrap`` draws them (the same
generator and order, ``measures.replicate_draws``); the flag decisions are the held-out decisions
and are not refitted inside a replicate; the bounds are interpolated percentiles (numpy's linear
method, as in ``cluster_bootstrap``), so a bound of ``c*`` can fall between grid values. Break-even
``c*`` is the largest confirmation cost on a 0.05 grid at which characters per minute are at least
those of no confirmation under the same noticing probability (0 when no grid value reaches them).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from authorship.attribution import PROBABILITY_FLOOR
from authorship.measures import CONCERN_SIGN, replicate_draws, signal_table

CLUSTER = "study_participant_id"
N_BOOTSTRAP = 2000
SEED = 20260726
N_FOLDS = 5
FOLD_SEED = 0

SECONDS_PER_FLASH = 0.25
PAUSE_SECONDS = 3.5
DELETE_COST = 1.0

RATES = (0.05, 0.10, 0.15)
COSTS = (0.1, 0.25, 0.5, 1.0)
NOTICE_PROBABILITIES = (1.0, 0.8)
CONFIRM_PROBABILITIES = (1.0, 0.9)
PAIRS = ("sources", "fused_top2")
RATE_SIGNALS = ("fused_top_p", "neural_support", "reversal_margin", "prior_share")
OWN_RATE_SIGNALS = ("disagreement",)
FLAG_SIGNALS = RATE_SIGNALS + OWN_RATE_SIGNALS
BREAK_EVEN_GRID = np.round(np.arange(0.0, 10.0 + 1e-9, 0.05), 2)

PAIR_COLUMN = {"sources": "in_pair_sources", "fused_top2": "in_pair_fused_top2"}
REQUIRED_COLUMNS = (
    CLUSTER, "fused_correct", "prior_capture", "recorded_flashes", "pair_sources_distinct",
    *PAIR_COLUMN.values(), *FLAG_SIGNALS,
)
_TOLERANCE = 1e-9


# ---------------------------------------------------------------- cost rules


def _check_unit(name: str, value: float) -> None:
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be in [0, 1], got {value}")


def expected_selection_cost(
    correct_fused: bool,
    flagged: bool,
    target_in_pair: bool,
    c: float,
    p_notice: float,
    p_confirm: float,
    reselect_accuracy: float,
    delete_cost: float = DELETE_COST,
) -> tuple[float, float, float]:
    """(expected selections spent, expected correct characters delivered, expected residual errors).

    The cost rules of the module docstring, for one selection. ``correct_fused`` says whether the
    fused argmax is the intended symbol; ``target_in_pair`` whether the intended symbol is among the
    two candidates of the confirmation display (always true when the fused argmax is correct).
    """
    if c < 0 or delete_cost < 0:
        raise ValueError("c and delete_cost must be non-negative")
    _check_unit("p_notice", p_notice)
    _check_unit("p_confirm", p_confirm)
    if not 0.0 < reselect_accuracy <= 1.0:
        raise ValueError(f"reselect_accuracy must be in (0, 1], got {reselect_accuracy}")
    correct_fused, flagged, target_in_pair = bool(correct_fused), bool(flagged), bool(target_in_pair)
    if correct_fused and flagged and not target_in_pair:
        raise ValueError("a correct fused symbol is always among the candidates")
    reselection = 1.0 / reselect_accuracy  # expected selections until a reselection is correct
    if not flagged:
        if correct_fused:
            return 1.0, 1.0, 0.0
        # the wrong selection, its deletion and the reselections
        spent = p_notice * (1.0 + delete_cost + reselection) + (1.0 - p_notice) * 1.0
        return spent, p_notice, 1.0 - p_notice
    if target_in_pair:
        # a rejection emits nothing, so it adds the reselections only
        return 1.0 + c + (1.0 - p_confirm) * reselection, 1.0, 0.0
    return 1.0 + c + reselection, 1.0, 0.0


def selection_costs(
    correct_fused,
    flagged,
    target_in_pair,
    c: float,
    p_notice: float,
    p_confirm: float,
    reselect_accuracy,
    delete_cost: float = DELETE_COST,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``expected_selection_cost`` for arrays of selections (``reselect_accuracy`` per selection or one value)."""
    if c < 0 or delete_cost < 0:
        raise ValueError("c and delete_cost must be non-negative")
    _check_unit("p_notice", p_notice)
    _check_unit("p_confirm", p_confirm)
    correct = np.asarray(correct_fused, dtype=bool)
    flag = np.asarray(flagged, dtype=bool)
    in_pair = np.asarray(target_in_pair, dtype=bool)
    accuracy = np.broadcast_to(np.asarray(reselect_accuracy, dtype=float), correct.shape)
    if not correct.shape == flag.shape == in_pair.shape:
        raise ValueError("correct_fused, flagged and target_in_pair must have the same shape")
    if not (np.isfinite(accuracy).all() and (accuracy > 0).all() and (accuracy <= 1).all()):
        raise ValueError("reselect_accuracy must be in (0, 1]")
    if (correct & flag & ~in_pair).any():
        raise ValueError("a correct fused symbol is always among the candidates")
    reselection = 1.0 / accuracy
    spent = np.where(
        flag,
        1.0 + c + np.where(in_pair, (1.0 - p_confirm) * reselection, reselection),
        np.where(correct, 1.0, p_notice * (1.0 + delete_cost + reselection) + (1.0 - p_notice)),
    )
    delivered = np.where(flag | correct, 1.0, p_notice)
    residual = np.where(flag | correct, 0.0, 1.0 - p_notice)
    return spent, delivered, residual


# ---------------------------------------------------------------- held-out flag thresholds


def _fold_of_groups(groups, n_folds: int, seed: int) -> np.ndarray:
    values = np.asarray(groups)
    unique, inverse = np.unique(values, return_inverse=True)
    if len(unique) < n_folds:
        raise ValueError(f"{len(unique)} groups is fewer than n_folds={n_folds}")
    order = np.random.default_rng(seed).permutation(len(unique))
    fold_of_unique = np.empty(len(unique), dtype=np.int64)
    fold_of_unique[order] = np.arange(len(unique)) % n_folds
    return fold_of_unique[inverse.reshape(-1)]


def _check_rate(rate: float) -> None:
    if not 0.0 < rate < 1.0:
        raise ValueError(f"flag rate must be in (0, 1), got {rate}")


def flag_threshold_heldout(scores, groups, rate: float, n_folds: int = N_FOLDS, seed: int = FOLD_SEED) -> np.ndarray:
    """Per row, the ``1 - rate`` quantile of the scores of the other folds (participant-grouped).

    ``scores`` are concern scores (higher is more concerning); folds are drawn from a seeded
    permutation of the sorted group labels, so the result does not depend on row order. A row's
    own fold never enters its threshold. Missing scores are ignored.
    """
    _check_rate(rate)
    values = np.asarray(scores, dtype=float)
    if values.ndim != 1 or len(values) != len(np.asarray(groups)):
        raise ValueError("scores and groups must be one-dimensional and of the same length")
    fold = _fold_of_groups(groups, n_folds, seed)
    thresholds = np.empty(len(values))
    for index in range(n_folds):
        held_out = fold == index
        training = values[~held_out]
        training = training[np.isfinite(training)]
        if len(training) == 0:
            raise ValueError(f"fold {index} has no finite training score")
        thresholds[held_out] = np.quantile(training, 1.0 - rate)
    return thresholds


def heldout_flags(scores, groups, rate: float, n_folds: int = N_FOLDS, seed: int = FOLD_SEED) -> np.ndarray:
    """Rows whose concern score is strictly above their held-out threshold; a missing score is not flagged."""
    values = np.asarray(scores, dtype=float)
    thresholds = flag_threshold_heldout(values, groups, rate, n_folds, seed)
    finite = np.isfinite(values)
    flagged = np.zeros(len(values), dtype=bool)
    flagged[finite] = values[finite] > thresholds[finite]
    return flagged


def policy_flags(frame: pd.DataFrame, flag_signal: str, rate: float | None, n_folds: int = N_FOLDS,
                 seed: int = FOLD_SEED, cluster: str = CLUSTER) -> np.ndarray:
    """Flagged selections of a signal at a target rate (disagreement: its own rate, none given)."""
    if flag_signal in OWN_RATE_SIGNALS:
        if rate is not None:
            raise ValueError(f"{flag_signal} flags its own rate; no target rate applies")
        values = frame[flag_signal].to_numpy(dtype=float)
        if not np.isin(values, (0.0, 1.0)).all():
            raise ValueError(f"{flag_signal} must be 0/1 with no missing values")
        return values == 1.0
    if flag_signal not in RATE_SIGNALS:
        raise ValueError(f"flag_signal must be one of {FLAG_SIGNALS}, got {flag_signal!r}")
    if rate is None:
        raise ValueError(f"{flag_signal} needs a target flag rate")
    concern = CONCERN_SIGN[flag_signal] * frame[flag_signal].to_numpy(dtype=float)
    return heldout_flags(concern, frame[cluster].to_numpy(), rate, n_folds, seed)


# ---------------------------------------------------------------- the frame of a policy


def build_confirmation_frame(neural, prior, fused, target_index, participants, recorded_flashes) -> pd.DataFrame:
    """Per-selection signals, candidate pairs and outcomes from (n, 36) neural, prior and fused rows.

    Columns: CLUSTER, ``recorded_flashes``, the signals of ``measures.SIGNAL_NAMES``, ``fused_index``,
    ``neural_index``, ``target_index``, ``fused_correct``, ``neural_correct``, ``prior_capture``,
    ``in_pair_sources`` and ``in_pair_fused_top2`` (the intended symbol is among the candidates) and
    ``pair_sources_distinct`` (the two argmax symbols differ).
    """
    signals = signal_table(neural, prior, fused)
    n_array = np.maximum(np.asarray(neural, dtype=float), PROBABILITY_FLOOR)
    f_array = np.maximum(np.asarray(fused, dtype=float), PROBABILITY_FLOOR)
    target = np.asarray(target_index, dtype=np.int64).reshape(-1)
    n = len(signals)
    if not (len(target) == len(np.asarray(participants)) == len(np.asarray(recorded_flashes)) == n):
        raise ValueError("neural, target_index, participants and recorded_flashes must have one entry per selection")
    neural_index = n_array.argmax(axis=1)
    fused_index = f_array.argmax(axis=1)
    top_two = np.argsort(-f_array, axis=1, kind="stable")[:, :2]
    fused_correct = fused_index == target
    neural_correct = neural_index == target
    frame = signals.copy()
    frame.insert(0, CLUSTER, np.asarray(participants))
    frame["recorded_flashes"] = np.asarray(recorded_flashes, dtype=np.int64)
    frame["target_index"] = target
    frame["fused_index"] = fused_index
    frame["neural_index"] = neural_index
    frame["fused_correct"] = fused_correct.astype(np.int64)
    frame["neural_correct"] = neural_correct.astype(np.int64)
    frame["prior_capture"] = (neural_correct & ~fused_correct).astype(np.int64)
    frame["in_pair_sources"] = ((target == fused_index) | (target == neural_index)).astype(np.int64)
    frame["in_pair_fused_top2"] = ((target == top_two[:, 0]) | (target == top_two[:, 1])).astype(np.int64)
    frame["pair_sources_distinct"] = (fused_index != neural_index).astype(np.int64)
    return frame


# ---------------------------------------------------------------- participant-level quantities


def bootstrap_weights(cluster_values, n_replicates: int = N_BOOTSTRAP, seed: int = SEED):
    """(clusters in order of first appearance, (replicates, clusters) draw shares).

    Row r holds, per participant, the share of draws that replicate r of
    ``run_stats.cluster_bootstrap`` gives it, so a participant-weighted estimate of replicate r is
    ``weights[r] @ per_participant_values``.
    """
    clusters, draws = replicate_draws(cluster_values, n_replicates, seed)
    weights = np.zeros((n_replicates, len(clusters)))
    for replicate in range(n_replicates):
        weights[replicate] = np.bincount(draws[replicate], minlength=len(clusters)) / len(clusters)
    return clusters, weights


def _interval(values: np.ndarray, point: float) -> dict[str, float]:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    return {
        "estimate": float(point),
        "ci_low": float(np.percentile(finite, 2.5)) if len(finite) else float("nan"),
        "ci_high": float(np.percentile(finite, 97.5)) if len(finite) else float("nan"),
        "bootstrap_replicates": int(len(finite)),
    }


def _weighted(weights: np.ndarray, per_participant: np.ndarray) -> np.ndarray:
    """Participant-weighted value of every replicate: (replicates, participants) shares times per-participant values.

    einsum rather than a BLAS product: the pinned numpy raises spurious floating-point flags in
    matrix products on this hardware, and the values are checked finite here instead.
    """
    values = np.asarray(per_participant, dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("per-participant values must be finite")
    return np.einsum("rp,p...->r...", weights, values)


def _participant_mean_interval(weights: np.ndarray, per_participant: np.ndarray) -> dict[str, float]:
    return _interval(_weighted(weights, per_participant), float(np.mean(per_participant)))


def _frame_checks(frame: pd.DataFrame, pair: str, cluster: str) -> None:
    if pair not in PAIR_COLUMN:
        raise ValueError(f"pair must be one of {PAIRS}, got {pair!r}")
    missing = [name for name in REQUIRED_COLUMNS if name != CLUSTER and name not in frame.columns]
    if cluster not in frame.columns:
        missing.insert(0, cluster)
    if missing:
        raise ValueError(f"frame lacks columns: {missing}")
    if frame[cluster].isna().any():
        raise ValueError("the participant column has missing values")


def _sums(codes: np.ndarray, values: np.ndarray, n_participants: int) -> np.ndarray:
    return np.bincount(codes, weights=np.asarray(values, dtype=float), minlength=n_participants)


class _Scored:
    """Per-participant sums of one policy under one noticing and confirming probability."""

    def __init__(self, frame, flagged, pair, p_notice, p_confirm, delete_cost, codes, n_participants,
                 reselect_accuracy):
        self.n_participants = n_participants
        seconds = frame["recorded_flashes"].to_numpy(dtype=float) * SECONDS_PER_FLASH + PAUSE_SECONDS
        correct_fused = frame["fused_correct"].to_numpy() == 1
        in_pair = frame[PAIR_COLUMN[pair]].to_numpy() == 1
        capture = frame["prior_capture"].to_numpy(dtype=float)
        counts = np.maximum(np.bincount(codes, minlength=n_participants), 1)
        spent, delivered, residual = selection_costs(
            correct_fused, flagged, in_pair, 0.0, p_notice, p_confirm, reselect_accuracy[codes], delete_cost)
        self.time_at_zero_cost = _sums(codes, spent * seconds, n_participants)
        self.flagged_time = _sums(codes, flagged * seconds, n_participants)
        self.correct = _sums(codes, delivered, n_participants)
        self.residual_errors_per_100 = 100.0 * _sums(codes, residual, n_participants) / counts
        self.residual_captures_per_100 = 100.0 * _sums(codes, residual * capture, n_participants) / counts

    def cpm(self, c) -> np.ndarray:
        """Per-participant correct characters per minute at cost(s) ``c`` (scalar, or (G,) for a (P, G) result)."""
        grid = np.asarray(c, dtype=float)
        if grid.ndim == 0:
            return 60.0 * self.correct / (self.time_at_zero_cost + grid * self.flagged_time)
        return 60.0 * self.correct[:, None] / (self.time_at_zero_cost[:, None] + grid[None, :] * self.flagged_time[:, None])


ACCURACY_BASES = ("own", "leave_one_out")


def reselect_accuracies(codes: np.ndarray, fused_correct: np.ndarray, n_participants: int,
                        basis: str = "own") -> np.ndarray:
    """Per-participant reselection accuracy: the participant's own fused accuracy, or (``leave_one_out``)
    the pooled fused accuracy of every other participant's selections."""
    if basis not in ACCURACY_BASES:
        raise ValueError(f"accuracy basis must be one of {ACCURACY_BASES}, got {basis!r}")
    counts = np.bincount(codes, minlength=n_participants).astype(float)
    correct = _sums(codes, fused_correct, n_participants)
    if basis == "own":
        return correct / counts
    if n_participants < 2:
        raise ValueError("leave-one-out accuracy needs at least two participants")
    return (correct.sum() - correct) / (counts.sum() - counts)


def _prepare(frame, pair, cluster, accuracy_basis="own"):
    _frame_checks(frame, pair, cluster)
    codes, clusters = pd.factorize(frame[cluster].to_numpy(), sort=False)
    n_participants = len(clusters)
    accuracy = reselect_accuracies(codes, frame["fused_correct"].to_numpy(dtype=float), n_participants,
                                   accuracy_basis)
    if not (accuracy > 0).all():
        raise ValueError("a participant with fused accuracy 0 has no finite reselection cost: "
                         f"{list(np.asarray(clusters)[accuracy <= 0])}")
    return codes, np.asarray(clusters), accuracy


def _resolve_weights(weights, clusters, n_replicates, seed):
    if weights is None:
        weights_clusters, matrix = bootstrap_weights(clusters, n_replicates, seed)
    else:
        weights_clusters, matrix = weights
    if list(weights_clusters) != list(clusters):
        raise ValueError("bootstrap weights were drawn for different participants than the frame holds")
    return matrix


def no_confirmation_summary(frame: pd.DataFrame, p_notice: float, *, n_replicates: int = N_BOOTSTRAP,
                            seed: int = SEED, delete_cost: float = DELETE_COST, cluster: str = CLUSTER,
                            weights=None, accuracy_basis: str = "own") -> dict:
    """Characters per minute, residual errors and residual prior captures with no confirmation at all."""
    codes, clusters, accuracy = _prepare(frame, "sources", cluster, accuracy_basis)
    matrix = _resolve_weights(weights, clusters, n_replicates, seed)
    flagged = np.zeros(len(frame), dtype=bool)
    scored = _Scored(frame, flagged, "sources", p_notice, 1.0, delete_cost, codes, len(clusters), accuracy)
    return {
        "n_selections": int(len(frame)),
        "n_participants": int(len(clusters)),
        "cpm": _participant_mean_interval(matrix, scored.cpm(0.0)),
        "residual_errors_per_100": _participant_mean_interval(matrix, scored.residual_errors_per_100),
        "residual_prior_captures_per_100": _participant_mean_interval(matrix, scored.residual_captures_per_100),
        "accuracy_basis": accuracy_basis,
        "reselection_accuracy_participant_weighted": float(np.mean(accuracy)),
        "reselection_accuracy_participant_minimum": float(np.min(accuracy)),
    }


def confirmation_summary(
    frame: pd.DataFrame,
    flag_signal: str,
    rate: float | None,
    pair: str,
    c: float,
    p_notice: float,
    p_confirm: float,
    *,
    n_replicates: int = N_BOOTSTRAP,
    seed: int = SEED,
    n_folds: int = N_FOLDS,
    fold_seed: int = FOLD_SEED,
    delete_cost: float = DELETE_COST,
    cluster: str = CLUSTER,
    flagged=None,
    weights=None,
    c_grid=BREAK_EVEN_GRID,
    accuracy_basis: str = "own",
) -> dict:
    """One flag-and-confirm policy scored against no confirmation (module docstring).

    ``frame`` needs the columns of ``build_confirmation_frame`` (one row per selection). ``flagged``
    (boolean per row) overrides the held-out flags of ``policy_flags``; ``weights`` is a
    ``bootstrap_weights`` result shared across calls. The user's reselection accuracy is the
    participant's fused accuracy over all of their selections (``accuracy_basis="own"``) or the pooled
    fused accuracy of the other participants (``"leave_one_out"``). Every estimate is participant-weighted.
    """
    if c < 0:
        raise ValueError("c must be non-negative")
    codes, clusters, accuracy = _prepare(frame, pair, cluster, accuracy_basis)
    matrix = _resolve_weights(weights, clusters, n_replicates, seed)
    n_participants = len(clusters)
    if flagged is None:
        flags = policy_flags(frame, flag_signal, rate, n_folds, fold_seed, cluster)
    else:
        flags = np.asarray(flagged, dtype=bool)
        if flags.shape != (len(frame),):
            raise ValueError("flagged must hold one boolean per selection")
    grid = np.asarray(c_grid, dtype=float)
    policy = _Scored(frame, flags, pair, p_notice, p_confirm, delete_cost, codes, n_participants, accuracy)
    baseline = _Scored(frame, np.zeros(len(frame), dtype=bool), pair, p_notice, p_confirm, delete_cost,
                       codes, n_participants, accuracy)

    cpm_policy = policy.cpm(c)
    cpm_baseline = baseline.cpm(0.0)
    paired = {
        "cpm": _participant_mean_interval(matrix, cpm_policy),
        "cpm_no_confirmation": _participant_mean_interval(matrix, cpm_baseline),
        "cpm_difference": _participant_mean_interval(matrix, cpm_policy - cpm_baseline),
        "residual_errors_per_100": _participant_mean_interval(matrix, policy.residual_errors_per_100),
        "residual_errors_per_100_no_confirmation": _participant_mean_interval(
            matrix, baseline.residual_errors_per_100),
        "residual_errors_per_100_difference": _participant_mean_interval(
            matrix, policy.residual_errors_per_100 - baseline.residual_errors_per_100),
        "residual_prior_captures_per_100": _participant_mean_interval(matrix, policy.residual_captures_per_100),
        "residual_prior_captures_per_100_no_confirmation": _participant_mean_interval(
            matrix, baseline.residual_captures_per_100),
        "residual_prior_captures_per_100_difference": _participant_mean_interval(
            matrix, policy.residual_captures_per_100 - baseline.residual_captures_per_100),
    }

    # break-even confirmation cost: the largest grid cost at which characters per minute are at least
    # those of no confirmation (0 when none does); decreasing in c, so those costs form an interval
    gap_at_zero_cost = float((policy.cpm(0.0) - cpm_baseline).mean())
    difference = policy.cpm(grid) - cpm_baseline[:, None]
    point_gap = difference.mean(axis=0)
    replicate_gap = _weighted(matrix, difference)
    at_least_baseline = point_gap >= -_TOLERANCE
    break_even_point = float(grid[at_least_baseline].max()) if at_least_baseline.any() else 0.0
    replicate_ok = replicate_gap >= -_TOLERANCE
    break_even_draws = np.where(replicate_ok.any(axis=1), np.where(replicate_ok, grid, -np.inf).max(axis=1), 0.0)
    break_even = _interval(break_even_draws, break_even_point)
    break_even["capped_at_grid_maximum"] = bool(at_least_baseline.size and at_least_baseline[-1])
    break_even["grid_maximum"] = float(grid[-1])

    # what was flagged
    in_pair = frame[PAIR_COLUMN[pair]].to_numpy() == 1
    errors = frame["fused_correct"].to_numpy() == 0
    captures = frame["prior_capture"].to_numpy() == 1
    n_flagged_by = _sums(codes, flags, n_participants)
    n_in_pair_flagged = _sums(codes, flags & in_pair, n_participants)
    n_by = np.bincount(codes, minlength=n_participants)
    has_flags = n_flagged_by > 0
    share = np.where(has_flags, n_in_pair_flagged / np.maximum(n_flagged_by, 1), 0.0)
    share_draws_num = _weighted(matrix, share)
    share_draws_den = _weighted(matrix, has_flags.astype(float))
    with np.errstate(invalid="ignore", divide="ignore"):
        share_draws = np.where(share_draws_den > 0, share_draws_num / share_draws_den, np.nan)
    share_point = float(share[has_flags].mean()) if has_flags.any() else float("nan")
    distinct = frame["pair_sources_distinct"].to_numpy() == 1
    flagged_summary = {
        "n": int(flags.sum()),
        "rate": _participant_mean_interval(matrix, n_flagged_by / n_by),
        "rate_selection_weighted": float(flags.mean()),
        "n_participants_with_flags": int(has_flags.sum()),
        "target_in_pair_share": _interval(share_draws, share_point),
        "target_in_pair_share_selection_weighted": float((flags & in_pair).sum() / flags.sum()) if flags.any() else float("nan"),
        "single_candidate_share": float((flags & ~distinct).sum() / flags.sum()) if flags.any() else float("nan"),
        "fused_errors": {"n": int(errors.sum()), "flagged": int((flags & errors).sum()),
                         "flagged_with_target_in_pair": int((flags & errors & in_pair).sum())},
        "prior_captures": {"n": int(captures.sum()), "flagged": int((flags & captures).sum()),
                           "flagged_with_target_in_pair": int((flags & captures & in_pair).sum())},
    }
    n_unscored = 0
    if flag_signal in RATE_SIGNALS:
        n_unscored = int(frame[flag_signal].isna().sum())
    return {
        "flag_signal": flag_signal,
        "rate_target": rate,
        "pair": pair,
        "c": float(c),
        "p_notice": float(p_notice),
        "p_confirm": float(p_confirm),
        "accuracy_basis": accuracy_basis,
        "n_selections": int(len(frame)),
        "n_participants": int(n_participants),
        "n_unscored_not_flagged": n_unscored,
        "flagged": flagged_summary,
        **paired,
        "break_even_c": break_even,
        "confirmation_helps_at_zero_cost": bool(gap_at_zero_cost > _TOLERANCE),
        "cpm_difference_at_zero_cost": gap_at_zero_cost,
    }
