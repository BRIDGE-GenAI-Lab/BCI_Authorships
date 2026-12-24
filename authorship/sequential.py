"""Replay a selection flash by flash and decide when a stopping rule would commit.

The engine consumes a neural posterior path (the 36-symbol posterior after each flash, as
produced by ``authorship.flashes.posterior_path``) and a language-model prior, fuses them at
every flash with the same function the attribution analysis uses (``attribution.fuse``) and
commits at the first flash that satisfies the chosen rule. It reports what was emitted, how
confident each source was at the commit, the neural contribution fraction, and whether the
prior rather than the neural evidence carried the commit past its threshold.

Stopping rules (``tau`` is the confidence threshold, written ``max(.)`` for a top probability):

* P0   neural evidence only: ``max(n_t) >= tau``, emit ``argmax n_t``.
* P1   fused: ``max(f_t) >= tau``, emit ``argmax f_t``.
* P1a  as P1 with the prior replaced by ``0.9 * prior + 0.1 / 36``.
* P2   P1 and the neural probability of the fused argmax ``n_t[argmax f_t] >= tau_n``.
* P3   P1 and ``argmax n_t == argmax f_t``.
* P4   P1 and the neural contribution fraction ``NCF(f_t, n_t, prior) >= kappa``.
* P5   P1 and the neural top probability ``max(n_t) >= tau_c`` (a neural-confidence floor).
* P6   P1 and the prior's pull ``D(f_t||n_t) <= delta`` bits (a cap on how far the prior moves the
       fused posterior from the neural term as it enters the fusion, which is ``n_t`` at beta 1).

Conventions shared with the rest of the package: the argmax of a tie is the lowest index (numpy
``argmax``, as in ``attribution_row``); the neural contribution fraction is
``D(f||prior) / (D(f||prior) + D(f||n))`` with Kullback-Leibler divergence in bits, computed on
probabilities floored at 1e-12, exactly as in ``attribution_row``. When the prior is uniform it is
1 by definition: the prior cannot displace the posterior. The prior's pull of P6 is the second term
of that fraction, ``D(f||n)`` in bits on the same floored probabilities (``prior_displacement_bits``
of ``attribution_row``). By Pinsker's inequality it bounds the change the prior makes to any symbol's
probability by ``sqrt(delta * ln 2 / 2)``.

Everything is evaluated for all flashes of a selection at once (one fused path per call, the first
satisfying flash found with an argmax on a boolean array), so replaying thousands of selections
over hundreds of rule and threshold cells is a matter of minutes.
"""

from __future__ import annotations

from typing import NamedTuple, Sequence

import numpy as np

from authorship.attribution import N_SYMBOLS, PROBABILITY_FLOOR
from authorship.calibration import fit_temperature

RULES = ("P0", "P1", "P1a", "P2", "P3", "P4", "P5", "P6")

# What a capped commit (no flash satisfied the rule) emits at the last flash: the fused argmax
# (the specified rule, default) or the neural argmax. Under P0 both are the neural argmax.
CAP_FALLBACKS = ("fused", "neural")

# Share of the language-model prior kept by rule P1a; the rest is uniform.
P1A_PRIOR_WEIGHT = 0.9

# Same sum tolerance as attribution._validate: np.isclose(total, 1.0, atol=1e-6) with the default
# rtol of 1e-5, i.e. an absolute error of up to 1.1e-5 on a unit total is accepted.
_SUM_TOLERANCE = 1e-6
# A prior within this distance of 1/36 at every symbol counts as uniform for the NCF.
_UNIFORM_TOLERANCE = 1e-9
# Same threshold as attribution_row below which the two displacements are treated as zero.
_NCF_TOTAL_FLOOR = 1e-12

_UNIFORM = np.full(N_SYMBOLS, 1.0 / N_SYMBOLS)


class Commit(NamedTuple):
    """Outcome of replaying one selection under one stopping rule.

    ``n_flashes`` is the 1-based flash count at the commit, ``emitted`` the symbol index emitted
    (the neural argmax under P0, the fused argmax otherwise, except the neural argmax for a capped
    commit replayed with ``cap_fallback="neural"``), ``neural_argmax`` /
    ``neural_top_p`` the neural argmax and its probability at that flash, ``fused_top_p`` the top
    probability of the fused posterior, ``ncf`` the neural contribution fraction of the fusion in
    force, ``prior_hastened`` True when the rule was satisfied at this flash with the fused
    posterior at or above ``tau`` while the neural posterior was below it (never under P0, never
    for a capped commit), ``reversal`` True when the emitted symbol is not the neural argmax, and
    ``capped`` True when no flash satisfied the rule and the selection was committed at its last
    flash.
    """

    n_flashes: int
    emitted: int
    neural_argmax: int
    neural_top_p: float
    fused_top_p: float
    ncf: float
    prior_hastened: bool
    reversal: bool
    capped: bool


# ---------------------------------------------------------------- validation and fusion


def _as_distribution_rows(values, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.ndim != 2 or array.shape[0] < 1 or array.shape[1] != N_SYMBOLS:
        raise ValueError(f"{name} must have shape (n_flashes >= 1, {N_SYMBOLS})")
    if not np.isfinite(array).all() or (array < 0).any():
        raise ValueError(f"{name} must be finite and non-negative")
    if not np.allclose(array.sum(axis=1), 1.0, atol=_SUM_TOLERANCE):
        raise ValueError(f"{name} rows must each sum to 1")
    return array


def _as_prior(values) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.shape != (N_SYMBOLS,):
        raise ValueError(f"prior must have shape ({N_SYMBOLS},)")
    if not np.isfinite(array).all() or (array < 0).any():
        raise ValueError("prior must be finite and non-negative")
    if not np.isclose(array.sum(), 1.0, atol=_SUM_TOLERANCE):
        raise ValueError(f"prior must sum to 1, got {array.sum()}")
    return array


def effective_prior(prior: np.ndarray, rule: str) -> np.ndarray:
    """The prior a rule fuses with: uniform (P0), ``0.9 * prior + 0.1 / 36`` (P1a), else ``prior``."""
    if rule not in RULES:
        raise ValueError(f"rule must be one of {RULES}, got {rule!r}")
    values = _as_prior(prior)
    if rule == "P0":
        return _UNIFORM.copy()
    if rule == "P1a":
        return P1A_PRIOR_WEIGHT * values + (1.0 - P1A_PRIOR_WEIGHT) / N_SYMBOLS
    return values


def _fuse_rows(neural_rows: np.ndarray, prior: np.ndarray) -> np.ndarray:
    """``attribution.fuse`` (beta = 1) applied to every row at once; rows are already validated."""
    log_fused = np.log(np.maximum(neural_rows, PROBABILITY_FLOOR)) + np.log(np.maximum(prior, PROBABILITY_FLOOR))
    log_fused -= log_fused.max(axis=1, keepdims=True)
    weights = np.exp(log_fused)
    return weights / weights.sum(axis=1, keepdims=True)


def _is_uniform(prior: np.ndarray) -> bool:
    return bool(np.all(np.abs(prior - 1.0 / N_SYMBOLS) <= _UNIFORM_TOLERANCE))


def _ncf_rows(fused: np.ndarray, neural: np.ndarray, prior: np.ndarray) -> np.ndarray:
    """Neural contribution fraction ``D(f||p) / (D(f||p) + D(f||n))`` for every row, in bits.

    Mirrors ``attribution_row`` (floored probabilities, the same 1e-12 total-displacement floor)
    with two explicit conventions. A uniform prior cannot displace the posterior, so the fraction
    is exactly 1 for every row, including the rows where both divergences are zero. For any other
    prior, rows whose total displacement is below the floor are NaN, as in ``attribution_row``;
    that needs the evidence to be uninformative and the prior to be within about 1e-6 of uniform,
    and a NaN never satisfies ``ncf >= kappa``.
    """
    n_rows = fused.shape[0]
    if _is_uniform(prior):
        return np.ones(n_rows)
    f = np.maximum(fused, PROBABILITY_FLOOR)
    n = np.maximum(neural, PROBABILITY_FLOOR)
    p = np.maximum(prior, PROBABILITY_FLOOR)
    log_f = np.log2(f)
    neural_displacement = np.sum(f * (log_f - np.log2(p)), axis=1)
    prior_displacement = np.sum(f * (log_f - np.log2(n)), axis=1)
    total = neural_displacement + prior_displacement
    defined = total > _NCF_TOTAL_FLOOR
    ncf = np.full(n_rows, np.nan)
    ncf[defined] = neural_displacement[defined] / total[defined]
    return ncf


def _prior_pull_rows(fused: np.ndarray, neural: np.ndarray) -> np.ndarray:
    """The prior's pull ``D(f||n)`` in bits over the last axis (rule P6), never NaN.

    The second term of ``_ncf_rows`` with the same floor and order of operations, so the scalar replay
    and the vectorised engine (which broadcasts ``fused`` of shape (K, R, 36) against ``neural`` of
    shape (1, R, 36)) compute the same value.
    """
    f = np.maximum(fused, PROBABILITY_FLOOR)
    n = np.maximum(neural, PROBABILITY_FLOOR)
    log_f = np.log2(f)
    return np.sum(f * (log_f - np.log2(n)), axis=-1)


# ---------------------------------------------------------------- replay


def replay_selection(
    neural_path: np.ndarray,
    prior: np.ndarray,
    *,
    rule: str,
    tau: float,
    tau_n: float | None = None,
    kappa: float | None = None,
    tau_c: float | None = None,
    delta: float | None = None,
    min_flashes: int = 0,
    cap_fallback: str = "fused",
) -> Commit:
    """Commit at the first flash that satisfies ``rule``, or at the last flash if none does.

    ``neural_path`` is the (n_flashes, 36) neural posterior after each flash and ``prior`` the
    36-symbol language-model prior. Flash counts are 1-based; only counts of at least
    ``max(1, min_flashes)`` can commit. When no eligible flash satisfies the rule (including
    ``min_flashes`` larger than the path) the selection commits at its last flash with
    ``capped=True``; that commit reports the last flash's state like any other. ``prior_hastened``
    is True only for a commit the rule triggered (not capped) at a flash where the fused top
    probability is at or above ``tau`` and the neural top probability is below it; a commit forced
    at the last flash was not hastened by the prior, so it is False whatever the last flash holds,
    including a P2 to P6 selection that stalled on its extra condition. ``ncf`` is computed against
    the prior the rule fuses with (the 0.9 mixture under P1a).

    The extra thresholds are read only by their rule: ``tau_n`` by P2, ``kappa`` by P4, ``tau_c``
    (floor on the neural top probability) by P5 and ``delta`` (cap in bits on the prior's pull
    ``D(f||n)``) by P6. P5 and P6 fuse with the prior itself, as P1 to P4 do.

    ``cap_fallback`` sets what a capped commit emits at the last flash: ``"fused"`` (default, the
    specified rules) the fused argmax, ``"neural"`` the neural argmax. Only the emission of a capped
    commit changes (and with it ``reversal``, which becomes False); a commit the rule triggered, and
    every other field, are the same under both. At the cap the fused argmax of P2 to P6 has failed
    the rule's source condition, so the neural fallback never lets the prior overrule the neural
    evidence there; under P3 with it, no commit ever differs from the neural argmax.
    """
    if rule not in RULES:
        raise ValueError(f"rule must be one of {RULES}, got {rule!r}")
    if rule == "P2" and tau_n is None:
        raise ValueError("rule P2 needs tau_n")
    if rule == "P4" and kappa is None:
        raise ValueError("rule P4 needs kappa")
    if rule == "P5" and tau_c is None:
        raise ValueError("rule P5 needs tau_c")
    if rule == "P6" and delta is None:
        raise ValueError("rule P6 needs delta")
    if cap_fallback not in CAP_FALLBACKS:
        raise ValueError(f"cap_fallback must be one of {CAP_FALLBACKS}, got {cap_fallback!r}")
    if min_flashes < 0:
        raise ValueError(f"min_flashes must be non-negative, got {min_flashes}")
    if np.isnan(tau):
        raise ValueError("tau must not be NaN")
    if rule == "P2" and np.isnan(tau_n):
        raise ValueError("tau_n must not be NaN")
    if rule == "P4" and np.isnan(kappa):
        raise ValueError("kappa must not be NaN")
    if rule == "P5" and np.isnan(tau_c):
        raise ValueError("tau_c must not be NaN")
    if rule == "P6" and np.isnan(delta):
        raise ValueError("delta must not be NaN")
    neural = _as_distribution_rows(neural_path, "neural_path")
    effective = effective_prior(prior, rule)

    n_total = neural.shape[0]
    start = max(1, int(min_flashes)) - 1  # zero-based index of the first eligible flash
    exhausted = start > n_total - 1
    first = n_total - 1 if exhausted else start
    n_rows = neural[first:]
    f_rows = _fuse_rows(n_rows, effective)
    n_max = n_rows.max(axis=1)
    f_max = f_rows.max(axis=1)
    n_argmax = n_rows.argmax(axis=1)
    f_argmax = f_rows.argmax(axis=1)

    if rule == "P0":
        satisfied = n_max >= tau
    else:
        satisfied = f_max >= tau
        if rule == "P2":
            support = n_rows[np.arange(len(n_rows)), f_argmax]
            satisfied &= support >= tau_n
        elif rule == "P3":
            satisfied &= n_argmax == f_argmax
        elif rule == "P4":
            candidates = np.flatnonzero(satisfied)
            if candidates.size:
                ncf_candidates = _ncf_rows(f_rows[candidates], n_rows[candidates], effective)
                satisfied[candidates] = ncf_candidates >= kappa
        elif rule == "P5":
            satisfied &= n_max >= tau_c
        elif rule == "P6":
            candidates = np.flatnonzero(satisfied)
            if candidates.size:
                satisfied[candidates] = _prior_pull_rows(f_rows[candidates], n_rows[candidates]) <= delta
    if exhausted:
        satisfied[:] = False

    capped = not bool(satisfied.any())
    index = len(satisfied) - 1 if capped else int(np.argmax(satisfied))
    neural_argmax = int(n_argmax[index])
    neural_at_cap = capped and cap_fallback == "neural"
    emitted = neural_argmax if rule == "P0" or neural_at_cap else int(f_argmax[index])
    neural_top = float(n_max[index])
    fused_top = float(f_max[index])
    ncf = float(_ncf_rows(f_rows[index : index + 1], n_rows[index : index + 1], effective)[0])
    return Commit(
        n_flashes=first + index + 1,
        emitted=emitted,
        neural_argmax=neural_argmax,
        neural_top_p=neural_top,
        fused_top_p=fused_top,
        ncf=ncf,
        prior_hastened=bool(not capped and rule != "P0" and fused_top >= tau and neural_top < tau),
        reversal=bool(emitted != neural_argmax),
        capped=capped,
    )


# ---------------------------------------------------------------- partial-flash calibration


def _fold_of_path(groups: np.ndarray, n_folds: int) -> np.ndarray:
    """Fold index of every path under ``GroupKFold(n_splits=n_folds)``.

    The split is the one ``calibration.calibrated_fusion_frame`` uses: one row per selection,
    grouped by participant, no shuffling, so it is deterministic given the group labels (a
    seed has nothing to act on) and a participant is never split across folds.
    """
    from sklearn.model_selection import GroupKFold

    labels = np.asarray(groups)
    if labels.ndim != 1:
        raise ValueError("groups must be one-dimensional")
    n_unique = len(np.unique(labels))
    if n_unique < n_folds:
        raise ValueError(
            f"{n_unique} groups is fewer than n_folds={n_folds}; "
            "reduce n_folds or supply groups with more distinct values"
        )
    fold_of = np.full(len(labels), -1, dtype=int)
    splitter = GroupKFold(n_splits=n_folds)
    for fold, (_, held_out) in enumerate(splitter.split(np.zeros((len(labels), 1)), groups=labels)):
        fold_of[held_out] = fold
    return fold_of


def _check_paths(paths: Sequence[np.ndarray]) -> list[np.ndarray]:
    """Every path as a validated (n_flashes >= 1, 36) array of finite, non-negative rows summing to 1."""
    return [_as_distribution_rows(path, f"paths[{position}]") for position, path in enumerate(paths)]


def _lookup_temperature(by_bin: dict[int, float], bin_index: int) -> float:
    """Temperature of a bin, or of the nearest lower bin when the bin has none."""
    if bin_index in by_bin:
        return by_bin[bin_index]
    lower = [key for key in by_bin if key < bin_index]
    if not lower:
        raise ValueError(f"no temperature for flash bin {bin_index} or any lower bin")
    return by_bin[max(lower)]


class PartialTemperatures(list):
    """Per-fold, per-bin temperatures together with the fold each participant was fitted in.

    A list with one ``{bin: temperature}`` dict per fold (``list[dict[int, float]]``, so indexing,
    ``len`` and iteration are those of the plain list ``fit_partial_temperatures`` is specified to
    return), carrying two extra attributes:

    * ``fold_of``: ``{participant label: fold index}`` as assigned when the temperatures were
      fitted. The temperatures of fold k never saw the rows of the participants mapped to k.
      ``calibrate_paths`` looks each path's participant up here instead of rebuilding folds, which
      would renumber them whenever the selections to calibrate differ from the ones fitted.
    * ``flashes_per_bin``: the bin width the temperatures were fitted with.
    """

    def __init__(self, temperatures, fold_of: dict, flashes_per_bin: int = 18):
        super().__init__(temperatures)
        if flashes_per_bin < 1:
            raise ValueError("flashes_per_bin must be at least 1")
        if any(not 0 <= fold < len(self) for fold in fold_of.values()):
            raise ValueError(f"every fold in fold_of must lie in [0, {len(self)})")
        self.fold_of = dict(fold_of)
        self.flashes_per_bin = int(flashes_per_bin)


def fit_partial_temperatures(
    paths: list[np.ndarray],
    targets: np.ndarray,
    groups: np.ndarray,
    flashes_per_bin: int = 18,
    n_folds: int = 5,
    seed: int = 0,
    train_participants=None,
) -> PartialTemperatures:
    """One temperature per flash-count bin for every cross-validation fold.

    With ``train_participants`` (strict nesting under an outer participant split) only the paths of those
    participants are fitted: the folds above are an inner ``GroupKFold`` over them, so a training participant's
    paths are calibrated with temperatures fitted on the other inner folds, and one extra fold (the last one)
    holds the temperatures fitted on every training path, which every other participant (the outer-test
    participants) takes. No temperature depends on a path outside the training set. Without it, nothing changes.

    Every path contributes its posterior after each flash count t (``path[t-1]``) with the
    selection's target symbol; the bin of a count is ``(t - 1) // flashes_per_bin``. Folds are
    ``GroupKFold(n_splits=n_folds)`` over the paths with ``groups`` (participants), as in
    ``calibrated_fusion_frame``. For fold k and bin b the temperature minimises the mean
    negative log-likelihood of the target (``calibration.fit_temperature``) over the rows of the
    other folds only, so the held-out fold's own rows never influence the temperature applied to
    them. A bin with no rows in the other folds (a long path confined to one fold) takes the
    temperature of the nearest lower bin in the same fold.

    Returns a ``PartialTemperatures``: a list with one ``{bin: temperature}`` dict per fold, in the
    order ``GroupKFold`` yields its folds, each holding every bin from 0 to the last bin any path
    reaches (so it is a ``list[dict[int, float]]``), whose ``fold_of`` attribute records the fold
    of every participant at fit time and whose ``flashes_per_bin`` records the bin width. Hand the
    object itself to ``calibrate_paths``.

    ``GroupKFold`` without shuffling is deterministic, as in ``calibrated_fusion_frame``, so
    ``seed`` is accepted for interface compatibility and has no effect on the split.
    """
    del seed  # the split has no randomness; see the docstring
    if train_participants is not None:
        return _fit_partial_temperatures_nested(paths, targets, groups, flashes_per_bin, n_folds, train_participants)
    if flashes_per_bin < 1:
        raise ValueError("flashes_per_bin must be at least 1")
    path_list = _check_paths(paths)
    target_array = np.asarray(targets)
    group_array = np.asarray(groups)
    if not len(path_list) == len(target_array) == len(group_array):
        raise ValueError("paths, targets and groups must have the same length")
    integer_targets = target_array.astype(int)
    if not np.array_equal(integer_targets, target_array):
        raise ValueError("targets must be integer symbol indices")
    target_array = integer_targets
    if len(target_array) and (target_array.min() < 0 or target_array.max() >= N_SYMBOLS):
        raise ValueError(f"targets must lie in [0, {N_SYMBOLS})")

    folds = _fold_of_path(group_array, n_folds)
    fold_of = {label: int(fold) for label, fold in zip(group_array.tolist(), folds.tolist())}
    n_bins = (max(len(path) for path in path_list) - 1) // flashes_per_bin + 1

    rows_by_bin: list[np.ndarray] = []
    targets_by_bin: list[np.ndarray] = []
    folds_by_bin: list[np.ndarray] = []
    for bin_index in range(n_bins):
        low, high = bin_index * flashes_per_bin, (bin_index + 1) * flashes_per_bin
        members = [i for i, path in enumerate(path_list) if len(path) > low]
        blocks = [path_list[i][low:high] for i in members]
        lengths = np.array([len(block) for block in blocks])
        rows_by_bin.append(np.concatenate(blocks))
        targets_by_bin.append(np.repeat(target_array[members], lengths))
        folds_by_bin.append(np.repeat(folds[members], lengths))

    temperatures: list[dict[int, float]] = []
    for fold in range(n_folds):
        by_bin: dict[int, float] = {}
        for bin_index in range(n_bins):
            training = folds_by_bin[bin_index] != fold
            if training.any():
                by_bin[bin_index] = float(
                    fit_temperature(rows_by_bin[bin_index][training], targets_by_bin[bin_index][training])
                )
            else:
                by_bin[bin_index] = _lookup_temperature(by_bin, bin_index)
        temperatures.append(by_bin)
    return PartialTemperatures(temperatures, fold_of, flashes_per_bin)


def _fit_partial_temperatures_nested(paths, targets, groups, flashes_per_bin: int, n_folds: int,
                                     train_participants) -> PartialTemperatures:
    """``fit_partial_temperatures`` restricted to the training participants (see its docstring)."""
    if flashes_per_bin < 1:
        raise ValueError("flashes_per_bin must be at least 1")
    path_list = _check_paths(paths)
    target_array = np.asarray(targets)
    group_array = np.asarray(groups)
    if not len(path_list) == len(target_array) == len(group_array):
        raise ValueError("paths, targets and groups must have the same length")
    integer_targets = target_array.astype(int)
    if not np.array_equal(integer_targets, target_array):
        raise ValueError("targets must be integer symbol indices")
    training = set(train_participants)
    labels = group_array.tolist()
    missing = sorted(training - set(labels), key=str)
    if missing:
        raise ValueError(f"training participants not in the paths: {missing[:5]}")
    members = [i for i, label in enumerate(labels) if label in training]
    train_paths = [path_list[i] for i in members]
    inner = fit_partial_temperatures(train_paths, integer_targets[members], group_array[members],
                                     flashes_per_bin=flashes_per_bin, n_folds=n_folds)
    n_bins = (max(len(path) for path in train_paths) - 1) // flashes_per_bin + 1
    full: dict[int, float] = {}
    for bin_index in range(n_bins):
        low, high = bin_index * flashes_per_bin, (bin_index + 1) * flashes_per_bin
        in_bin = [i for i, path in enumerate(train_paths) if len(path) > low]
        rows = np.concatenate([train_paths[i][low:high] for i in in_bin])
        lengths = [len(train_paths[i][low:high]) for i in in_bin]
        bin_targets = np.repeat(integer_targets[members][in_bin], lengths)
        full[bin_index] = float(fit_temperature(rows, bin_targets))
    outer = len(inner)
    fold_of = {**inner.fold_of, **{label: outer for label in labels if label not in training}}
    return PartialTemperatures([*inner, full], fold_of, flashes_per_bin)


def _apply_temperature_rows(rows: np.ndarray, temperature: float) -> np.ndarray:
    """``calibration.apply_temperature`` on every row of a block with one temperature."""
    scaled = np.power(np.maximum(rows, PROBABILITY_FLOOR), 1.0 / temperature)
    return scaled / scaled.sum(axis=1, keepdims=True)


def calibrate_paths(
    paths: list[np.ndarray],
    groups: np.ndarray,
    temperatures: PartialTemperatures,
) -> list[np.ndarray]:
    """Apply each participant's held-out fold temperatures to its own paths.

    ``temperatures`` must be the object ``fit_partial_temperatures`` returned. Each path takes the
    fold its participant was assigned when the temperatures were fitted (``temperatures.fold_of``),
    so it is only ever calibrated with temperatures fitted on the other folds, however the
    selections to calibrate relate to the ones fitted: a subset, a reordering, or a different
    decoder's paths of the same participants all keep the fit-time fold. A participant the fit
    never saw raises ValueError (no fold, no held-out temperature). The bin width is the one the
    temperatures were fitted with; a bin missing from a fold's dict takes the nearest lower bin's
    temperature. Returns new arrays; the inputs are left untouched.
    """
    if not isinstance(temperatures, PartialTemperatures):
        raise TypeError(
            "temperatures must be the object returned by fit_partial_temperatures, which carries "
            "the fold every participant was fitted in"
        )
    path_list = _check_paths(paths)
    group_array = np.asarray(groups)
    if group_array.ndim != 1 or len(path_list) != len(group_array):
        raise ValueError("paths and groups must have the same length")
    labels = group_array.tolist()
    unseen = sorted({label for label in labels if label not in temperatures.fold_of}, key=str)
    if unseen:
        raise ValueError(
            f"{len(unseen)} group(s) were not seen when the temperatures were fitted, so they have "
            f"no held-out fold: {unseen[:5]}"
        )
    bin_width = temperatures.flashes_per_bin
    calibrated: list[np.ndarray] = []
    for path, label in zip(path_list, labels):
        by_bin = temperatures[temperatures.fold_of[label]]
        out = np.empty_like(path)
        for low in range(0, len(path), bin_width):
            temperature = _lookup_temperature(by_bin, low // bin_width)
            out[low : low + bin_width] = _apply_temperature_rows(path[low : low + bin_width], temperature)
        calibrated.append(out)
    return calibrated


# ---------------------------------------------------------------- throughput measures


def _check_throughput_arguments(p: float, n: int, seconds: float) -> None:
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"p must lie in [0, 1], got {p}")
    if n < 2:
        raise ValueError(f"n must be at least 2, got {n}")
    if not seconds > 0.0:
        raise ValueError(f"seconds must be positive, got {seconds}")


def wolpaw_itr_bits_per_min(p: float, n: int, seconds: float) -> float:
    """Wolpaw (2002) information transfer rate in bits per minute.

    Bits per selection are ``log2(n) + p log2(p) + (1 - p) log2((1 - p) / (n - 1))``: ``log2(n)``
    at ``p = 1``, and 0 at or below chance (``p <= 1 / n``). Multiplied by 60 / ``seconds`` per
    selection.
    """
    _check_throughput_arguments(p, n, seconds)
    if p <= 1.0 / n:
        return 0.0
    bits = np.log2(n) + p * np.log2(p)
    if p < 1.0:
        bits += (1.0 - p) * np.log2((1.0 - p) / (n - 1))
    return float(bits * 60.0 / seconds)


def bci_utility_bits_per_min(p: float, n: int, seconds: float) -> float:
    """BCI utility in bits per minute: ``(2p - 1) log2(n - 1)`` per selection for ``p > 0.5``, else 0.

    Multiplied by 60 / ``seconds`` per selection.
    """
    _check_throughput_arguments(p, n, seconds)
    if p <= 0.5:
        return 0.0
    return float((2.0 * p - 1.0) * np.log2(n - 1) * 60.0 / seconds)
