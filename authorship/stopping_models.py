"""Learned commit models for the dynamic-stopping replay: per-flash features, the fit and the commit.

Rule P7 replays a selection flash by flash and commits at the first flash where a logistic model of the
run-time signals predicts, with probability at least ``tau``, that the current fused argmax is the target
character. Rule P8 is P7 with the prior share (1 - NCF) added. P7v and P8v are their neural-fallback twins:
a selection that never reaches ``tau`` emits the neural argmax at its last recorded flash instead of the
fused argmax, as P2v to P6v do in ``scripts/dynamic_stopping.py``.

Features of every flash (``FEATURES``), read from the neural term ``q`` as it enters the fusion (the neural
posterior itself at beta 1), the language-model prior ``p`` and the fused posterior ``f``:

* fused_top_p, fused_entropy_bits: max f and the entropy of f;
* neural_top_p, neural_entropy_bits: max q and the entropy of q;
* neural_support: q at the fused argmax; disagreement: 1 when the argmax of q and f differ;
* prior_support: p at the fused argmax; prior_top_p, prior_entropy_bits: max p and the entropy of p;
* flash_index: the 1-based flash count.

P8 adds ``prior_share`` and ``ncf_missing``. The prior share is ``source_shares`` (1 - NCF with the tempered
reference); where it is undefined (both divergence terms at most 1e-12, so both sources are flat) it is
entered as 0 with ``ncf_missing`` = 1, so no NaN ever reaches the model, and the missing count is kept.
Probabilities are floored at 1e-12 before any feature, as ``measures.signal_table`` floors them, so a flash's
features equal that table's signals for the same posteriors (tested).

The model (``fit_commit_model``) standardises the features and fits ``LogisticRegression(C=1.0,
max_iter=1000)`` to the label "the current fused argmax is the target". With no class weights (the default) it
estimates the probability that the current fused argmax is the target, on the same scale as P1's threshold on the
fused top probability; ``class_weight="balanced"`` is kept as a sensitivity (sklearn computes those weights from
row counts, so they ignore the selection weights below). Each group of rows (a selection) carries the same total
weight, so long recordings do not dominate. Rows are those of the model's domain, flashes whose fused top
probability is at least ``DOMAIN_FUSED_TOP_P`` (0.5); a flash below it is outside the domain and cannot commit.
A flash where both sources are flat has a fused top probability of 1/36, so the domain never holds one: within
the domain ``ncf_missing`` is always 0, and the indicator only guards the features of flashes outside it.
``fit_fold_models`` fits one model per participant fold on the other folds' rows only. ``commit_probability``
evaluates a fitted model without any matrix product, so the score of a flash does not depend on the BLAS library
or its threads.
"""

from __future__ import annotations

import warnings
from typing import NamedTuple

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from authorship.attribution import N_SYMBOLS, PROBABILITY_FLOOR
from authorship.source_shares import source_shares

FEATURES = ("fused_top_p", "fused_entropy_bits", "neural_top_p", "neural_entropy_bits", "neural_support",
            "disagreement", "prior_support", "prior_top_p", "prior_entropy_bits", "flash_index")
NCF_FEATURES = ("prior_share", "ncf_missing")
# A flash whose fused top probability is below this is outside the model's domain: no training row and no
# commit (the lowest commit threshold of the replay is 0.5, so P1 never commits there either).
DOMAIN_FUSED_TOP_P = 0.5
CAP_FALLBACKS = ("fused", "neural")
C = 1.0
MAX_ITER = 1000
# The primary model has no class weights; "balanced" is the sensitivity.
CLASS_WEIGHTS = (None, "balanced")
# NumPy 2.0 with Apple Accelerate raises floating-point flags inside matmul for ordinary finite products
# (measures.MATMUL_WARNING); only those warnings are silenced, and only around the fit.
MATMUL_WARNING = r".*encountered in matmul"


def feature_names(*, with_ncf: bool) -> tuple[str, ...]:
    """The model's feature columns: FEATURES, plus the prior share and its missing indicator for P8."""
    return FEATURES + NCF_FEATURES if with_ncf else FEATURES


def _entropy_bits(rows: np.ndarray) -> np.ndarray:
    return -np.sum(rows * np.log2(rows), axis=-1)


def flash_signals(neural_path, priors, beta: float = 1.0) -> dict[str, np.ndarray]:
    """Per-flash posteriors and features of one selection under K priors at once.

    ``neural_path`` is the (R, 36) neural posterior after each flash and ``priors`` one prior (36,) or K
    priors (K, 36). Returns arrays over (K, R): ``fused`` (K, R, 36), ``fused_argmax``, ``fused_top_p``,
    ``ncf`` (NaN where undefined), ``ncf_missing`` (bool), ``features`` (K, R, 12: FEATURES then the prior
    share coded 0 where missing and its indicator), and ``neural_argmax`` (R,) of the neural term ``q``.
    The fused posterior and NCF come from ``source_shares`` on the stacked rows.
    """
    path = np.asarray(neural_path, dtype=float)
    if path.ndim != 2 or path.shape[1] != N_SYMBOLS or len(path) < 1:
        raise ValueError(f"neural_path must have shape (n_flashes >= 1, {N_SYMBOLS})")
    prior_rows = np.asarray(priors, dtype=float)
    if prior_rows.ndim == 1:
        prior_rows = prior_rows[None, :]
    if prior_rows.ndim != 2 or prior_rows.shape[1] != N_SYMBOLS:
        raise ValueError(f"priors must have shape (36,) or (K, {N_SYMBOLS})")
    n_priors, n_rows = len(prior_rows), len(path)
    shares = source_shares(np.tile(path, (n_priors, 1)), np.repeat(prior_rows, n_rows, axis=0), beta)
    fused = shares["fused"].reshape(n_priors, n_rows, N_SYMBOLS)
    reference = np.asarray(shares["reference"]).reshape(n_priors, n_rows, N_SYMBOLS)[0]
    ncf = shares["ncf"].reshape(n_priors, n_rows)
    share = shares["prior_share"].reshape(n_priors, n_rows)

    f = np.maximum(fused, PROBABILITY_FLOOR)
    q = np.maximum(reference, PROBABILITY_FLOOR)
    p = np.maximum(prior_rows, PROBABILITY_FLOOR)
    fused_argmax = f.argmax(axis=-1)
    neural_argmax = q.argmax(axis=-1)
    fused_top = np.take_along_axis(f, fused_argmax[..., None], axis=-1)[..., 0]
    neural_support = q[np.arange(n_rows)[None, :], fused_argmax]
    prior_support = np.take_along_axis(p, fused_argmax, axis=1)
    shape = (n_priors, n_rows)
    missing = np.isnan(share)
    features = np.stack([
        fused_top,
        _entropy_bits(f),
        np.broadcast_to(q.max(axis=-1), shape),
        np.broadcast_to(_entropy_bits(q), shape),
        neural_support,
        (fused_argmax != neural_argmax[None, :]).astype(float),
        prior_support,
        np.broadcast_to(p.max(axis=-1)[:, None], shape),
        np.broadcast_to(_entropy_bits(p)[:, None], shape),
        np.broadcast_to(np.arange(1, n_rows + 1, dtype=float), shape),
        np.where(missing, 0.0, share),
        missing.astype(float),
    ], axis=-1)
    return {"fused": fused, "fused_argmax": fused_argmax, "fused_top_p": fused_top, "ncf": ncf,
            "ncf_missing": missing, "features": features, "neural_argmax": neural_argmax}


def flash_features(neural_path, prior, beta: float = 1.0, *, with_ncf: bool) -> np.ndarray:
    """(n_flashes, k) model features of one selection under one prior (module docstring)."""
    prior_row = np.asarray(prior, dtype=float)
    if prior_row.shape != (N_SYMBOLS,):
        raise ValueError(f"prior must have shape ({N_SYMBOLS},)")
    features = flash_signals(neural_path, prior_row, beta)["features"][0]
    return features if with_ncf else features[:, :len(FEATURES)]


def _finite_matrix(features, name: str = "features") -> np.ndarray:
    matrix = np.asarray(features, dtype=float)
    if not np.isfinite(matrix).all():
        raise ValueError(f"{name} must be finite: code a missing value with its indicator first")
    return matrix


def fit_commit_model(features, labels, groups, *, group_weights: dict | None = None,
                     class_weight: str | None = None) -> Pipeline:
    """StandardScaler, then LogisticRegression(C=1.0, max_iter=1000, class_weight=class_weight).

    ``labels`` are 1 where the current fused argmax is the target character. ``groups`` names the group of
    each row (a selection, or a selection under one context); every group carries the same total weight,
    ``group_weights[g]`` (default 1), spread evenly over its rows and passed to the classifier as sample
    weights (on top of the class weights when ``class_weight="balanced"``, which sklearn derives from row
    counts). Raises on a non-finite feature, a single class or an unknown class weighting.
    """
    matrix = _finite_matrix(features)
    if matrix.ndim != 2:
        raise ValueError("features must be a (rows, k) matrix")
    y = np.asarray(labels)
    if y.shape != (len(matrix),) or not np.isin(y, (0, 1)).all():
        raise ValueError("labels must be one 0/1 value per row")
    group_array = np.asarray(groups)
    if group_array.shape != (len(matrix),):
        raise ValueError("groups must name one group per row")
    if np.unique(y).size < 2:
        raise ValueError("the training rows must hold both classes")
    if class_weight not in CLASS_WEIGHTS:
        raise ValueError(f"class_weight must be one of {CLASS_WEIGHTS}, got {class_weight!r}")
    names, index, counts = np.unique(group_array, return_inverse=True, return_counts=True)
    totals = np.ones(len(names)) if group_weights is None else np.array([float(group_weights[g]) for g in names])
    weights = totals[index] / counts[index]
    model = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=MAX_ITER, class_weight=class_weight))
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=MATMUL_WARNING, category=RuntimeWarning)
        model.fit(matrix, y.astype(np.int64), logisticregression__sample_weight=weights)
    return model


def commit_probability(model: Pipeline, features) -> np.ndarray:
    """The fitted model's probability for every row of ``features`` (any leading shape), with no matrix product."""
    matrix = _finite_matrix(features)
    scaler, classifier = model[0], model[-1]
    scaled = (matrix - scaler.mean_) / scaler.scale_
    logit = np.einsum("...j,j->...", scaled, classifier.coef_[0], optimize=False) + classifier.intercept_[0]
    return 1.0 / (1.0 + np.exp(-logit))


def fit_fold_models(features, labels, groups, participants, fold_of: dict, *,
                    group_weights: dict | None = None, class_weight: str | None = None) -> dict[int, Pipeline]:
    """One commit model per participant fold, fitted on the rows of every other fold only.

    ``participants`` gives each row's participant and ``fold_of`` each participant's fold. The model of fold k
    never sees a row of a participant in fold k. A row whose participant has no fold raises.
    """
    participant_array = np.asarray(participants)
    unknown = sorted({p for p in participant_array.tolist() if p not in fold_of}, key=str)
    if unknown:
        raise ValueError(f"{len(unknown)} participant(s) have no fold: {unknown[:5]}")
    row_fold = np.array([fold_of[p] for p in participant_array.tolist()], dtype=int)
    matrix = np.asarray(features, dtype=float)
    y = np.asarray(labels)
    group_array = np.asarray(groups)
    models = {}
    for fold in sorted(set(fold_of.values())):
        train = row_fold != fold
        models[fold] = fit_commit_model(matrix[train], y[train], group_array[train], group_weights=group_weights,
                                        class_weight=class_weight)
    return models


class ModelCommit(NamedTuple):
    """Where a commit-model rule commits: the 1-based flash, whether it was capped, and the argmax it emits."""

    n_flashes: int
    capped: bool
    emits: str


def commit_flash(scores, tau: float, n_flashes: int, *, cap_fallback: str, eligible=None) -> ModelCommit:
    """Commit at the first flash whose score is at least ``tau``, else at the last flash (capped).

    ``scores`` holds the model probability at each of the ``n_flashes`` flashes and ``eligible`` (default
    all) the flashes inside the model's domain; a flash outside it cannot commit. A triggered commit emits the
    fused argmax; a capped commit emits the fused argmax under ``cap_fallback="fused"`` (P7, P8) and the
    neural argmax under ``"neural"`` (P7v, P8v).
    """
    if cap_fallback not in CAP_FALLBACKS:
        raise ValueError(f"cap_fallback must be one of {CAP_FALLBACKS}, got {cap_fallback!r}")
    values = np.asarray(scores, dtype=float)
    if values.shape != (n_flashes,) or n_flashes < 1:
        raise ValueError("scores must hold one value for each of n_flashes >= 1 flashes")
    if not np.isfinite(values).all():
        raise ValueError("scores must be finite")
    if np.isnan(tau):
        raise ValueError("tau must not be NaN")
    mask = np.ones(n_flashes, dtype=bool) if eligible is None else np.asarray(eligible, dtype=bool)
    if mask.shape != (n_flashes,):
        raise ValueError("eligible must hold one flag per flash")
    satisfied = mask & (values >= tau)
    if satisfied.any():
        return ModelCommit(int(np.argmax(satisfied)) + 1, False, "fused")
    return ModelCommit(n_flashes, True, cap_fallback)


def first_commits(scores, eligible, taus) -> tuple[np.ndarray, np.ndarray]:
    """``commit_flash`` for K score rows and every threshold at once.

    Returns the zero-based commit index and whether the commit was capped, each of shape (K, T).
    """
    values = np.asarray(scores, dtype=float)
    mask = np.asarray(eligible, dtype=bool)
    thresholds = np.asarray(taus, dtype=float)
    if values.ndim != 2 or mask.shape != values.shape:
        raise ValueError("scores and eligible must both be (K, n_flashes)")
    if not np.isfinite(values).all() or np.isnan(thresholds).any():
        raise ValueError("scores and thresholds must be finite")
    satisfied = mask[:, None, :] & (values[:, None, :] >= thresholds[None, :, None])
    reached = satisfied.any(axis=-1)
    index = np.where(reached, satisfied.argmax(axis=-1), values.shape[1] - 1)
    return index, ~reached
