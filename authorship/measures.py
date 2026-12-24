"""Per-selection signals set beside the neural contribution fraction, and the tools to compare them.

Every signal here is available at run time: it reads only the neural posterior ``n``, the
language-model prior ``p`` and the fused posterior ``f`` of one selection, never the intended
symbol. ``prior_share`` is 1 minus the neural contribution fraction (NCF) of ``attribution_row``.

Prior-share variants (``prior_share_variant``) re-express the same split with other divergences:
``share = d(f, n) / (d(f, n) + d(f, p))``, the distance of the fused posterior from the neural
posterior (how far the prior moved it) over the sum of both distances. ``kl`` is exactly 1 - NCF
(Kullback-Leibler divergence in bits, NaN where NCF is undefined); ``js`` (Jensen-Shannon
divergence in bits), ``hellinger`` (Hellinger distance) and ``tv`` (total variation) are 0 when
both distances are 0. ``logodds`` and ``shapley`` are the two formalisms of Table S14
(``attribution.log_odds_contribution`` and the prior's normalized ``attribution.shapley_contribution``),
evaluated at a given symbol: Table S14 uses the intended symbol; without a symbol the emitted
symbol (fused argmax) is used. Inputs are validated and floored at 1e-12 as in ``attribution_row``;
argmax ties go to the lowest index, as everywhere in the package.

``grouped_cv_auroc`` is the cross-validated discrimination of a feature set (standardized features,
L2 logistic regression with C = 1, participant-grouped folds, pooled out-of-fold predictions).
``bootstrap_cv_auroc`` resamples participants with replacement and refits that cross-validation in
every replicate for a base feature set and the same set plus one feature; replicate draws are those
of ``run_stats.cluster_bootstrap`` with the same seed, and each replicate's fold seed is fixed by its
index, so results do not depend on the number of worker processes.
"""

from __future__ import annotations

import math
import warnings
from concurrent.futures import ProcessPoolExecutor
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from authorship.attribution import (
    N_SYMBOLS,
    PROBABILITY_FLOOR,
    attribution_row,
    log_odds_contribution,
    shapley_contribution,
)
from authorship.flashes import posterior_path, unpack_membership

SIGNAL_NAMES = (
    "neural_top_p",
    "neural_entropy_bits",
    "neural_margin",
    "neural_support",
    "disagreement",
    "reversal_margin",
    "prior_top_p",
    "prior_entropy_bits",
    "fused_top_p",
    "prior_share",
)

# The simple set S of the head-to-head; S + prior_share is the extended set.
SIMPLE_SET = (
    "neural_support",
    "fused_top_p",
    "reversal_margin",
    "disagreement",
    "neural_top_p",
    "neural_entropy_bits",
    "prior_top_p",
)

# Direction in which each signal is read as a sign of trouble with the emitted symbol (+1: higher
# is more concerning). Fixed from the meaning of each signal; single-signal AUROC and AUPRC score
# sign * signal, so a value below 0.5 means the signal points the other way for that outcome.
CONCERN_SIGN = {
    "neural_top_p": -1,
    "neural_entropy_bits": 1,
    "neural_margin": -1,
    "neural_support": -1,
    "disagreement": 1,
    "reversal_margin": 1,
    "prior_top_p": 1,
    "prior_entropy_bits": -1,
    "fused_top_p": -1,
    "prior_share": 1,
}

DISTANCE_KINDS = ("js", "hellinger", "tv")
TARGET_KINDS = ("logodds", "shapley")
VARIANT_KINDS = ("kl",) + DISTANCE_KINDS + TARGET_KINDS

# Same floor as attribution_row: below it the two displacements count as zero.
TOTAL_FLOOR = 1e-12
_SUM_ATOL = 1e-6
_LOG_UNIFORM = np.log(1.0 / N_SYMBOLS)

DEFAULT_CLUSTER = "study_participant_id"


# ---------------------------------------------------------------- validation


def _validate_rows(values, name: str) -> np.ndarray:
    """(n, 36) probability rows, checked as attribution._validate checks one row, then floored."""
    array = np.asarray(values, dtype=float)
    if array.ndim == 1:
        array = array[None, :]
    if array.ndim != 2 or array.shape[1] != N_SYMBOLS:
        raise ValueError(f"{name} must have shape (n, {N_SYMBOLS})")
    if not np.isfinite(array).all() or (array < 0).any():
        raise ValueError(f"{name} must be finite and non-negative")
    totals = array.sum(axis=1)
    if not np.isclose(totals, 1.0, atol=_SUM_ATOL).all():
        raise ValueError(f"{name} rows must sum to 1")
    return np.maximum(array, PROBABILITY_FLOOR)


def _rows_index(values, n_rows: int, name: str) -> np.ndarray:
    index = np.asarray(values, dtype=np.int64).reshape(-1)
    if index.shape == (1,) and n_rows != 1:
        index = np.repeat(index, n_rows)
    if index.shape != (n_rows,) or (index < 0).any() or (index >= N_SYMBOLS).any():
        raise ValueError(f"{name} must hold one symbol index in [0, {N_SYMBOLS}) per row")
    return index


# ---------------------------------------------------------------- distances


def _distance_rows(first: np.ndarray, second: np.ndarray, kind: str) -> np.ndarray:
    if kind == "kl":
        return np.sum(first * (np.log2(first) - np.log2(second)), axis=1)
    if kind == "js":
        middle = 0.5 * (first + second)
        log_middle = np.log2(middle)
        return 0.5 * np.sum(first * (np.log2(first) - log_middle), axis=1) + 0.5 * np.sum(
            second * (np.log2(second) - log_middle), axis=1
        )
    if kind == "hellinger":
        return np.sqrt(0.5 * np.sum((np.sqrt(first) - np.sqrt(second)) ** 2, axis=1))
    if kind == "tv":
        return 0.5 * np.sum(np.abs(first - second), axis=1)
    raise ValueError(f"unknown distance kind: {kind}")


def distance(first, second, kind: str) -> float:
    """Jensen-Shannon divergence (bits), Hellinger distance or total variation between two rows."""
    if kind not in DISTANCE_KINDS:
        raise ValueError(f"distance kind must be one of {DISTANCE_KINDS}, got {kind!r}")
    a = _validate_rows(first, "first")
    b = _validate_rows(second, "second")
    return float(_distance_rows(a, b, kind)[0])


# ---------------------------------------------------------------- prior-share variants


def prior_share_variants(fused, neural, prior, kind: str, target_index=None) -> np.ndarray:
    """Vectorized prior_share_variant over (n, 36) rows; target_index is per row (or one value)."""
    if kind not in VARIANT_KINDS:
        raise ValueError(f"kind must be one of {VARIANT_KINDS}, got {kind!r}")
    f = _validate_rows(fused, "p_fused")
    n = _validate_rows(neural, "p_neural")
    p = _validate_rows(prior, "p_lm")
    if not f.shape == n.shape == p.shape:
        raise ValueError("p_fused, p_neural and p_lm must have the same shape")
    rows = np.arange(len(f))
    if kind == "kl":
        neural_displacement = _distance_rows(f, p, "kl")
        prior_displacement = _distance_rows(f, n, "kl")
        total = neural_displacement + prior_displacement
        share = np.full(len(f), np.nan)
        defined = total > TOTAL_FLOOR
        share[defined] = 1.0 - neural_displacement[defined] / total[defined]
        return share
    if kind in DISTANCE_KINDS:
        from_neural = _distance_rows(f, n, kind)
        from_prior = _distance_rows(f, p, kind)
        total = from_neural + from_prior
        share = np.zeros(len(f))
        defined = total > TOTAL_FLOOR
        share[defined] = from_neural[defined] / total[defined]
        return share
    index = f.argmax(axis=1) if target_index is None else _rows_index(target_index, len(f), "target_index")
    log_n = np.log(n[rows, index])
    log_p = np.log(p[rows, index])
    if kind == "logodds":
        neural_shift = log_n - _LOG_UNIFORM
        prior_shift = log_p - _LOG_UNIFORM
        total = neural_shift + prior_shift
        share = np.full(len(f), np.nan)
        defined = np.abs(total) >= TOTAL_FLOOR
        share[defined] = prior_shift[defined] / total[defined]
        return share
    log_f = np.log(f[rows, index])
    neural_shapley = 0.5 * (log_n - _LOG_UNIFORM) + 0.5 * (log_f - log_p)
    prior_shapley = 0.5 * (log_p - _LOG_UNIFORM) + 0.5 * (log_f - log_n)
    total = neural_shapley + prior_shapley
    share = np.full(len(f), np.nan)
    defined = np.abs(total) > TOTAL_FLOOR
    share[defined] = prior_shapley[defined] / total[defined]
    return share


def prior_share_variant(p_fused, p_neural, p_lm, kind: str, target_index: int | None = None) -> float:
    """The prior's share of one selection under the named divergence or formalism (module docstring)."""
    if kind not in VARIANT_KINDS:
        raise ValueError(f"kind must be one of {VARIANT_KINDS}, got {kind!r}")
    if kind == "kl":
        return float(1.0 - attribution_row(p_neural, p_lm, p_fused, 0)["ncf"])
    if kind in DISTANCE_KINDS:
        return float(prior_share_variants(p_fused, p_neural, p_lm, kind)[0])
    index = int(np.asarray(p_fused).argmax()) if target_index is None else int(target_index)
    if kind == "logodds":
        return float(log_odds_contribution(p_neural, p_lm, p_fused, index))
    neural_shapley, prior_shapley = shapley_contribution(p_neural, p_lm, p_fused, index)
    total = neural_shapley + prior_shapley
    return float(prior_shapley / total) if abs(total) > TOTAL_FLOOR else float("nan")


def fuse_rows(neural, prior, beta: float = 1.0) -> np.ndarray:
    """attribution.fuse applied to every row of (n, 36) arrays (validated and floored the same way)."""
    n = _validate_rows(neural, "p_neural")
    p = _validate_rows(prior, "p_lm")
    log_fused = beta * np.log(n) + np.log(p)
    log_fused -= log_fused.max(axis=1, keepdims=True)
    weights = np.exp(log_fused)
    return weights / weights.sum(axis=1, keepdims=True)


# ---------------------------------------------------------------- per-selection signals


def _entropy_bits_rows(rows: np.ndarray) -> np.ndarray:
    return -np.sum(rows * np.log2(rows), axis=1)


def signal_table(neural, prior, fused) -> pd.DataFrame:
    """selection_signals for every row of (n, 36) arrays, as a frame with SIGNAL_NAMES columns."""
    n = _validate_rows(neural, "p_neural")
    p = _validate_rows(prior, "p_lm")
    f = _validate_rows(fused, "p_fused")
    if not f.shape == n.shape == p.shape:
        raise ValueError("p_neural, p_lm and p_fused must have the same shape")
    rows = np.arange(len(n))
    neural_argmax = n.argmax(axis=1)
    fused_argmax = f.argmax(axis=1)
    top_two = -np.sort(-n, axis=1)[:, :2]
    neural_top = n[rows, neural_argmax]
    support = n[rows, fused_argmax]
    disagreement = (neural_argmax != fused_argmax).astype(np.int64)
    return pd.DataFrame({
        "neural_top_p": neural_top,
        "neural_entropy_bits": _entropy_bits_rows(n),
        "neural_margin": top_two[:, 0] - top_two[:, 1],
        "neural_support": support,
        "disagreement": disagreement,
        "reversal_margin": np.where(disagreement == 1, neural_top - support, 0.0),
        "prior_top_p": p.max(axis=1),
        "prior_entropy_bits": _entropy_bits_rows(p),
        "fused_top_p": f[rows, fused_argmax],
        "prior_share": prior_share_variants(f, n, p, "kl"),
    }, columns=list(SIGNAL_NAMES))


def selection_signals(p_neural, p_lm, p_fused) -> dict[str, float]:
    """Run-time signals of one selection (keys SIGNAL_NAMES; disagreement is an int).

    neural_support is the neural probability of the fused argmax (the symbol about to be
    emitted); reversal_margin is the neural top probability minus neural_support when the fused
    and neural argmax differ, else 0; prior_share is exactly 1 - NCF of attribution_row.
    """
    table = signal_table(p_neural, p_lm, p_fused)
    out = {name: float(table[name].iloc[0]) for name in SIGNAL_NAMES}
    out["disagreement"] = int(table["disagreement"].iloc[0])
    out["prior_share"] = prior_share_variant(p_fused, p_neural, p_lm, "kl")
    return out


# ---------------------------------------------------------------- cross-validated discrimination


def _as_feature_matrix(features) -> np.ndarray:
    matrix = np.asarray(features, dtype=float)
    if matrix.ndim == 1:
        matrix = matrix[:, None]
    if not np.isfinite(matrix).all():
        raise ValueError("features must be finite; drop rows with missing values explicitly")
    return matrix


def _binary_outcome(outcome) -> np.ndarray:
    values = np.asarray(outcome, dtype=float)
    if not np.isfinite(values).all() or not np.isin(values, (0.0, 1.0)).all():
        raise ValueError("outcome must be 0/1 with no missing values")
    return values.astype(np.int64)


def grouped_folds(outcome, groups, n_folds: int = 5, seed: int = 0) -> list[tuple[np.ndarray, np.ndarray]]:
    """Participant-grouped, outcome-stratified folds (StratifiedGroupKFold, shuffled with seed)."""
    y = _binary_outcome(outcome)
    group_values = np.asarray(groups)
    if len(y) != len(group_values):
        raise ValueError("outcome and groups must have the same length")
    splitter = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    return list(splitter.split(np.zeros((len(y), 1)), y, group_values))


MAX_ITER = 1000
# NumPy 2.0 with Apple Accelerate raises floating-point flags inside matmul even for ordinary
# finite products; only those warnings are silenced, and only around the fit and predict calls.
# fit_diagnostics records the evidence that they change nothing (see grouped_cv_predictions).
MATMUL_WARNING = r".*encountered in matmul"


def new_fit_diagnostics() -> dict[str, float]:
    """Counters filled by grouped_cv_predictions: fits, iterations, convergence, BLAS-free check."""
    return {"n_fits": 0, "max_n_iter": 0, "n_convergence_warnings": 0,
            "n_fits_checked_without_blas": 0, "max_abs_difference_vs_blas_free": 0.0}


def merge_fit_diagnostics(total: dict, part: dict) -> dict:
    total["n_fits"] += part["n_fits"]
    total["max_n_iter"] = max(total["max_n_iter"], part["max_n_iter"])
    total["n_convergence_warnings"] += part["n_convergence_warnings"]
    total["n_fits_checked_without_blas"] += part["n_fits_checked_without_blas"]
    total["max_abs_difference_vs_blas_free"] = max(
        total["max_abs_difference_vs_blas_free"], part["max_abs_difference_vs_blas_free"])
    return total


def _blas_free_probability(model, features: np.ndarray) -> np.ndarray:
    """The fitted pipeline's positive-class probability, computed without any matrix product."""
    scaled = model[0].transform(features)
    classifier = model[-1]
    logit = np.einsum("ij,j->i", scaled, classifier.coef_[0], optimize=False) + classifier.intercept_[0]
    return 1.0 / (1.0 + np.exp(-logit))


def grouped_cv_predictions(features, outcome, groups, n_folds: int = 5, seed: int = 0,
                           folds: list[tuple[np.ndarray, np.ndarray]] | None = None,
                           diagnostics: dict | None = None, check_without_blas: bool = False) -> np.ndarray:
    """Pooled out-of-fold probabilities from participant-grouped, outcome-stratified folds.

    Each fold standardizes on its training rows and fits LogisticRegression(C=1.0,
    max_iter=1000). A training fold holding one class only predicts its own outcome rate.
    ``folds`` (from grouped_folds on the same outcome and groups) lets paired feature sets share
    one split; by default the folds are drawn here with the same n_folds and seed.

    Only RuntimeWarnings whose message ends "encountered in matmul" are silenced, and only around
    fit and predict; every other warning is passed on. When ``diagnostics`` (new_fit_diagnostics)
    is given it records the number of fits, the largest lbfgs iteration count and the number of
    ConvergenceWarnings; with ``check_without_blas`` it also records the largest absolute
    difference between sklearn's probabilities and the same model evaluated without BLAS.
    """
    matrix = _as_feature_matrix(features)
    y = _binary_outcome(outcome)
    group_values = np.asarray(groups)
    if not len(matrix) == len(y) == len(group_values):
        raise ValueError("features, outcome and groups must have the same length")
    if folds is None:
        folds = grouped_folds(y, group_values, n_folds, seed)
    predictions = np.full(len(y), np.nan)
    for train, test in folds:
        if np.unique(y[train]).size < 2:
            predictions[test] = float(y[train].mean())
            continue
        model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=MAX_ITER))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            warnings.filterwarnings("ignore", message=MATMUL_WARNING, category=RuntimeWarning)
            model.fit(matrix[train], y[train])
            predictions[test] = model.predict_proba(matrix[test])[:, 1]
        n_convergence = 0
        for record in caught:
            if issubclass(record.category, ConvergenceWarning):
                n_convergence += 1
            warnings.warn_explicit(record.message, record.category, record.filename, record.lineno)
        if diagnostics is not None:
            diagnostics["n_fits"] += 1
            diagnostics["max_n_iter"] = max(diagnostics["max_n_iter"], int(np.max(model[-1].n_iter_)))
            diagnostics["n_convergence_warnings"] += n_convergence
            if check_without_blas:
                difference = np.abs(_blas_free_probability(model, matrix[test]) - predictions[test]).max()
                diagnostics["n_fits_checked_without_blas"] += 1
                diagnostics["max_abs_difference_vs_blas_free"] = max(
                    diagnostics["max_abs_difference_vs_blas_free"], float(difference))
    if not np.isfinite(predictions).all():
        raise RuntimeError("a row received no out-of-fold prediction")
    return predictions


def grouped_cv_auroc(features: pd.DataFrame, outcome: np.ndarray, groups: np.ndarray,
                     n_folds: int = 5, seed: int = 0, diagnostics: dict | None = None,
                     check_without_blas: bool = False) -> float:
    """AUROC of the pooled out-of-fold predictions of grouped_cv_predictions."""
    y = _binary_outcome(outcome)
    if np.unique(y).size < 2:
        return float("nan")
    predictions = grouped_cv_predictions(features, y, groups, n_folds, seed, diagnostics=diagnostics,
                                         check_without_blas=check_without_blas)
    return float(roc_auc_score(y, predictions))


# ---------------------------------------------------------------- participant bootstrap


def replicate_draws(cluster_values, n_replicates: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Participant draws of run_stats.cluster_bootstrap, as (clusters, (replicates, n) indices).

    Same generator, same order of clusters (first appearance) and the same rng.choice call, so
    replicate r resamples exactly the participants cluster_bootstrap's replicate r does.
    """
    clusters = pd.unique(pd.Series(np.asarray(cluster_values)))
    position = {name: index for index, name in enumerate(clusters)}
    rng = np.random.default_rng(seed)
    draws = np.empty((n_replicates, len(clusters)), dtype=np.int64)
    for replicate in range(n_replicates):
        drawn = rng.choice(clusters, size=len(clusters), replace=True)
        draws[replicate] = [position[name] for name in drawn]
    return np.asarray(clusters), draws


_WORKER_STATE: dict = {}


def _init_worker(state: dict) -> None:
    _WORKER_STATE.clear()
    _WORKER_STATE.update(state)


def _auroc_or_nan(y: np.ndarray, score: np.ndarray) -> float:
    return float(roc_auc_score(y, score)) if np.unique(y).size == 2 else float("nan")


def replicate_rows_and_groups(blocks: Sequence[np.ndarray], drawn: Sequence[int],
                              codes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Row indices of one bootstrap replicate and the CV group label of each row.

    Copies of a participant drawn more than once keep that participant's one group label, so they
    always fall in the same fold and never predict one another.
    """
    rows = np.concatenate([blocks[c] for c in drawn])
    return rows, np.asarray(codes)[rows]


def _replicate_rows(replicates: Sequence[int]) -> list[tuple[int, dict[str, dict[str, float]], dict]]:
    state = _WORKER_STATE
    results = []
    for replicate in replicates:
        rows, groups = replicate_rows_and_groups(state["blocks"], state["draws"][replicate], state["codes"])
        cv_seed = int((state["seed"] + replicate) % (2 ** 32))
        check = replicate % state["check_every"] == 0
        diagnostics = new_fit_diagnostics()
        base = state["base"][rows]
        extended = np.column_stack([base, state["added"][rows]])
        per_outcome = {}
        for name, outcome in state["outcomes"].items():
            y = outcome[rows]
            entry = {"auroc_base": float("nan"), "auroc_extended": float("nan")}
            if np.unique(y).size == 2:
                folds = grouped_folds(y, groups, state["n_folds"], cv_seed)
                entry["auroc_base"] = _auroc_or_nan(y, grouped_cv_predictions(
                    base, y, groups, folds=folds, diagnostics=diagnostics, check_without_blas=check))
                entry["auroc_extended"] = _auroc_or_nan(y, grouped_cv_predictions(
                    extended, y, groups, folds=folds, diagnostics=diagnostics, check_without_blas=check))
            for signal, values in state["single"].items():
                entry[f"single:{signal}"] = _auroc_or_nan(y, values[rows])
            per_outcome[name] = entry
        results.append((replicate, per_outcome, diagnostics))
    return results


def bootstrap_cv_auroc(frame: pd.DataFrame, base_features: Sequence[str], added_feature: str,
                       outcomes: Sequence[str], single_signals: dict[str, int], n_replicates: int,
                       seed: int, workers: int = 1, n_folds: int = 5,
                       cluster: str = DEFAULT_CLUSTER, diagnostics: dict | None = None,
                       check_every: int = 100) -> dict[str, dict[str, np.ndarray]]:
    """Participant-cluster bootstrap of grouped-CV AUROC for base and base + added_feature.

    Returns, per outcome, arrays over replicates (NaN where a replicate has one class only):
    ``auroc_base``, ``auroc_extended``, ``delta`` (extended minus base, paired: same rows, same
    folds) and ``single:<signal>`` (AUROC of sign * signal). Rows with a missing feature must be
    dropped by the caller. Replicate r uses fold seed (seed + r); results are identical for any
    number of workers. ``diagnostics`` (new_fit_diagnostics) accumulates the fit counters of every
    replicate; every fit of every ``check_every``-th replicate is also checked without BLAS.
    """
    columns = list(base_features) + [added_feature]
    _as_feature_matrix(frame[columns])
    for name in outcomes:
        _binary_outcome(frame[name])
    clusters, draws = replicate_draws(frame[cluster].to_numpy(), n_replicates, seed)
    position = {name: index for index, name in enumerate(clusters)}
    codes = frame[cluster].map(position).to_numpy(dtype=np.int64)
    state = {
        "base": frame[list(base_features)].to_numpy(dtype=float),
        "added": frame[added_feature].to_numpy(dtype=float),
        "outcomes": {name: frame[name].to_numpy(dtype=np.int64) for name in outcomes},
        "single": {name: sign * frame[name].to_numpy(dtype=float) for name, sign in single_signals.items()},
        "codes": codes,
        "blocks": [np.flatnonzero(codes == index) for index in range(len(clusters))],
        "draws": draws,
        "seed": int(seed),
        "n_folds": int(n_folds),
        "check_every": max(1, int(check_every)),
    }
    replicate_ids = list(range(n_replicates))
    if workers <= 1:
        _init_worker(state)
        rows = _replicate_rows(replicate_ids)
    else:
        n_chunks = max(workers * 8, 1)
        size = max(1, math.ceil(n_replicates / n_chunks))
        chunks = [replicate_ids[start:start + size] for start in range(0, n_replicates, size)]
        rows = []
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(state,)) as pool:
            for part in pool.map(_replicate_rows, chunks):
                rows.extend(part)
    rows.sort(key=lambda item: item[0])
    if diagnostics is not None:
        for _, _, part in rows:
            merge_fit_diagnostics(diagnostics, part)
    out: dict[str, dict[str, np.ndarray]] = {}
    for name in outcomes:
        keys = list(rows[0][1][name])
        arrays = {key: np.array([entry[name][key] for _, entry, _ in rows]) for key in keys}
        arrays["delta"] = arrays["auroc_extended"] - arrays["auroc_base"]
        out[name] = arrays
    return out


# ---------------------------------------------------------------- concentration and overlap


def _finite_non_negative(values) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if not np.isfinite(array).all():
        raise ValueError("values must be finite; drop missing values explicitly")
    if (array < 0).any():
        raise ValueError("values must be non-negative")
    return array


def concentration(values, top_fraction: float = 0.10) -> float:
    """Share of the summed values held by the top_fraction of rows with the largest values."""
    array = _finite_non_negative(values)
    total = array.sum()
    if len(array) == 0 or total <= 0:
        return float("nan")
    k = math.ceil(top_fraction * len(array))
    return float(np.sort(array)[::-1][:k].sum() / total)


def gini(values) -> float:
    """Gini coefficient of non-negative values (0 equal, (n - 1) / n all in one row)."""
    array = np.sort(_finite_non_negative(values))
    n = len(array)
    total = array.sum()
    if n == 0 or total <= 0:
        return float("nan")
    ranks = np.arange(1, n + 1)
    return float(2.0 * np.sum(ranks * array) / (n * total) - (n + 1) / n)


def _top_set(values: np.ndarray, k: int) -> set:
    order = np.argsort(-values, kind="stable")
    return set(order[:k].tolist())


def top_fraction_jaccard(first, second, top_fraction: float = 0.10) -> float:
    """Jaccard overlap of the top_fraction sets of two per-row vectors (rows finite in both)."""
    a = np.asarray(first, dtype=float)
    b = np.asarray(second, dtype=float)
    keep = np.isfinite(a) & np.isfinite(b)
    if keep.sum() == 0:
        return float("nan")
    k = math.ceil(top_fraction * int(keep.sum()))
    set_a = _top_set(a[keep], k)
    set_b = _top_set(b[keep], k)
    return float(len(set_a & set_b) / len(set_a | set_b))


# ---------------------------------------------------------------- split flashes


def split_sequence_posteriors(scores, masks, sequence_index, usable):
    """Neural posteriors from the odd-index and from the even-index sequences of one selection.

    sequence_index counts from 0, so "odd" is the second, fourth, ... sequence and "even" the
    first, third, ... sequence.

    Returns (odd, even, n_odd, n_even): each posterior is posterior_path's last row over that
    half's usable flashes, or None when the half has no usable flash (never a uniform stand-in).
    """
    flash_scores = np.asarray(scores, dtype=float)
    membership = unpack_membership(np.asarray(masks))
    sequence = np.asarray(sequence_index, dtype=np.int64)
    used = np.asarray(usable, dtype=bool)
    odd_use = used & (sequence % 2 == 1)
    even_use = used & (sequence % 2 == 0)
    n_odd = int(odd_use.sum())
    n_even = int(even_use.sum())
    odd = posterior_path(flash_scores, membership, odd_use)[-1] if n_odd else None
    even = posterior_path(flash_scores, membership, even_use)[-1] if n_even else None
    return odd, even, n_odd, n_even
