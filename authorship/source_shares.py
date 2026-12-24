"""Tempered source shares of a fused posterior: the neural contribution fraction and its two absolute terms.

For one selection with neural posterior ``n``, language-model prior ``p`` and fusion exponent ``beta``, the
fused posterior is f = n^beta p / sum(n^beta p) (``attribution.fuse``). The neural source enters the fusion as
the tempered reference q = n^beta / sum(n^beta), so

    NCF = D(f || p) / [D(f || p) + D(f || q)],     prior share = 1 - NCF,

with Kullback-Leibler divergences in bits. D(f || p) is how far the neural term moved the fused posterior away
from the prior; D(f || q) is how far the prior moved it away from the neural term. At beta = 1 the reference is
the neural posterior itself, so NCF is exactly the published definition (``attribution.attribution_row``).

Properties (each pinned by a test):
- a uniform prior gives NCF = 1 and a uniform neural term gives NCF = 0, at every exponent;
- when q = p and both are informative, NCF = 0.5;
- swapping the two sources gives 1 - NCF;
- when the denominator is at most 1e-12 (both sources flat, so f equals both), NCF is undefined and returned
  as NaN, never as 0 or 1.

A uniform prior gives a prior share of 0 up to a residue at beta = 1, and exactly 0 at every other exponent. The
residue comes from the floor: at beta = 1 the reference is the neural row floored at 1e-12 but not renormalised,
while the fused posterior is renormalised, so on a row with an entry below the floor
D(f || q) = -log2(sum of the floored row), which is not 0 (about -1.4e-12 bits for each entry the floor lifts), and
the prior share is that over D(f || p) + D(f || q). Rows with no entry below the floor leave rounding noise only. At
beta != 1 the reference is itself renormalised, and there is no residue.

Path identity. With f_t proportional to q p^t for t in [0, 1] (so f_0 = q and f_1 = f) and natural logs,
D(f || q) = integral over t of t * Var_{f_t}[ln p]: psi(t) = ln sum(q p^t) is a log-partition function, so
psi' = E_{f_t}[ln p], psi'' = Var_{f_t}[ln p], and D(f_1 || f_0) = psi'(1) - psi(1) + psi(0) is the Taylor
remainder of psi, the integral of t psi''(t). The same holds with q and p swapped. Each absolute term is thus
the t-weighted variance of the other source's log-probabilities, integrated along the path that introduces that
source (``path_integral_divergence``).

Rows are validated as ``attribution`` validates them (finite, non-negative, summing to 1 within 1e-6) and
floored at ``PROBABILITY_FLOOR``; the alphabet size is any K >= 2, so the five-symbol counterexample and the
36-symbol speller grid use the same code. On 36-symbol rows the fused posterior is bit-identical to
``measures.fuse_rows`` and the prior share to ``measures.prior_share_variants(..., "kl")`` (tested).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.integrate import quad

from authorship.attribution import PROBABILITY_FLOOR
from authorship.measures import SIGNAL_NAMES

SHARE_KEYS = ("fused", "reference", "ncf", "prior_share", "d_fused_prior_bits", "d_fused_reference_bits")
# The run-time summaries NCF is set beside: measures.signal_table without the prior share, plus the fused
# posterior's entropy and top-two margin.
CONVENTIONAL_SUMMARIES = tuple(name for name in SIGNAL_NAMES if name != "prior_share") + (
    "fused_entropy_bits", "fused_margin")
# Below this denominator the two displacements count as zero (same floor as attribution_row).
TOTAL_FLOOR = 1e-12
QUAD_LIMIT = 200
_SUM_ATOL = 1e-6


def _validated_rows(values, name: str) -> np.ndarray:
    """(n, K) probability rows with K >= 2, checked as attribution checks one row, then floored."""
    array = np.asarray(values, dtype=float)
    if array.ndim == 1:
        array = array[None, :]
    if array.ndim != 2 or array.shape[1] < 2:
        raise ValueError(f"{name} must have shape (n, K) with K >= 2")
    if not np.isfinite(array).all() or (array < 0).any():
        raise ValueError(f"{name} must be finite and non-negative")
    if not np.isclose(array.sum(axis=1), 1.0, atol=_SUM_ATOL).all():
        raise ValueError(f"{name} rows must sum to 1")
    return np.maximum(array, PROBABILITY_FLOOR)


def _check_beta(beta: float) -> float:
    value = float(beta)
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"beta must be finite and positive, got {beta}")
    return value


def _fuse(neural: np.ndarray, prior: np.ndarray, beta: float) -> np.ndarray:
    """measures.fuse_rows on already validated rows (same operations, so the same bits)."""
    log_fused = beta * np.log(neural) + np.log(prior)
    log_fused -= log_fused.max(axis=1, keepdims=True)
    weights = np.exp(log_fused)
    return weights / weights.sum(axis=1, keepdims=True)


def _kl_bits_rows(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    return np.sum(first * (np.log2(first) - np.log2(second)), axis=1)


def tempered_reference(neural_rows, beta: float) -> np.ndarray:
    """Rows n^beta / sum(n^beta), computed as the neural posterior fused with a uniform prior at beta.

    At beta = 1 the input object itself is returned (renormalizing a normalized row is the identity), which keeps
    the beta-1 shares bit-identical to the published NCF. It is the caller's array, not a copy: copy it before
    changing it in place. At any other exponent the result is a new array.
    """
    beta = _check_beta(beta)
    neural = _validated_rows(neural_rows, "neural_rows")
    if beta == 1.0:
        return neural_rows
    uniform = np.full(neural.shape, 1.0 / neural.shape[1])
    tempered = _fuse(neural, uniform, beta)
    return tempered.reshape(np.shape(neural_rows))


def source_shares(neural_rows, prior_rows, beta: float = 1.0) -> dict[str, np.ndarray]:
    """Fused posterior, tempered reference, NCF, prior share and both absolute terms (bits) for every row.

    Keys (SHARE_KEYS): ``fused`` (n, K); ``reference`` q (n, K); ``ncf``, ``prior_share`` = 1 - ncf,
    ``d_fused_prior_bits`` D(f || p) and ``d_fused_reference_bits`` D(f || q), each (n,). NCF and the prior
    share are NaN where D(f || p) + D(f || q) <= 1e-12.

    At beta = 1, ``reference`` is the caller's array, not a copy: when ``neural_rows`` is already a float array it
    shares memory with it (a reshaped view of the same data), so copy it before changing either in place. At any
    other exponent ``reference`` is a new array.
    """
    beta = _check_beta(beta)
    neural = _validated_rows(neural_rows, "neural_rows")
    prior = _validated_rows(prior_rows, "prior_rows")
    if neural.shape != prior.shape:
        raise ValueError(f"neural_rows {neural.shape} and prior_rows {prior.shape} must have the same shape")
    fused = _fuse(neural, prior, beta)
    reference = np.asarray(tempered_reference(np.asarray(neural_rows, dtype=float).reshape(neural.shape), beta))
    floored_fused = np.maximum(fused, PROBABILITY_FLOOR)
    d_fused_prior = _kl_bits_rows(floored_fused, prior)
    d_fused_reference = _kl_bits_rows(floored_fused, np.maximum(reference, PROBABILITY_FLOOR))
    total = d_fused_prior + d_fused_reference
    defined = total > TOTAL_FLOOR
    ncf = np.full(len(fused), np.nan)
    ncf[defined] = d_fused_prior[defined] / total[defined]
    return {
        "fused": fused,
        "reference": reference,
        "ncf": ncf,
        "prior_share": 1.0 - ncf,
        "d_fused_prior_bits": d_fused_prior,
        "d_fused_reference_bits": d_fused_reference,
    }


def path_integral_divergence(reference_row, source_row) -> float:
    """Integral over t in [0, 1] of t * Var_{f_t}[ln source], f_t proportional to reference * source^t, in nats.

    Equals D(f_1 || reference) with f_1 proportional to reference * source (module docstring). Both rows are
    validated and floored as in source_shares; the integral uses scipy quad with limit 200.
    """
    reference = _validated_rows(reference_row, "reference_row")
    source = _validated_rows(source_row, "source_row")
    if reference.shape != source.shape or reference.shape[0] != 1:
        raise ValueError("reference_row and source_row must be single rows of the same length")
    log_reference = np.log(reference[0])
    log_source = np.log(source[0])

    def integrand(t: float) -> float:
        log_weights = log_reference + t * log_source
        log_weights -= log_weights.max()
        weights = np.exp(log_weights)
        weights /= weights.sum()
        centred = log_source - np.dot(weights, log_source)
        return t * float(np.dot(weights, centred * centred))

    value, _ = quad(integrand, 0.0, 1.0, limit=QUAD_LIMIT)
    return float(value)


def conventional_summaries(neural_rows, prior_rows, fused_rows) -> pd.DataFrame:
    """The CONVENTIONAL_SUMMARIES of every row, for any alphabet size.

    Same operations as measures.signal_table (without the prior share) and the fused entropy and margin of
    ncf_measurement.fused_signals, so 36-symbol values are bit-identical to theirs (tested).
    """
    neural = _validated_rows(neural_rows, "neural_rows")
    prior = _validated_rows(prior_rows, "prior_rows")
    fused = _validated_rows(fused_rows, "fused_rows")
    if not neural.shape == prior.shape == fused.shape:
        raise ValueError("neural_rows, prior_rows and fused_rows must have the same shape")
    rows = np.arange(len(neural))
    neural_argmax = neural.argmax(axis=1)
    fused_argmax = fused.argmax(axis=1)
    neural_top_two = -np.sort(-neural, axis=1)[:, :2]
    fused_top_two = -np.sort(-fused, axis=1)[:, :2]
    neural_top = neural[rows, neural_argmax]
    support = neural[rows, fused_argmax]
    disagreement = (neural_argmax != fused_argmax).astype(np.int64)
    return pd.DataFrame({
        "neural_top_p": neural_top,
        "neural_entropy_bits": -np.sum(neural * np.log2(neural), axis=1),
        "neural_margin": neural_top_two[:, 0] - neural_top_two[:, 1],
        "neural_support": support,
        "disagreement": disagreement,
        "reversal_margin": np.where(disagreement == 1, neural_top - support, 0.0),
        "prior_top_p": prior.max(axis=1),
        "prior_entropy_bits": -np.sum(prior * np.log2(prior), axis=1),
        "fused_top_p": fused[rows, fused_argmax],
        "fused_entropy_bits": -np.sum(fused * np.log2(fused), axis=1),
        "fused_margin": fused_top_two[:, 0] - fused_top_two[:, 1],
    }, columns=list(CONVENTIONAL_SUMMARIES))
