"""NCF identifiability: whether the neural contribution fraction is a function of the conventional summaries.

Blocks of output/ncf_identifiability_digest.json:
- counterexample: one five-symbol neural posterior with two priors that are permutations of it. Every conventional
  summary (authorship.source_shares.CONVENTIONAL_SUMMARIES) is identical for the two priors, but NCF differs.
- properties: numeric checks of the tempered source shares on random 36-symbol rows (seed 0): the untempered NCF at
  beta 1, 1 for a uniform prior, 0 for a uniform neural term, 0.5 for identical sources, 1 - NCF on a swap, and
  missing when both sources are flat.
- path_identity: max |D(f || q) - integral of t Var_{f_t}[ln p] dt| (and the same with q and p swapped), in nats,
  over 100 random 36-symbol pairs (seed 0).
- explained_variance: per decoder, the cross-fitted R^2 of NCF from the conventional summaries:
  HistGradientBoostingRegressor(random_state=0), participant-grouped 5 folds (GroupKFold), pooled out-of-fold
  predictions; 1 - R^2 is the share of NCF variance they leave unexplained. The interval is a participant-cluster
  bootstrap of the out-of-fold R^2 that holds the fitted models fixed and pools selections, so it is narrower than
  an interval that also refits the models.
- absolute_terms: per decoder, participant-weighted means of D(f || q) and D(f || p) in bits with intervals, plus
  the selection median and IQR, with NCF and the prior share beside them and the count of undefined NCF.

Basis: the reference prior (Qwen/Qwen2.5-32B) under held-out per-source calibration (measure_comparison's
reference_frame, participant-grouped 5 folds, seed 0) at beta 1, for the headline decoder (swlda8) and the logistic
decoder. The per-selection prior share must reproduce measure_comparison_digest's mean prior share, missing count
and reversal rate exactly, or the run stops. Intervals use run_stats.cluster_bootstrap (2,000 replicates, seed
20260726).

Usage: python scripts/ncf_identifiability.py
"""

from __future__ import annotations

import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "scripts"))

from authorship.attribution import attribution_row, fuse  # noqa: E402
from authorship.measures import fuse_rows, prior_share_variants  # noqa: E402
from authorship.source_shares import (  # noqa: E402
    CONVENTIONAL_SUMMARIES,
    QUAD_LIMIT,
    TOTAL_FLOOR,
    conventional_summaries,
    path_integral_divergence,
    source_shares,
)
from decoder_validity import _clean, code_sha  # noqa: E402
from authorship.provenance import sha256_file  # noqa: E402
from measure_comparison import VALIDITY_DIGEST, _interval, _load_selections, reference_frame  # noqa: E402
from ncf_measurement import fused_signals  # noqa: E402
from run_stats import (  # noqa: E402
    BETA_GRID,
    CLUSTER,
    INTERMEDIATE,
    N_BOOTSTRAP,
    OUTPUT,
    PRIMARY_PRIOR,
    SEED,
    cluster_bootstrap,
    participant_mean,
)

DIGEST = OUTPUT / "ncf_identifiability_digest.json"
MEASURE_DIGEST = PROJECT / "results" / "digests" / "measure_comparison_digest.json"
DECODERS = ("swlda8", "logistic")
HEADLINE = "swlda8"
N_FOLDS = 5
N_SYMBOLS = 36
LN2 = float(np.log(2.0))
TERMS = ("d_fused_reference_bits", "d_fused_prior_bits", "ncf", "prior_share")
# The conventional summaries that measures.signal_table carries (nine), and the two it does not: the fused entropy
# and top-two margin, which ncf_measurement.fused_signals computes.
FUSED_SUMMARIES = ("fused_entropy_bits", "fused_margin")
SIGNAL_TABLE_COLUMNS = tuple(name for name in CONVENTIONAL_SUMMARIES if name not in FUSED_SUMMARIES)
COUNTEREXAMPLE = {"neural": (32, 1, 4, 8, 16), "A": (32, 16, 1, 4, 8), "B": (32, 4, 8, 16, 1)}
PATH_PAIRS, PATH_SEED = 100, 0
PROPERTY_ROWS, PROPERTY_SEED = 1000, 0
CODE_FILES = ("scripts/ncf_identifiability.py", "authorship/source_shares.py")
THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")

DEFINITIONS = {
    "fused": "f = n^beta p / sum(n^beta p), with n the calibrated neural posterior and p the calibrated prior",
    "reference": "q = n^beta / sum(n^beta), the neural term as it enters the fusion (q = n at beta 1)",
    "ncf": "D(f || p) / [D(f || p) + D(f || q)], Kullback-Leibler divergences in bits, rows floored at 1e-12; "
           "equal to the untempered NCF at beta 1",
    "prior_share": "1 - NCF",
    "d_fused_prior_bits": "D(f || p): how far the neural term moved the fused posterior away from the prior (bits)",
    "d_fused_reference_bits": "D(f || q): how far the prior moved the fused posterior away from the neural term "
                              "(bits)",
    "undefined": f"NCF and the prior share are missing (not 0 or 1) when D(f || p) + D(f || q) <= {TOTAL_FLOOR}",
    "path_identity": "with f_t proportional to q p^t, t in [0, 1], natural logs: D(f || q) = integral of "
                     "t Var_{f_t}[ln p] dt, and D(f || p) = integral of t Var_{g_t}[ln q] dt with g_t proportional "
                     "to p q^t; psi(t) = ln sum(q p^t) has psi' = E[ln p] and psi'' = Var[ln p], so "
                     "D(f_1 || f_0) = psi'(1) - psi(1) + psi(0) = integral of t psi''(t) dt",
    "conventional_summaries": "per selection, from n, p and f: " + ", ".join(CONVENTIONAL_SUMMARIES) +
                              " (measures.signal_table without the prior share, plus the fused entropy and the "
                              "fused top-two margin)",
}
EXPLAINED_VARIANCE_METHOD = (
    "NCF regressed on the conventional summaries with HistGradientBoostingRegressor(random_state=0) in "
    f"participant-grouped {N_FOLDS}-fold cross-fitting (sklearn GroupKFold, no shuffling); R^2 = 1 - sum((y - "
    "yhat)^2) / sum((y - mean y)^2) over the pooled out-of-fold predictions of every selection with a defined NCF; "
    "share_not_explained = 1 - R^2. Interval: participant-cluster bootstrap (run_stats.cluster_bootstrap, "
    f"{N_BOOTSTRAP} replicates, seed {SEED}) of the same R^2 on the out-of-fold predictions, models not refitted. "
    "The interval holds the fitted models fixed and pools selections (R^2 is not participant-weighted), so it is "
    "narrower than an interval that also refits the models on each replicate.")
ABSOLUTE_TERMS_METHOD = (
    "participant-weighted mean (run_stats.participant_mean) with a participant-cluster bootstrap interval "
    f"(run_stats.cluster_bootstrap, {N_BOOTSTRAP} replicates, seed {SEED}); selection median and IQR (25th, 75th "
    "percentiles) over all selections with a defined value.")


def _log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def _normalized(weights) -> np.ndarray:
    array = np.asarray(weights, dtype=float)
    return array / array.sum()


def _r2(target: np.ndarray, predictions: np.ndarray) -> float:
    target = np.asarray(target, dtype=float)
    predictions = np.asarray(predictions, dtype=float)
    return float(1.0 - np.sum((target - predictions) ** 2) / np.sum((target - target.mean()) ** 2))


def _r2_statistic(sample: pd.DataFrame) -> float:
    return _r2(sample["ncf"].to_numpy(), sample["predicted"].to_numpy())


# ---------------------------------------------------------------- counterexample, properties, path identity


def _path_errors(shares: dict, prior: np.ndarray, row: int) -> tuple[float, float]:
    reference = np.asarray(shares["reference"])[row]
    to_reference = abs(path_integral_divergence(reference, prior) - shares["d_fused_reference_bits"][row] * LN2)
    to_prior = abs(path_integral_divergence(prior, reference) - shares["d_fused_prior_bits"][row] * LN2)
    return float(to_reference), float(to_prior)


def counterexample_block() -> dict:
    neural = _normalized(COUNTEREXAMPLE["neural"])
    out: dict = {"neural_weights": list(COUNTEREXAMPLE["neural"]), "neural": neural.tolist(), "beta": 1.0}
    summaries = {}
    for name in ("A", "B"):
        prior = _normalized(COUNTEREXAMPLE[name])
        shares = source_shares(neural, prior, 1.0)
        table = conventional_summaries(neural, prior, shares["fused"])
        summaries[name] = table.iloc[0]
        values = {column: (int(table[column].iloc[0]) if column == "disagreement" else float(table[column].iloc[0]))
                  for column in CONVENTIONAL_SUMMARIES}
        to_reference, to_prior = _path_errors(shares, prior, 0)
        out[name] = {
            "prior_weights": list(COUNTEREXAMPLE[name]),
            "prior": prior.tolist(),
            "fused": shares["fused"][0].tolist(),
            "conventional_summaries": values,
            "ncf": float(shares["ncf"][0]),
            "prior_share": float(shares["prior_share"][0]),
            "d_fused_prior_bits": float(shares["d_fused_prior_bits"][0]),
            "d_fused_reference_bits": float(shares["d_fused_reference_bits"][0]),
            "path_identity_max_abs_error_nats": max(to_reference, to_prior),
        }
    difference = (summaries["A"][list(CONVENTIONAL_SUMMARIES)].astype(float)
                  - summaries["B"][list(CONVENTIONAL_SUMMARIES)].astype(float)).abs()
    out["max_abs_difference_conventional_summaries"] = float(difference.max())
    out["ncf_A_minus_B"] = out["A"]["ncf"] - out["B"]["ncf"]
    out["note"] = ("Both priors are permutations of the neural weights, so neural and prior entropy match; the "
                   "fused weights n p are a permutation of each other with the same top symbol, so every fused "
                   "summary matches and neither prior changes the emitted symbol.")
    out["swap_note"] = ("B is A with the neural and prior terms swapped, up to a relabelling of the symbols: "
                        "relabelling the symbols so that A's prior becomes the neural weights turns the neural "
                        "weights into B's prior, so the pair (neural, B) is the pair (neural, A) with its two "
                        "sources exchanged. NCF is 1 - NCF when the sources are exchanged, so NCF_B = 1 - NCF_A and "
                        "the two divergence terms trade places. The example uses that exchange; every conventional "
                        "summary matches because the two priors have the same sorted weights and the same top "
                        "symbol.")
    return out


def properties_block(n_rows: int = PROPERTY_ROWS, seed: int = PROPERTY_SEED) -> dict:
    rng = np.random.default_rng(seed)
    neural = rng.dirichlet(np.full(N_SYMBOLS, 0.5), size=n_rows)
    prior = rng.dirichlet(np.full(N_SYMBOLS, 0.5), size=n_rows)
    # Concentration 5 keeps p^(1/beta) above the 1e-12 floor down to beta 0.25 while staying informative.
    informative = rng.dirichlet(np.full(N_SYMBOLS, 5.0), size=n_rows)
    uniform = np.full((n_rows, N_SYMBOLS), 1.0 / N_SYMBOLS)
    shares = source_shares(neural, prior, 1.0)
    published = np.array([attribution_row(neural[i], prior[i], fuse(neural[i], prior[i]), 0)["ncf"]
                          for i in range(n_rows)])
    swapped = source_shares(prior, neural, 1.0)
    identical, uniform_prior, uniform_neural, both_flat = {}, {}, {}, {}
    for beta in BETA_GRID:
        uniform_prior[str(beta)] = float(np.max(np.abs(source_shares(neural, uniform, beta)["prior_share"])))
        uniform_neural[str(beta)] = float(np.max(np.abs(source_shares(uniform, prior, beta)["ncf"])))
        matched = informative ** (1.0 / beta)
        matched /= matched.sum(axis=1, keepdims=True)
        identical[str(beta)] = float(np.max(np.abs(source_shares(matched, informative, beta)["ncf"] - 0.5)))
        both_flat[str(beta)] = bool(np.isnan(source_shares(uniform[:1], uniform[:1], beta)["ncf"]).all())
    return {
        "rows": f"{n_rows} pairs of 36-symbol rows, neural and prior each Dirichlet(0.5), numpy default_rng({seed}); "
                "identical sources use a Dirichlet(5) prior with the neural term p^(1/beta) renormalized",
        "betas": list(BETA_GRID),
        "beta_one_vs_attribution_row_max_abs_difference": float(np.max(np.abs(shares["ncf"] - published))),
        "beta_one_prior_share_bit_identical_to_measures": bool(np.array_equal(
            shares["prior_share"], prior_share_variants(shares["fused"], neural, prior, "kl"), equal_nan=True)),
        "uniform_prior_max_abs_prior_share": uniform_prior,
        "uniform_neural_max_abs_ncf": uniform_neural,
        "identical_sources_max_abs_ncf_minus_half": identical,
        "swap_max_abs_ncf_sum_minus_one": float(np.max(np.abs(shares["ncf"] + swapped["ncf"] - 1.0))),
        "both_flat_ncf_missing": both_flat,
    }


def path_identity_block(n_pairs: int = PATH_PAIRS, seed: int = PATH_SEED) -> dict:
    rng = np.random.default_rng(seed)
    neural = rng.dirichlet(np.ones(N_SYMBOLS), size=n_pairs)
    prior = rng.dirichlet(np.ones(N_SYMBOLS), size=n_pairs)
    shares = source_shares(neural, prior, 1.0)
    errors = np.array([_path_errors(shares, prior[row], row) for row in range(n_pairs)])
    terms_nats = np.concatenate([shares["d_fused_reference_bits"], shares["d_fused_prior_bits"]]) * LN2
    return {
        "n_pairs": n_pairs,
        "seed": seed,
        "n_symbols": N_SYMBOLS,
        "beta": 1.0,
        "draws": "neural rows then prior rows, each Dirichlet(1) (uniform on the simplex), numpy default_rng(seed); "
                 "at beta 1 q = n, and the identity holds for any reference q",
        "lhs": "D(f || q) and D(f || p) in nats (the digest's bits times ln 2)",
        "rhs": f"path_integral_divergence(q, p) and path_integral_divergence(p, q): scipy quad, limit {QUAD_LIMIT}",
        "max_abs_error_nats": float(errors.max()),
        "max_abs_error_d_fused_reference_nats": float(errors[:, 0].max()),
        "max_abs_error_d_fused_prior_nats": float(errors[:, 1].max()),
        "term_range_nats": [float(terms_nats.min()), float(terms_nats.max())],
        "smallest_probability": float(min(neural.min(), prior.min(), shares["fused"].min())),
    }


# ---------------------------------------------------------------- real data


def calibrated_rows(decoder: str, priors: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """measure_comparison's reference frame (signals, outcomes, participant) and its calibrated rows."""
    selections = _load_selections(decoder)
    frame, arrays = reference_frame(selections, priors)
    return frame, arrays["calibrated_neural"], arrays["calibrated_prior"]


def reproduction_check(decoder: str, frame: pd.DataFrame, shares: dict, stored_rows: list[dict]) -> dict:
    """Exact comparison with measure_comparison_digest.system_copy_spelling (decoder, reference prior, beta 1)."""
    row = next(r for r in stored_rows
               if r["decoder"] == decoder and r["prior_model"] == PRIMARY_PRIOR and r["beta"] == 1.0)
    data = pd.DataFrame({CLUSTER: frame[CLUSTER].to_numpy(), "prior_share": shares["prior_share"],
                         "reversal": frame["disagreement"].to_numpy(dtype=float)})
    mean_share = participant_mean(data, "prior_share")
    reversal = participant_mean(data, "reversal")
    n_missing = int(np.isnan(shares["prior_share"]).sum())
    out = {
        "stored": "measure_comparison_digest.system_copy_spelling, reference prior, beta 1",
        "mean_prior_share": mean_share,
        "stored_mean_prior_share": row["mean_prior_share"],
        "mean_prior_share_equal": bool(mean_share == row["mean_prior_share"]),
        "n_prior_share_missing_equal": bool(n_missing == row["n_prior_share_missing"]),
        "reversal_rate_equal": bool(reversal == row["reversal_rate"]),
        "prior_share_bit_identical_to_signal_table": bool(np.array_equal(
            shares["prior_share"], frame["prior_share"].to_numpy(dtype=float), equal_nan=True)),
    }
    out["all_equal"] = all(value for key, value in out.items() if key.endswith(("_equal", "_signal_table")))
    return out


def check_conventional_summaries(frame: pd.DataFrame, summaries: pd.DataFrame, neural: np.ndarray, prior: np.ndarray,
                                 fused: np.ndarray) -> dict:
    """Stop unless the conventional summaries equal the pipeline's own, bit for bit, on these rows.

    All nine columns that measures.signal_table puts in ``frame`` (SIGNAL_TABLE_COLUMNS) must be present and equal
    ``summaries``; a column missing from the frame is an error, not a skipped comparison. The fused posterior must
    equal measures.fuse_rows, and the fused entropy and top-two margin must equal ncf_measurement.fused_signals of it.
    """
    missing = [name for name in SIGNAL_TABLE_COLUMNS if name not in frame.columns]
    if missing:
        raise RuntimeError(f"measures.signal_table columns absent from the calibrated frame: {missing}")
    for name in SIGNAL_TABLE_COLUMNS:
        if not np.array_equal(summaries[name].to_numpy(), frame[name].to_numpy()):
            raise RuntimeError(f"conventional summary {name} differs from measures.signal_table")
    reference_fused = fuse_rows(neural, prior, 1.0)
    if not np.array_equal(fused, reference_fused):
        raise RuntimeError("the fused posterior differs from measures.fuse_rows (fused summaries not checked)")
    expected = fused_signals(reference_fused)
    for name in FUSED_SUMMARIES:
        if not np.array_equal(summaries[name].to_numpy(), expected[name].to_numpy()):
            raise RuntimeError(f"conventional summary {name} differs from ncf_measurement.fused_signals")
    return {"conventional_summaries_bit_identical_to_signal_table": list(SIGNAL_TABLE_COLUMNS),
            "fused_posterior_bit_identical_to_measures_fuse_rows": True,
            "fused_summaries_bit_identical_to_ncf_measurement_fused_signals": list(FUSED_SUMMARIES)}


def cross_fitted_r2(features, target, groups, n_folds: int = N_FOLDS) -> tuple[float, np.ndarray]:
    """Pooled out-of-fold R^2 of a gradient-boosting regression in participant-grouped folds."""
    matrix = np.asarray(features, dtype=float)
    values = np.asarray(target, dtype=float)
    group_values = np.asarray(groups)
    if not len(matrix) == len(values) == len(group_values):
        raise ValueError("features, target and groups must have the same length")
    if not (np.isfinite(matrix).all() and np.isfinite(values).all()):
        raise ValueError("features and target must be finite; drop missing rows explicitly")
    predictions = np.full(len(values), np.nan)
    for train, test in GroupKFold(n_splits=n_folds).split(matrix, values, group_values):
        model = HistGradientBoostingRegressor(random_state=0)
        model.fit(matrix[train], values[train])
        predictions[test] = model.predict(matrix[test])
    if not np.isfinite(predictions).all():
        raise RuntimeError("a selection received no out-of-fold prediction")
    return _r2(values, predictions), predictions


def explained_variance(frame: pd.DataFrame, features=CONVENTIONAL_SUMMARIES,
                       n_replicates: int = N_BOOTSTRAP) -> dict:
    """Share of NCF variance the conventional summaries explain (cross-fitted R^2) and the share they leave."""
    ncf = frame["ncf"].to_numpy(dtype=float)
    keep = np.isfinite(ncf)
    used = frame.loc[keep]
    r2, predictions = cross_fitted_r2(used[list(features)], ncf[keep], used[CLUSTER].to_numpy())
    data = pd.DataFrame({CLUSTER: used[CLUSTER].to_numpy(), "ncf": ncf[keep], "predicted": predictions})
    boot = cluster_bootstrap(data, _r2_statistic, n_replicates=n_replicates, seed=SEED)
    if boot["estimate"] != r2:
        raise RuntimeError("bootstrap point estimate differs from the cross-fitted R^2")
    draws = boot["_draws"]
    return {
        "features": list(features),
        "n_selections_used": int(keep.sum()),
        "n_ncf_missing_excluded": int((~keep).sum()),
        "n_participants": int(used[CLUSTER].nunique()),
        "n_folds": N_FOLDS,
        "r2": _interval(draws, r2),
        "share_not_explained": _interval(1.0 - draws, 1.0 - r2),
        "ncf_variance": float(np.var(ncf[keep])),
        "residual_sd": float(np.sqrt(np.mean((ncf[keep] - predictions) ** 2))),
    }


def absolute_terms(shares: dict, groups, n_replicates: int = N_BOOTSTRAP) -> dict:
    """Participant-weighted means (with intervals), selection medians and IQRs of both terms, NCF and prior share."""
    data = pd.DataFrame({CLUSTER: np.asarray(groups), **{key: np.asarray(shares[key]) for key in TERMS}})
    out: dict = {}
    for key in TERMS:
        values = data[key].to_numpy(dtype=float)
        finite = values[np.isfinite(values)]
        boot = cluster_bootstrap(data[[CLUSTER, key]], lambda sample, column=key: participant_mean(sample, column),
                                 n_replicates=n_replicates, seed=SEED)
        out[key] = {
            "participant_weighted_mean": _interval(boot["_draws"], boot["estimate"]),
            "selection_median": float(np.median(finite)),
            "selection_iqr": [float(np.percentile(finite, 25)), float(np.percentile(finite, 75))],
            "n_defined": int(len(finite)),
        }
    out["n_ncf_missing"] = int(np.isnan(np.asarray(shares["ncf"], dtype=float)).sum())
    out["units"] = "bits for both terms; NCF and prior share are fractions"
    return out


def uniform_prior_on_real_rows(neural: np.ndarray) -> dict:
    """The prior share with a uniform prior, on the calibrated neural rows, at every exponent."""
    uniform = np.full(neural.shape, 1.0 / neural.shape[1])
    return {str(beta): float(np.nanmax(np.abs(source_shares(neural, uniform, beta)["prior_share"])))
            for beta in BETA_GRID}


def decoder_block(decoder: str, priors: pd.DataFrame, stored_rows: list[dict],
                  n_replicates: int = N_BOOTSTRAP) -> dict:
    started = time.time()
    _log(f"{decoder}: calibrated frame")
    frame, neural, prior = calibrated_rows(decoder, priors)
    shares = source_shares(neural, prior, 1.0)
    check = reproduction_check(decoder, frame, shares, stored_rows)
    if not check["all_equal"]:
        raise RuntimeError(f"{decoder}: the stored calibrated frame is not reproduced exactly: {check}")
    summaries = conventional_summaries(neural, prior, shares["fused"])
    summary_checks = check_conventional_summaries(frame, summaries, neural, prior, shares["fused"])
    groups = frame[CLUSTER].to_numpy()
    _log(f"{decoder}: explained variance")
    data = summaries.assign(**{CLUSTER: groups, "ncf": shares["ncf"]})
    variance = explained_variance(data, CONVENTIONAL_SUMMARIES, n_replicates)
    _log(f"{decoder}: absolute terms")
    terms = absolute_terms(shares, groups, n_replicates)
    uniform = uniform_prior_on_real_rows(neural)
    if max(uniform.values()) > TOTAL_FLOOR:
        raise RuntimeError(f"{decoder}: prior share with a uniform prior is not 0: {uniform}")
    checks = {**check, **summary_checks,
              "uniform_prior_max_abs_prior_share_on_calibrated_rows": uniform}
    _log(f"{decoder}: done in {time.time() - started:.0f} s")
    return {"n_selections": int(len(frame)), "n_participants": int(len(set(groups))),
            "explained_variance": variance, "absolute_terms": terms, "checks": checks,
            "seconds": round(time.time() - started, 1)}


def main() -> None:
    started = time.time()
    headline = json.loads(VALIDITY_DIGEST.read_text())["headline_decoder"]
    if headline != HEADLINE:
        raise RuntimeError(f"decoder_validity_digest names {headline} as headline, expected {HEADLINE}")
    stored_rows = json.loads(MEASURE_DIGEST.read_text())["system_copy_spelling"]
    priors = pd.read_parquet(INTERMEDIATE / "priors.parquet")
    _log("counterexample, properties and path identity")
    counterexample = counterexample_block()
    properties = properties_block()
    path_identity = path_identity_block()
    blocks = {decoder: decoder_block(decoder, priors, stored_rows) for decoder in DECODERS}

    import scipy
    import sklearn

    inputs = ("selections.parquet", f"selections_{HEADLINE}.parquet", "priors.parquet")
    digest = {
        "description": "Whether NCF is a function of the conventional summaries: a matched-summary counterexample, "
                       "the properties of the tempered source shares, the path identity, the share of NCF variance "
                       "the conventional summaries explain, and the two absolute terms",
        "code_sha": code_sha(),
        "code_files_sha256": {name: sha256_file(PROJECT / name) for name in CODE_FILES},
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                        "scipy": scipy.__version__, "scikit_learn": sklearn.__version__,
                        "machine": platform.machine(),
                        "threads": {name: os.environ.get(name) for name in THREAD_VARIABLES}},
        "inputs_sha256": {name: sha256_file(INTERMEDIATE / name) for name in inputs},
        "stored_digests_sha256": {MEASURE_DIGEST.name: sha256_file(MEASURE_DIGEST),
                                  VALIDITY_DIGEST.name: sha256_file(VALIDITY_DIGEST)},
        "basis": f"reference prior {PRIMARY_PRIOR}, held-out per-source calibration (participant-grouped 5 folds, "
                 "seed 0), beta 1",
        "decoders": list(DECODERS),
        "headline_decoder": HEADLINE,
        "definitions": DEFINITIONS,
        "methods": {"explained_variance": EXPLAINED_VARIANCE_METHOD, "absolute_terms": ABSOLUTE_TERMS_METHOD},
        "counterexample": counterexample,
        "properties": properties,
        "path_identity": path_identity,
        "explained_variance": {decoder: block["explained_variance"] for decoder, block in blocks.items()},
        "absolute_terms": {decoder: block["absolute_terms"] for decoder, block in blocks.items()},
        "n_selections": {decoder: block["n_selections"] for decoder, block in blocks.items()},
        "n_participants": {decoder: block["n_participants"] for decoder, block in blocks.items()},
        "checks": {decoder: block["checks"] for decoder, block in blocks.items()},
        "decoder_seconds": {decoder: block["seconds"] for decoder, block in blocks.items()},
    }
    digest["seconds"] = round(time.time() - started, 1)
    DIGEST.parent.mkdir(parents=True, exist_ok=True)
    DIGEST.write_text(json.dumps(_clean(digest), indent=2, allow_nan=False) + "\n")
    _log(f"wrote {DIGEST} in {digest['seconds']} s")


if __name__ == "__main__":
    main()
