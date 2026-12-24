"""Dual-source intervention: an independent target for attributing each emitted symbol to the EEG or the language model.

Each source of a selection is replaced by another real draw from its own population, and the share of draws that
change the emitted symbol (fused argmax, ties to the lowest index) is counted:

- EEG (R_N): the calibrated neural posterior of another static selection by the same participant in the same
  condition, 200 draws with replacement from that pool, never the selection itself (numpy default_rng(20260726));
- language (R_P): the reference prior for each of the 200 stored stratified permuted contexts
  (output/intermediate/permuted_context_selections_stratified.parquet, seeds 0-199), raised to 1 / t_lm of the
  selection's own held-out prior temperature (ncf_counterfactual's join and tempering, reproduced exactly).

Delta = R_P - R_N. With v(S) the probability that the emitted symbol is kept when the sources in S are kept and the
others replaced, v({N, P}) = 1, v({P}) = 1 - R_N and v({N}) = 1 - R_P, so the two-player Shapley values give
phi_P - phi_N = v({P}) - v({N}) = Delta, whatever v({}) is.

Sample: static selections only (dynamic recordings end at the online stop). Two kinds are excluded and counted:
selections whose context cannot be permuted (R_P = 0 by construction) and selections with no other static selection
of the same participant and condition (their EEG cannot be replaced).

Headline (Q1): the cross-fitted partial Spearman correlation of NCF (as prior share) with Delta given the conventional
set (fused top-p and entropy; neural top-p, entropy and support; disagreement; prior support, top-p and entropy;
number of sequences). Both are residualised with HistGradientBoostingRegressor(random_state=0) under
participant-grouped 5-fold cross-fitting, and the residuals are rank-correlated. Intervals: participant-cluster
bootstrap with run_stats.cluster_bootstrap's draws (2,000 replicates, seed 20260726) on the cross-fitted residuals;
200 replicates that refit the residualisation are reported beside it. Two-sided bootstrap p = 2 x min(share of
replicates <= 0, share >= 0), floored at 1 / (N + 1). q1.holm_input names the refit check's p as the one that enters
the Holm family (ncf_headlines), so that it is not mistaken for the fixed-model p beside it.

Also per decoder: every predictor's oriented Spearman correlation with Delta and its AUROC for R_P > R_N; each
conventional predictor's partial correlation given the others plus NCF; the headline repeated for the JS, Hellinger,
reverse-KL and log-odds shares; and, as a sensitivity analysis, the EEG intervention as a within-selection
flash-sequence bootstrap (same number of sequences, per-bin held-out temperatures of dynamic_stopping_digest).

Frames: measure_comparison's calibrated frames (reference prior Qwen/Qwen2.5-32B, held-out per-source temperatures,
participant-grouped 5 folds, seed 0, beta 1), for swlda8 (headline) and logistic. The run stops unless they reproduce
measure_comparison_digest and the stored permutation control exactly.

Writes output/ncf_intervention_digest.json.

Usage: OMP_NUM_THREADS=1 python scripts/ncf_intervention.py
"""

from __future__ import annotations

import os

THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
for _name in THREAD_VARIABLES:
    os.environ.setdefault(_name, "1")

import json  # noqa: E402
import platform  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import rankdata  # noqa: E402
from sklearn.ensemble import HistGradientBoostingRegressor  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402
from threadpoolctl import threadpool_limits  # noqa: E402

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "scripts"))

from authorship.attribution import PROBABILITY_FLOOR  # noqa: E402
from authorship.flashes import unpack_membership  # noqa: E402
from authorship.measures import _distance_rows, _validate_rows, prior_share_variants, replicate_draws  # noqa: E402
from authorship.source_shares import TOTAL_FLOOR, conventional_summaries, source_shares  # noqa: E402
from authorship.validity import collection_stratum  # noqa: E402
from decoder_validity import _clean, code_sha  # noqa: E402
from authorship.provenance import sha256_file  # noqa: E402
from measure_comparison import KEY_COLUMNS, VALIDITY_DIGEST, _interval, _load_selections, _stack  # noqa: E402
import ncf_counterfactual as nc  # noqa: E402
from run_stats import (  # noqa: E402
    CLUSTER,
    INTERMEDIATE,
    N_BOOTSTRAP,
    OUTPUT,
    PRIMARY_PRIOR,
    SEED,
    cluster_bootstrap,
    participant_mean,
    two_sided_p,
)

DIGEST = OUTPUT / "ncf_intervention_digest.json"
DRAWS = INTERMEDIATE / "permuted_context_selections_stratified.parquet"
MEASURE_DIGEST = PROJECT / "results" / "digests" / "measure_comparison_digest.json"
LADDER_DIGEST = PROJECT / "results" / "digests" / "decoder_ladder_digest.json"
STATS_DIGEST = PROJECT / "results" / "digests" / "stats_digest.json"
STOPPING_DIGEST = PROJECT / "results" / "digests" / "dynamic_stopping_digest.json"
CODE_FILES = ("scripts/ncf_intervention.py", "scripts/ncf_counterfactual.py", "authorship/source_shares.py")

DECODERS = ("swlda8", "logistic")
HEADLINE = "swlda8"
N_NEURAL_DRAWS = 200
N_SEQUENCE_DRAWS = 200
N_FOLDS = 5
REFIT_REPLICATES = 200
WORKERS = 2
FLASHES_PER_BIN = 18
# As dynamic_stopping.raw_paths: swlda8 uses every recorded flash (as online), the logistic decoder the
# artefact-free flashes.
ALL_FLASH_DECODERS = ("swlda8",)

NCF = "prior_share"
CONVENTIONAL = ("fused_top_p", "fused_entropy_bits", "neural_top_p", "neural_entropy_bits", "neural_support",
                "disagreement", "prior_support", "prior_top_p", "prior_entropy_bits", "n_sequences")
SHARE_VARIANTS = (NCF, "prior_share_js", "prior_share_hellinger", "prior_share_reverse_kl", "prior_share_logodds")
PREDICTORS = (NCF,) + CONVENTIONAL + SHARE_VARIANTS[1:]
# Expected direction of each predictor: +1 when a higher value is expected with more pull from the prior relative
# to the EEG (higher Delta). Comparisons use |rho| and record the observed sign, so a wrong guess costs nothing.
PREDICTOR_SIGN = {
    NCF: 1, "fused_top_p": -1, "fused_entropy_bits": 1, "neural_top_p": -1, "neural_entropy_bits": 1,
    "neural_support": -1, "disagreement": 1, "prior_support": 1, "prior_top_p": 1, "prior_entropy_bits": -1,
    "n_sequences": -1, "prior_share_js": 1, "prior_share_hellinger": 1, "prior_share_reverse_kl": 1,
    "prior_share_logodds": 1,
}
HISTOGRAM_SHARE_EDGES = np.round(np.linspace(0.0, 1.0, 21), 10)
HISTOGRAM_DELTA_EDGES = np.round(np.linspace(-1.0, 1.0, 21), 10)
N_QUINTILES = 5

DEFINITIONS = {
    "eeg_intervention": "R_N: the selection's calibrated neural posterior is replaced by the calibrated neural posterior "
                        f"of another static selection by the same participant in the same condition; {N_NEURAL_DRAWS} "
                        "draws with replacement from that pool (never the selection itself; the pool includes "
                        "selections excluded from the analysis because their context cannot be permuted), numpy "
                        f"default_rng({SEED}), drawn in selection order, so both decoders use the same draws",
    "language_intervention": "R_P: the selection's calibrated prior is replaced by the reference prior for each of the "
                             "200 stored stratified permuted contexts (seeds 0-199), raised to 1 / t_lm of the "
                             "selection's own held-out prior temperature and renormalized (ncf_counterfactual)",
    "change": "a draw changes the emission when the fused argmax at beta 1 differs from the emitted symbol (the fused "
              "argmax under both true sources); ties go to the lowest index",
    "delta": "Delta = R_P - R_N, in [-1, 1]; positive when replacing the context changes the emission more often than "
             "replacing the EEG (prior-dominant). Caveat on intervention strength: the two replacements are not "
             "equally strong. Swapping the EEG for another selection's changes the emitted symbol in about 94% of "
             "draws (R_N), swapping the context for a permuted one in about 9-12% (R_P), so Delta is negative for "
             "about 97% of selections and its level mostly reflects that difference in strength; the analysis uses "
             "the rank of Delta across selections, and its sign is not read as which source carries the symbol",
    "donor_draw_noise": "the EEG replacements are 200 random donors per selection, so R_N and Delta carry Monte Carlo "
                        "noise from the donor draws that no interval here includes; a different draw of the donors "
                        "moves the headline partial correlation (Q1) by about 0.008 (an independent re-derivation "
                        "with its own donor draws gave 0.033 where this digest gives 0.041 for swlda8)",
    "holm_input": "q1.holm_input names the p value that enters the Holm family (ncf_headlines): the two-sided "
                  "bootstrap p of the refit check (q1.refit_check.refit_two_sided_p, 200 replicates with the "
                  "residualisation models fitted again inside each replicate), not q1.two_sided_p, which holds the "
                  "fitted models fixed and so understates the spread (a lower bound on the width of the interval)",
    "shapley_identity": "with v(S) the probability that the emitted symbol is kept when the sources in S are kept and "
                        "the others replaced: v({N, P}) = 1, v({P}) = 1 - R_N, v({N}) = 1 - R_P; the two-player "
                        "Shapley values phi_P = [v({P}) - v({}) + v({N, P}) - v({N})] / 2 and phi_N = [v({N}) - v({}) + "
                        "v({N, P}) - v({P})] / 2 give phi_P - phi_N = v({P}) - v({N}) = R_P - R_N = Delta for any v({})",
    "sample": "static selections (study x condition cells of authorship.validity.STATIC_CELLS); dynamic selections never "
              "enter the analysis or a replacement pool",
    "exclusions": "non-permutable: the selection has no stored permuted context (every position-0 selection and one "
                  "singleton stratum), so R_P = 0 by construction; unreplaceable: no other static selection of the "
                  "same participant and condition, so the EEG cannot be replaced; both are counted, and a selection "
                  "may fall under both",
    "ncf": "NCF from authorship.source_shares at beta 1 (the published NCF); the predictor is the prior share 1 - NCF; "
           f"undefined (missing, not 0) when D(f || p) + D(f || n) <= {TOTAL_FLOOR}",
    "conventional_set": "fused top-p and fused entropy (bits); neural top-p, neural entropy (bits) and neural support "
                        "(neural probability of the emitted symbol); disagreement (neural argmax differs from the "
                        "emitted symbol); prior support (calibrated prior probability of the emitted symbol), prior "
                        "top-p and prior entropy (bits); number of stimulus sequences recorded",
    "share_variants": "prior share = displacement of the fused posterior from the EEG over the sum of both "
                      "displacements: KL (NCF), Jensen-Shannon divergence and Hellinger distance with f as first "
                      "argument (measures.prior_share_variants), reverse KL D(n || f) / [D(n || f) + D(p || f)], and "
                      "the log-odds share of the emitted symbol (measures.prior_share_variants 'logodds'); each is "
                      f"missing when its denominator is below {TOTAL_FLOOR}",
    "orientation": "PREDICTOR_SIGN gives each predictor's expected direction (+1 = higher with more pull from the "
                   "prior); oriented rho = sign x raw rho; comparisons between predictors use |rho| and record the "
                   "observed sign",
    "q1": "partial Spearman of the prior share with Delta given the conventional set: both residualised with "
          "HistGradientBoostingRegressor(random_state=0, one OpenMP thread) under participant-grouped "
          f"{N_FOLDS}-fold cross-fitting (sklearn GroupKFold, no shuffling), then the Spearman correlation of the "
          "out-of-fold residuals",
    "partial_conventional": "the partial Spearman of each conventional predictor with Delta given the other nine and "
                            "the prior share, computed the same way",
    "auroc_prior_dominant": "AUROC of each oriented predictor for R_P > R_N (Delta > 0) against Delta <= 0",
    "spearman_with_components": "point Spearman correlation of each predictor with R_P and with R_N separately, to "
                                "show which intervention drives the ranking by Delta (no intervals)",
    "bootstrap": f"participant-cluster bootstrap with run_stats.cluster_bootstrap's draws ({N_BOOTSTRAP} replicates, "
                 f"seed {SEED}; authorship.measures.replicate_draws, checked against cluster_bootstrap). Every "
                 "statistic pools selections, so relabelling repeated draws changes none of them; all statistics use "
                 "the same replicates, so differences are paired. Partial correlations are recomputed on each "
                 "replicate from the cross-fitted residuals of the full sample (residualisation models held fixed); "
                 f"refit_check refits the residualisation on the first {REFIT_REPLICATES} replicates, grouping folds "
                 "by the original participant so copies of a participant stay in one fold",
    "two_sided_p": "2 x min(share of replicates <= 0, share of replicates >= 0), floored at 1 / (N + 1) "
                   "(run_stats.two_sided_p against 0)",
    "bootstrap_sensitivity": "R_N from a within-selection flash-sequence bootstrap: the selection's recorded sequences "
                             f"are resampled with replacement ({N_SEQUENCE_DRAWS} draws, same number of sequences, "
                             f"numpy default_rng({SEED})), the evidence of the resampled flashes is summed as in "
                             "authorship.flashes.posterior_path, the posterior is calibrated with the participant's "
                             f"held-out temperature for its {FLASHES_PER_BIN}-flash bin from dynamic_stopping_digest "
                             "(calibration block; last bin beyond the fitted range), and fused with the selection's "
                             "own calibrated prior; selections with a single sequence cannot be resampled and are "
                             "excluded and counted",
}


def _log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S %Z')}] {message}", flush=True)


# ---------------------------------------------------------------- pools and exclusions


def replacement_pool(selections: pd.DataFrame) -> dict[tuple[str, str], np.ndarray]:
    """Row positions of the static selections of each (participant, condition); dynamic rows are never pooled."""
    pools: dict[tuple[str, str], list[int]] = {}
    cells = zip(selections["study"].to_numpy(), selections["condition"].to_numpy(),
                selections[CLUSTER].to_numpy())
    for position, (study, condition, participant) in enumerate(cells):
        if collection_stratum(study, condition) == "static":
            pools.setdefault((str(participant), str(condition)), []).append(position)
    return {key: np.asarray(members, dtype=np.int64) for key, members in pools.items()}


def replacement_candidates(selections: pd.DataFrame, pools: dict) -> list[np.ndarray]:
    """For every row, the other members of its pool (never the row itself); empty for dynamic rows."""
    out = [np.empty(0, dtype=np.int64) for _ in range(len(selections))]
    for members in pools.values():
        for position in members:
            out[int(position)] = members[members != position]
    return out


def eligible_selections(selections: pd.DataFrame, permutable_row_ids) -> tuple[np.ndarray, list[np.ndarray], dict]:
    """Positions of the static selections that can be permuted and replaced, their replacement candidates, counts."""
    n = len(selections)
    pools = replacement_pool(selections)
    candidates = replacement_candidates(selections, pools)
    static = np.zeros(n, dtype=bool)
    for members in pools.values():
        static[members] = True
    ids = np.asarray(sorted(set(int(i) for i in permutable_row_ids)), dtype=np.int64)
    if len(ids) and (ids.min() < 0 or ids.max() >= n):
        raise ValueError("a permutable row id lies outside the selections")
    permutable = np.zeros(n, dtype=bool)
    permutable[ids] = True
    replaceable = np.array([len(c) > 0 for c in candidates], dtype=bool)
    nonpermutable = static & ~permutable
    unreplaceable = static & ~replaceable
    eligible = static & permutable & replaceable
    positions = np.flatnonzero(eligible)
    sizes = np.array([len(members) for members in pools.values()], dtype=np.int64)
    counts = {
        "n_selections": int(n),
        "n_dynamic_excluded": int((~static).sum()),
        "n_static": int(static.sum()),
        "n_nonpermutable_excluded": int(nonpermutable.sum()),
        "n_unreplaceable_excluded": int(unreplaceable.sum()),
        "n_excluded_both_reasons": int((nonpermutable & unreplaceable).sum()),
        "n_excluded": int((nonpermutable | unreplaceable).sum()),
        "n_eligible": int(len(positions)),
        "n_participants_eligible": int(selections[CLUSTER].iloc[positions].nunique()),
        "n_pools": int(len(pools)),
        "pool_size_min": int(sizes.min()) if len(sizes) else 0,
        "pool_size_median": float(np.median(sizes)) if len(sizes) else 0.0,
        "pool_size_max": int(sizes.max()) if len(sizes) else 0,
    }
    return positions, [candidates[p] for p in positions], counts


# ---------------------------------------------------------------- interventions


def tempered_permuted_priors(prior_matrix, context_index, t_lm) -> np.ndarray:
    """(rows, draws, K) priors of the permuted contexts at each row's held-out prior temperature.

    The same operations as ncf_counterfactual.counterfactual_flips (floor, power 1 / t_lm, renormalize), so the
    rows are bit-identical to the ones it fuses.
    """
    priors = np.asarray(prior_matrix, dtype=float)
    index = np.asarray(context_index, dtype=np.int64)
    exponent = 1.0 / np.asarray(t_lm, dtype=float)[:, None, None]
    if index.ndim != 2 or len(index) != len(exponent):
        raise ValueError("context_index must be (rows, draws) with one t_lm per row")
    scaled = np.power(np.maximum(priors[index], PROBABILITY_FLOOR), exponent)
    return scaled / scaled.sum(axis=2, keepdims=True)


def _fused_argmax(neural_rows, prior_rows) -> np.ndarray:
    """Fused argmax at beta 1 (source_shares' fusion, bit-identical to measures.fuse_rows); ties to the lowest index."""
    return source_shares(neural_rows, prior_rows, 1.0)["fused"].argmax(axis=1)


def intervention_rates(neural, prior, permuted_priors, pool_neural, *, rng,
                       n_neural_draws: int = N_NEURAL_DRAWS) -> pd.DataFrame:
    """R_P, R_N and Delta for every selection that can be permuted and replaced.

    neural, prior: (n, K) calibrated rows under the true sources. permuted_priors[i]: (D_i, K) priors of the
    selection's permuted contexts, already at its prior temperature (empty: no permuted context). pool_neural[i]:
    (m_i, K) calibrated neural posteriors of the other selections in its pool (empty: alone in its pool). For each
    eligible row, R_P is the share of its D_i contexts and R_N the share of n_neural_draws pool draws (with
    replacement, rng.integers in row order) whose fused argmax differs from the true emission. The two kinds of
    ineligible row are dropped and counted in ``attrs["exclusions"]``.
    """
    neural = np.asarray(neural, dtype=float)
    prior = np.asarray(prior, dtype=float)
    if neural.ndim != 2 or neural.shape != prior.shape:
        raise ValueError("neural and prior must be (n, K) arrays of the same shape")
    n, k = neural.shape
    if len(permuted_priors) != n or len(pool_neural) != n:
        raise ValueError("permuted_priors and pool_neural need one entry per row")
    emitted = _fused_argmax(neural, prior)
    n_prior = np.array([0 if p is None else len(p) for p in permuted_priors], dtype=np.int64)
    n_pool = np.array([0 if p is None else len(p) for p in pool_neural], dtype=np.int64)
    nonpermutable, unreplaceable = n_prior == 0, n_pool == 0
    records = []
    for i in np.flatnonzero(~nonpermutable & ~unreplaceable):
        permuted = np.asarray(permuted_priors[i], dtype=float).reshape(-1, k)
        prior_changed = _fused_argmax(np.repeat(neural[i][None, :], len(permuted), axis=0), permuted) != emitted[i]
        picks = rng.integers(0, n_pool[i], size=n_neural_draws)
        replacement = np.asarray(pool_neural[i], dtype=float).reshape(-1, k)[picks]
        neural_changed = _fused_argmax(replacement, np.repeat(prior[i][None, :], n_neural_draws, axis=0)) != emitted[i]
        r_prior, r_neural = float(prior_changed.mean()), float(neural_changed.mean())
        records.append({"position": int(i), "emitted": int(emitted[i]), "r_prior": r_prior, "r_neural": r_neural,
                        "delta": r_prior - r_neural, "n_prior_draws": int(len(permuted)),
                        "n_neural_draws": int(n_neural_draws)})
    columns = ["position", "emitted", "r_prior", "r_neural", "delta", "n_prior_draws", "n_neural_draws"]
    out = pd.DataFrame(records, columns=columns)
    out.attrs["exclusions"] = {
        "n_input": int(n),
        "n_nonpermutable_excluded": int(nonpermutable.sum()),
        "n_unreplaceable_excluded": int(unreplaceable.sum()),
        "n_excluded_both_reasons": int((nonpermutable & unreplaceable).sum()),
        "n_eligible": int(len(out)),
    }
    return out


def two_player_shapley(*, v_none: float, v_prior_kept: float, v_neural_kept: float,
                       v_both: float) -> tuple[float, float]:
    """(phi_prior, phi_neural) of the two-player game with value v(S) for the sources S kept."""
    phi_prior = 0.5 * ((v_prior_kept - v_none) + (v_both - v_neural_kept))
    phi_neural = 0.5 * ((v_neural_kept - v_none) + (v_both - v_prior_kept))
    return phi_prior, phi_neural


# ---------------------------------------------------------------- predictors


def share_variants(neural, prior, fused) -> dict[str, np.ndarray]:
    """The prior share under KL (NCF), JS, Hellinger, reverse KL and log-odds; missing where undefined, never 0."""
    n = _validate_rows(neural, "p_neural")
    p = _validate_rows(prior, "p_lm")
    f = _validate_rows(fused, "p_fused")
    out = {NCF: prior_share_variants(fused, neural, prior, "kl")}
    for name, kind in (("prior_share_js", "js"), ("prior_share_hellinger", "hellinger")):
        values = prior_share_variants(fused, neural, prior, kind)
        total = _distance_rows(f, n, kind) + _distance_rows(f, p, kind)
        out[name] = np.where(total > TOTAL_FLOOR, values, np.nan)
    from_neural = _distance_rows(n, f, "kl")
    from_prior = _distance_rows(p, f, "kl")
    total = from_neural + from_prior
    reverse = np.full(len(f), np.nan)
    defined = total > TOTAL_FLOOR
    reverse[defined] = from_neural[defined] / total[defined]
    out["prior_share_reverse_kl"] = reverse
    out["prior_share_logodds"] = prior_share_variants(fused, neural, prior, "logodds")
    return {name: out[name] for name in SHARE_VARIANTS}


# ---------------------------------------------------------------- rank statistics and cross-fitting


def spearman(a, b) -> float:
    """Spearman correlation over the rows where both are finite (average ranks); NaN if undefined."""
    x = np.asarray(a, dtype=float)
    y = np.asarray(b, dtype=float)
    keep = np.isfinite(x) & np.isfinite(y)
    if keep.sum() < 3:
        return float("nan")
    rx, ry = rankdata(x[keep]), rankdata(y[keep])
    rx -= rx.mean()
    ry -= ry.mean()
    denominator = np.sqrt(np.dot(rx, rx) * np.dot(ry, ry))
    return float(np.dot(rx, ry) / denominator) if denominator > 0 else float("nan")


def auroc(positive, score) -> float:
    """Mann-Whitney AUROC of score for positive against the rest (rows with a finite score); NaN with one class."""
    labels = np.asarray(positive, dtype=bool)
    values = np.asarray(score, dtype=float)
    keep = np.isfinite(values)
    labels, values = labels[keep], values[keep]
    n_positive = int(labels.sum())
    n_negative = int(len(labels) - n_positive)
    if n_positive == 0 or n_negative == 0:
        return float("nan")
    ranks = rankdata(values)
    return float((ranks[labels].sum() - n_positive * (n_positive + 1) / 2.0) / (n_positive * n_negative))


def cross_fitted_residuals(values, covariates, groups, n_folds: int = N_FOLDS, seed: int = 0) -> np.ndarray:
    """Out-of-fold residuals of a gradient-boosting regression of values on covariates, participant-grouped folds."""
    target = np.asarray(values, dtype=float)
    matrix = np.asarray(covariates, dtype=float)
    if matrix.ndim == 1:
        matrix = matrix[:, None]
    group_values = np.asarray(groups)
    if not len(target) == len(matrix) == len(group_values):
        raise ValueError("values, covariates and groups must have the same length")
    if not (np.isfinite(target).all() and np.isfinite(matrix).all()):
        raise ValueError("values and covariates must be finite; drop missing rows explicitly")
    predictions = np.full(len(target), np.nan)
    with threadpool_limits(limits=1, user_api="openmp"):
        for train, test in GroupKFold(n_splits=n_folds).split(matrix, target, group_values):
            model = HistGradientBoostingRegressor(random_state=seed)
            model.fit(matrix[train], target[train])
            predictions[test] = model.predict(matrix[test])
    if not np.isfinite(predictions).all():
        raise RuntimeError("a row received no out-of-fold prediction")
    return target - predictions


def cross_fitted_partial_spearman(x, y, covariates, groups, *, n_folds: int = N_FOLDS, seed: int = 0) -> float:
    """Spearman correlation of the cross-fitted residuals of x and of y on the covariates."""
    return spearman(cross_fitted_residuals(x, covariates, groups, n_folds, seed),
                    cross_fitted_residuals(y, covariates, groups, n_folds, seed))


def orientation_comparison(rhos: dict[str, float], reference: str, signs: dict[str, int]) -> dict[str, dict]:
    """Raw rho, the expected sign, oriented rho, the observed sign and |rho|, with |rho_reference| - |rho|."""
    out = {}
    for name, rho in rhos.items():
        out[name] = {
            "raw_rho": float(rho),
            "a_priori_sign": int(signs[name]),
            "oriented_rho": float(signs[name] * rho),
            "observed_sign": int(np.sign(rho)),
            "abs_rho": float(abs(rho)),
            "abs_rho_reference_minus_abs_rho": float(abs(rhos[reference]) - abs(rho)),
        }
    return out


def bootstrap_p(draws) -> float:
    """Two-sided bootstrap p against 0: 2 x min(share <= 0, share >= 0), floored at 1 / (N + 1)."""
    values = np.asarray(draws, dtype=float)
    return float(two_sided_p(values[np.isfinite(values)], 0.0))


# ---------------------------------------------------------------- flash-sequence bootstrap


def sequence_evidence(scores, membership, use, sequence_index) -> tuple[np.ndarray, np.ndarray]:
    """Per sequence: summed log evidence over the 36 symbols (as posterior_path adds it) and the recorded flashes."""
    flash_membership = np.asarray(membership, dtype=float)
    used = np.asarray(use, dtype=bool)
    contribution = flash_membership * np.where(used, np.asarray(scores, dtype=float), 0.0)[:, None]
    labels, inverse = np.unique(np.asarray(sequence_index), return_inverse=True)
    evidence = np.zeros((len(labels), flash_membership.shape[1]))
    np.add.at(evidence, inverse, contribution)
    return evidence, np.bincount(inverse, minlength=len(labels)).astype(np.int64)


def posterior_from_evidence(evidence) -> np.ndarray:
    """Rows of summed log evidence to posteriors (the final step of authorship.flashes.posterior_path)."""
    log_evidence = np.asarray(evidence, dtype=float)
    log_evidence = log_evidence - log_evidence.max(axis=1, keepdims=True)
    weights = np.exp(log_evidence)
    return weights / weights.sum(axis=1, keepdims=True)


def bin_temperature(by_bin, n_flashes: int, flashes_per_bin: int = FLASHES_PER_BIN) -> float:
    """Temperature of the bin (n_flashes - 1) // flashes_per_bin; the last fitted bin beyond the fitted range."""
    return float(by_bin[min((int(n_flashes) - 1) // flashes_per_bin, len(by_bin) - 1)])


def _calibrate_rows(rows: np.ndarray, temperatures: np.ndarray) -> np.ndarray:
    scaled = np.power(np.maximum(rows, PROBABILITY_FLOOR), 1.0 / np.asarray(temperatures, dtype=float)[:, None])
    return scaled / scaled.sum(axis=1, keepdims=True)


def sequence_bootstrap_rate(evidence, counts, prior_row, emitted: int, by_bin, *, rng,
                            n_draws: int = N_SEQUENCE_DRAWS,
                            flashes_per_bin: int = FLASHES_PER_BIN) -> tuple[float, int]:
    """Share of sequence resamples whose fused argmax differs from the emission, and the unresampled fused argmax."""
    evidence = np.asarray(evidence, dtype=float)
    counts = np.asarray(counts, dtype=np.int64)
    prior_row = np.asarray(prior_row, dtype=float)
    n_sequences = len(evidence)
    picks = rng.integers(0, n_sequences, size=(n_draws, n_sequences))
    posteriors = posterior_from_evidence(evidence[picks].sum(axis=1))
    temperatures = np.array([bin_temperature(by_bin, total, flashes_per_bin) for total in counts[picks].sum(axis=1)])
    calibrated = _calibrate_rows(posteriors, temperatures)
    changed = _fused_argmax(calibrated, np.repeat(prior_row[None, :], n_draws, axis=0)) != int(emitted)
    full = _calibrate_rows(posterior_from_evidence(evidence.sum(axis=0)[None, :]),
                           np.array([bin_temperature(by_bin, counts.sum(), flashes_per_bin)]))
    identity = int(_fused_argmax(full, prior_row[None, :])[0])
    return float(changed.mean()), identity


# ---------------------------------------------------------------- statistics on bootstrap replicates


class RankStatistics:
    """Every rank statistic of one outcome on a set of rows (with repeats): marginal, AUROC and partial."""

    def __init__(self, data: pd.DataFrame, outcome: str, predictors, partials: dict[str, tuple[np.ndarray, np.ndarray]],
                 conventional_partials=()):
        self.outcome = data[outcome].to_numpy(dtype=float)
        self.positive = self.outcome > 0
        self.predictors = {name: PREDICTOR_SIGN[name] * data[name].to_numpy(dtype=float) for name in predictors}
        self.raw = {name: data[name].to_numpy(dtype=float) for name in predictors}
        self.partials = partials
        self.conventional_partials = tuple(conventional_partials)

    def __call__(self, rows: np.ndarray) -> dict[str, float]:
        y = self.outcome[rows]
        positive = self.positive[rows]
        out: dict[str, float] = {}
        for name in self.predictors:
            out[f"rho:{name}"] = spearman(self.raw[name][rows], y)
            out[f"auroc:{name}"] = auroc(positive, self.predictors[name][rows])
        for name in self.predictors:
            if name != NCF and NCF in self.predictors:
                out[f"abs_rho_ncf_minus:{name}"] = abs(out[f"rho:{NCF}"]) - abs(out[f"rho:{name}"])
                out[f"auroc_distance_ncf_minus:{name}"] = (abs(out[f"auroc:{NCF}"] - 0.5)
                                                           - abs(out[f"auroc:{name}"] - 0.5))
        for label, (residual_x, residual_y) in self.partials.items():
            out[f"partial:{label}"] = spearman(residual_x[rows], residual_y[rows])
        for name in self.conventional_partials:
            out[f"abs_partial_ncf_minus:{name}"] = abs(out[f"partial:{NCF}"]) - abs(out[f"partial:{name}"])
        return out


def bootstrap_statistics(statistics: RankStatistics, clusters, n_replicates: int = N_BOOTSTRAP,
                         seed: int = SEED) -> tuple[dict[str, np.ndarray], np.ndarray, list[np.ndarray]]:
    """statistics on every replicate of run_stats.cluster_bootstrap's participant draws."""
    names, draws = replicate_draws(clusters, n_replicates, seed)
    position = {name: index for index, name in enumerate(names)}
    codes = np.array([position[name] for name in np.asarray(clusters)])
    blocks = [np.flatnonzero(codes == index) for index in range(len(names))]
    collected: dict[str, list[float]] = {}
    for drawn in draws:
        rows = np.concatenate([blocks[c] for c in drawn])
        for key, value in statistics(rows).items():
            collected.setdefault(key, []).append(value)
    return {key: np.asarray(values) for key, values in collected.items()}, draws, blocks


def _refit_chunk(arguments) -> list[float]:
    x, y, covariates, groups, blocks, chunk = arguments
    out = []
    for drawn in chunk:
        rows = np.concatenate([blocks[c] for c in drawn])
        rows = rows[np.isfinite(x[rows])]  # a missing NCF is dropped, as in the point estimate
        out.append(cross_fitted_partial_spearman(x[rows], y[rows], covariates[rows], groups[rows]))
    return out


def refit_check(x, y, covariates, groups, draws, blocks, fixed_draws: np.ndarray, point: float,
                n_replicates: int = REFIT_REPLICATES, workers: int = WORKERS) -> dict:
    """The headline partial with the residualisation refitted on each of the first n_replicates bootstrap draws."""
    started = time.time()
    selected = draws[:n_replicates]
    chunks = [selected[i::workers] for i in range(workers)]
    order = [np.arange(n_replicates)[i::workers] for i in range(workers)]
    arguments = [(x, y, covariates, groups, blocks, chunk) for chunk in chunks]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(_refit_chunk, arguments))
    refit = np.full(n_replicates, np.nan)
    for index, values in zip(order, results):
        refit[index] = values
    fixed = np.asarray(fixed_draws[:n_replicates], dtype=float)
    finite = refit[np.isfinite(refit)]
    return {
        "n_replicates": int(n_replicates),
        "replicates": f"the first {n_replicates} of the {len(draws)} run_stats.cluster_bootstrap draws",
        "refit_mean": float(finite.mean()),
        "refit_sd": float(finite.std(ddof=1)),
        "fixed_residual_sd_same_replicates": float(np.nanstd(fixed, ddof=1)),
        "fixed_residual_sd_all_replicates": float(np.nanstd(fixed_draws, ddof=1)),
        "sd_ratio_refit_over_fixed_same_replicates": float(finite.std(ddof=1) / np.nanstd(fixed, ddof=1)),
        "refit_percentile_interval": _interval(refit, point),
        "refit_two_sided_p": bootstrap_p(refit),
        "seconds": round(time.time() - started, 1),
    }


def holm_input(refit: dict) -> dict:
    """The p that enters the Holm family for Q1: the refit check's, named here so that it is not mistaken for the
    fixed-model two_sided_p beside it. A pointer to a value already in the digest; nothing is recomputed."""
    return {
        "p_two_sided": refit["refit_two_sided_p"],
        "path": "q1.refit_check.refit_two_sided_p",
        "source": f"refit check, {refit['n_replicates']} replicates with the residualisation models fitted again "
                  "inside each replicate; not q1.two_sided_p, which holds the fitted models fixed",
    }


# ---------------------------------------------------------------- frames


def _flash_table(decoder: str, selections: pd.DataFrame) -> pd.DataFrame:
    flash = pd.read_parquet(INTERMEDIATE / f"flash_{decoder}.parquet",
                            columns=KEY_COLUMNS + ["flash_scores", "flash_masks", "artifact_free", "sequence_index"])
    if len(flash) != len(selections) or not (flash[KEY_COLUMNS].to_numpy() == selections[KEY_COLUMNS].to_numpy()).all():
        raise RuntimeError(f"flash_{decoder}.parquet is not row-aligned to the selections")
    return flash


def _sequence_records(decoder: str, flash: pd.DataFrame, positions: np.ndarray) -> tuple[list, list]:
    evidence, counts = [], []
    for i in positions:
        scores = np.asarray(flash["flash_scores"].iat[i], dtype=float)
        membership = unpack_membership(np.asarray(flash["flash_masks"].iat[i], dtype=np.int64))
        use = (np.ones(len(scores), dtype=bool) if decoder in ALL_FLASH_DECODERS
               else np.asarray(flash["artifact_free"].iat[i], dtype=bool))
        block, count = sequence_evidence(scores, membership, use, np.asarray(flash["sequence_index"].iat[i]))
        evidence.append(block)
        counts.append(count)
    return evidence, counts


def stopping_temperatures(decoder: str) -> dict:
    """Per-bin held-out neural temperatures and participant folds of dynamic_stopping_digest (calibration block)."""
    block = json.loads(STOPPING_DIGEST.read_text())["calibration"][decoder]
    if block["calibration"] != "held_out_per_bin" or block["flashes_per_bin"] != FLASHES_PER_BIN:
        raise RuntimeError(f"{decoder}: unexpected stopping calibration {block['calibration']}")
    return {"by_fold": [list(map(float, fold)) for fold in block["fold_temperatures_by_bin"]],
            "fold_of": dict(block["fold_of_participant"]),
            "full_path_vs_stored_posterior_max_abs_difference": block["full_path_vs_stored_posterior_max_abs_difference"]}


def calibrated_inputs(decoder: str, priors: pd.DataFrame, draws: pd.DataFrame, prior_matrix: np.ndarray,
                      lookup: dict[str, int]) -> dict:
    """The calibrated frame of ncf_counterfactual (checked against measure_comparison) with its shares and summaries."""
    selections = _load_selections(decoder)
    _log(f"{decoder}: calibrated frame")
    signals, calibrated = nc.true_context_frame(selections, priors)
    checks = {"measure_comparison_frame": nc.frame_checks(decoder, signals, calibrated)}
    _log(f"{decoder}: permutation-control reproduction")
    checks["table_s29_permutation_control"] = nc.table_s29_checks(decoder, selections, priors, draws, prior_matrix,
                                                                  lookup)
    neural = _stack(calibrated["p_neural_calibrated"])
    prior = _stack(calibrated["p_lm_calibrated"])
    shares = source_shares(neural, prior, 1.0)
    if not np.array_equal(shares["prior_share"], signals[NCF].to_numpy(dtype=float), equal_nan=True):
        raise RuntimeError(f"{decoder}: source_shares prior share differs from the calibrated frame")
    summaries = conventional_summaries(neural, prior, shares["fused"])
    for column in summaries.columns:
        if column in signals.columns and not np.array_equal(summaries[column].to_numpy(), signals[column].to_numpy()):
            raise RuntimeError(f"{decoder}: conventional summary {column} differs from the calibrated frame")
    emitted = shares["fused"].argmax(axis=1)
    if not np.array_equal(emitted, signals["emitted"].to_numpy()):
        raise RuntimeError(f"{decoder}: emitted symbols differ from the calibrated frame")
    checks["source_shares_bit_identical_to_frame"] = True
    return {"selections": selections, "signals": signals, "neural": neural, "prior": prior, "shares": shares,
            "summaries": summaries, "emitted": emitted, "checks": checks}


def predictor_frame(inputs: dict, flash: pd.DataFrame) -> pd.DataFrame:
    """Every predictor for every selection, under true context."""
    selections, neural, prior = inputs["selections"], inputs["neural"], inputs["prior"]
    rows = np.arange(len(neural))
    frame = pd.DataFrame({CLUSTER: selections[CLUSTER].to_numpy(), "study": selections["study"].to_numpy(),
                          "condition": selections["condition"].to_numpy()})
    for name in ("fused_top_p", "fused_entropy_bits", "neural_top_p", "neural_entropy_bits", "neural_support",
                 "disagreement", "prior_top_p", "prior_entropy_bits"):
        frame[name] = inputs["summaries"][name].to_numpy()
    frame["prior_support"] = np.maximum(prior, PROBABILITY_FLOOR)[rows, inputs["emitted"]]
    frame["n_sequences"] = flash["sequence_index"].map(lambda values: len(np.unique(values))).to_numpy(dtype=float)
    for name, values in share_variants(neural, prior, inputs["shares"]["fused"]).items():
        frame[name] = values
    if not np.array_equal(frame[NCF].to_numpy(), inputs["shares"]["prior_share"], equal_nan=True):
        raise RuntimeError("share_variants' KL prior share differs from source_shares")
    return frame


# ---------------------------------------------------------------- blocks


def _residual_cache(data: pd.DataFrame):
    cache: dict = {}
    groups = data[CLUSTER].to_numpy()

    def residuals(target: str, covariates: tuple[str, ...], rows: np.ndarray) -> np.ndarray:
        key = (target, covariates, rows.tobytes())
        if key not in cache:
            out = np.full(len(data), np.nan)
            out[rows] = cross_fitted_residuals(data[target].to_numpy(dtype=float)[rows],
                                               data[list(covariates)].to_numpy(dtype=float)[rows], groups[rows])
            cache[key] = out
        return cache[key]

    return residuals


def _finite_rows(data: pd.DataFrame, columns) -> np.ndarray:
    return np.flatnonzero(np.isfinite(data[list(columns)].to_numpy(dtype=float)).all(axis=1))


def distribution(data: pd.DataFrame, column: str = "delta") -> dict:
    values = data[column].to_numpy(dtype=float)
    boot = cluster_bootstrap(data[[CLUSTER, column]], lambda sample: participant_mean(sample, column),
                             n_replicates=N_BOOTSTRAP, seed=SEED)
    counts, _ = np.histogram(values, bins=HISTOGRAM_DELTA_EDGES)
    return {
        "mean_selection_weighted": float(values.mean()),
        "mean_participant_weighted": _interval(boot["_draws"], boot["estimate"]),
        "median": float(np.median(values)),
        "quartiles": [float(np.percentile(values, 25)), float(np.percentile(values, 75))],
        "n_positive_prior_dominant": int((values > 0).sum()),
        "n_negative_eeg_dominant": int((values < 0).sum()),
        "n_zero": int((values == 0).sum()),
        "share_positive": float((values > 0).mean()),
        "share_negative": float((values < 0).mean()),
        "share_zero": float((values == 0).mean()),
        "histogram": {"edges": HISTOGRAM_DELTA_EDGES.tolist(), "counts": counts.tolist(),
                      "note": "numpy.histogram bins; the last bin includes 1"},
    }


def rates_summary(data: pd.DataFrame, neural_column: str = "r_neural") -> dict:
    out = {}
    for column in ("r_prior", neural_column):
        values = data[column].to_numpy(dtype=float)
        out[column] = {"mean_selection_weighted": float(values.mean()),
                       "mean_participant_weighted": participant_mean(data, column),
                       "median": float(np.median(values)),
                       "share_zero": float((values == 0).mean()), "share_one": float((values == 1).mean())}
    return out


def component_spearman(data: pd.DataFrame) -> dict:
    """Point Spearman correlation of every predictor with R_P and with R_N separately (no intervals)."""
    return {name: {"r_prior": spearman(data[name], data["r_prior"]),
                   "r_neural": spearman(data[name], data["r_neural"])} for name in PREDICTORS}


def _with_intervals(point: dict, replicates: dict, key: str) -> dict:
    return _interval(replicates[key], point[key])


def marginal_block(point: dict, replicates: dict, predictors) -> dict:
    comparison = orientation_comparison({name: point[f"rho:{name}"] for name in predictors}, NCF, PREDICTOR_SIGN)
    out = {}
    for name in predictors:
        raw = replicates[f"rho:{name}"]
        sign = PREDICTOR_SIGN[name]
        entry = {**comparison[name],
                 "raw_rho_interval": _with_intervals(point, replicates, f"rho:{name}"),
                 "oriented_rho_interval": _interval(sign * raw, sign * point[f"rho:{name}"])}
        if name != NCF:
            entry["abs_rho_ncf_minus_abs_rho_interval"] = _with_intervals(point, replicates,
                                                                          f"abs_rho_ncf_minus:{name}")
        out[name] = entry
    return out


def auroc_block(point: dict, replicates: dict, predictors, positive: np.ndarray) -> dict:
    out = {"n_prior_dominant": int(positive.sum()), "n_not_prior_dominant": int((~positive).sum()),
           "by_predictor": {}}
    for name in predictors:
        entry = {"a_priori_sign": PREDICTOR_SIGN[name],
                 "oriented_auroc": _with_intervals(point, replicates, f"auroc:{name}")}
        if name != NCF:
            entry["auroc_distance_ncf_minus"] = _with_intervals(point, replicates, f"auroc_distance_ncf_minus:{name}")
        out["by_predictor"][name] = entry
    return out


def partial_entry(point: dict, replicates: dict, label: str, sign: int, rows: np.ndarray, data: pd.DataFrame,
                  covariates) -> dict:
    key = f"partial:{label}"
    return {
        "covariates": list(covariates),
        "n_selections": int(len(rows)),
        "n_participants": int(data[CLUSTER].iloc[rows].nunique()),
        "raw_rho": _with_intervals(point, replicates, key),
        "a_priori_sign": int(sign),
        "oriented_rho": float(sign * point[key]),
        "oriented_rho_interval": _interval(sign * replicates[key], sign * point[key]),
        "observed_sign": int(np.sign(point[key])),
        "abs_rho": float(abs(point[key])),
        "two_sided_p": bootstrap_p(replicates[key]),
    }


def figure_support(data: pd.DataFrame, outcome: str = "delta") -> dict:
    """Binned Delta against the prior share (for a hexbin-like panel) and Delta by prior-share quintile."""
    rows = _finite_rows(data, [NCF])
    share = data[NCF].to_numpy(dtype=float)[rows]
    delta = data[outcome].to_numpy(dtype=float)[rows]
    counts, _, _ = np.histogram2d(share, delta, bins=[HISTOGRAM_SHARE_EDGES, HISTOGRAM_DELTA_EDGES])
    edges = np.quantile(share, np.linspace(0.0, 1.0, N_QUINTILES + 1))
    bins = np.clip(np.searchsorted(edges, share, side="right") - 1, 0, N_QUINTILES - 1)
    groups = data[CLUSTER].to_numpy()[rows]
    quintiles = []
    for q in range(N_QUINTILES):
        mask = bins == q
        if not mask.any():  # tied quantile edges can leave a bin empty
            quintiles.append({"quintile": q + 1, "n_selections": 0})
            continue
        quintiles.append({"quintile": q + 1, "prior_share_low": float(share[mask].min()),
                          "prior_share_high": float(share[mask].max()), "n_selections": int(mask.sum()),
                          "n_participants": int(len(set(groups[mask]))), "mean_delta": float(delta[mask].mean())})
    return {"histogram2d": {"prior_share_edges": HISTOGRAM_SHARE_EDGES.tolist(),
                            "delta_edges": HISTOGRAM_DELTA_EDGES.tolist(),
                            "counts": counts.astype(int).tolist(),
                            "note": "numpy.histogram2d; rows are prior-share bins, columns Delta bins"},
            "by_prior_share_quintile": quintiles}


def _check_bootstrap_draws(replicates: dict, data: pd.DataFrame, residual_x: np.ndarray, residual_y: np.ndarray,
                           key: str) -> bool:
    frame = pd.DataFrame({CLUSTER: data[CLUSTER].to_numpy(), "x": residual_x, "y": residual_y})
    via = cluster_bootstrap(frame, lambda sample: spearman(sample["x"], sample["y"]), n_replicates=N_BOOTSTRAP,
                            seed=SEED)
    mine = replicates[key][np.isfinite(replicates[key])]
    agree = len(mine) == len(via["_draws"]) and bool(np.allclose(mine, via["_draws"], rtol=0, atol=1e-12))
    if not agree:
        raise RuntimeError("bootstrap replicates differ from run_stats.cluster_bootstrap")
    return agree


def primary_analysis(data: pd.DataFrame) -> tuple[dict, dict]:
    """Rank results, AUROC, Q1, conventional partials and share variants on the eligible selections."""
    residuals = _residual_cache(data)
    core = _finite_rows(data, (NCF,) + CONVENTIONAL)
    conventional = tuple(CONVENTIONAL)
    partials: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    covariates_of: dict[str, tuple[str, ...]] = {}
    rows_of: dict[str, np.ndarray] = {}
    _log("cross-fitted residuals: Q1 and share variants")
    for name in SHARE_VARIANTS:
        rows = _finite_rows(data, (name,) + conventional)
        partials[name] = (residuals(name, conventional, rows), residuals("delta", conventional, rows))
        covariates_of[name], rows_of[name] = conventional, rows
    _log("cross-fitted residuals: conventional partials")
    for name in CONVENTIONAL:
        others = tuple(c for c in CONVENTIONAL if c != name) + (NCF,)
        partials[name] = (residuals(name, others, core), residuals("delta", others, core))
        covariates_of[name], rows_of[name] = others, core
    statistics = RankStatistics(data, "delta", PREDICTORS, partials, conventional_partials=CONVENTIONAL)
    point = statistics(np.arange(len(data)))
    _log(f"bootstrap ({N_BOOTSTRAP} replicates)")
    started = time.time()
    replicates, draws, blocks = bootstrap_statistics(statistics, data[CLUSTER].to_numpy())
    seconds = time.time() - started
    agree = _check_bootstrap_draws(replicates, data, *partials[NCF], f"partial:{NCF}")

    q1 = partial_entry(point, replicates, NCF, PREDICTOR_SIGN[NCF], rows_of[NCF], data, conventional)
    q1["n_ncf_missing_excluded"] = int(len(data) - len(rows_of[NCF]))
    q1["statistic"] = "cross-fitted partial Spearman of the prior share (1 - NCF) with Delta given the conventional set"
    _log(f"refit check ({REFIT_REPLICATES} replicates, {WORKERS} workers)")
    q1["refit_check"] = refit_check(
        data[NCF].to_numpy(dtype=float), data["delta"].to_numpy(dtype=float),
        data[list(conventional)].to_numpy(dtype=float), data[CLUSTER].to_numpy(), draws, blocks,
        replicates[f"partial:{NCF}"], point[f"partial:{NCF}"])
    q1["holm_input"] = holm_input(q1["refit_check"])

    partial_conventional = {}
    for name in CONVENTIONAL:
        entry = partial_entry(point, replicates, name, PREDICTOR_SIGN[name], rows_of[name], data, covariates_of[name])
        entry["abs_partial_ncf_minus_abs_partial"] = _with_intervals(point, replicates, f"abs_partial_ncf_minus:{name}")
        partial_conventional[name] = entry
    variants = {}
    for name in SHARE_VARIANTS:
        entry = partial_entry(point, replicates, name, PREDICTOR_SIGN[name], rows_of[name], data, covariates_of[name])
        entry["n_missing_excluded"] = int(len(data) - len(rows_of[name]))
        variants[name] = entry
    blocks_out = {
        "spearman_with_delta": marginal_block(point, replicates, PREDICTORS),
        "auroc_prior_dominant": auroc_block(point, replicates, PREDICTORS, data["delta"].to_numpy() > 0),
        "q1": q1,
        "partial_conventional": partial_conventional,
        "divergence_variants": variants,
    }
    meta = {"bootstrap_seconds": round(seconds, 1), "bootstrap_matches_run_stats_cluster_bootstrap": agree}
    return blocks_out, meta


def sensitivity_analysis(decoder: str, data: pd.DataFrame, evidence: list, counts: list, prior: np.ndarray,
                         emitted: np.ndarray, temperatures: dict) -> dict:
    """The EEG intervention as a within-selection flash-sequence bootstrap; the rest as in the primary analysis."""
    rng = np.random.default_rng(SEED)
    n_sequences = np.array([len(e) for e in evidence])
    usable = n_sequences > 1
    rates = np.full(len(data), np.nan)
    identity = np.full(len(data), -1, dtype=np.int64)
    groups = data[CLUSTER].to_numpy()
    for i in np.flatnonzero(usable):
        by_bin = temperatures["by_fold"][int(temperatures["fold_of"][str(groups[i])])]
        rates[i], identity[i] = sequence_bootstrap_rate(evidence[i], counts[i], prior[i], int(emitted[i]), by_bin,
                                                        rng=rng)
    subset = data.loc[usable].reset_index(drop=True).copy()
    subset["r_neural_bootstrap"] = rates[usable]
    subset["delta_bootstrap"] = subset["r_prior"] - subset["r_neural_bootstrap"]
    residuals = _residual_cache(subset)
    rows = _finite_rows(subset, (NCF,) + CONVENTIONAL)
    conventional = tuple(CONVENTIONAL)
    partials = {NCF: (residuals(NCF, conventional, rows), residuals("delta_bootstrap", conventional, rows))}
    statistics = RankStatistics(subset, "delta_bootstrap", (NCF,) + CONVENTIONAL, partials)
    point = statistics(np.arange(len(subset)))
    _log(f"sensitivity bootstrap ({N_BOOTSTRAP} replicates)")
    replicates, _, _ = bootstrap_statistics(statistics, subset[CLUSTER].to_numpy())
    q1 = partial_entry(point, replicates, NCF, PREDICTOR_SIGN[NCF], rows, subset, conventional)
    mismatch = identity[usable] != emitted[usable]
    return {
        "counts": {"n_selections": int(len(subset)), "n_participants": int(subset[CLUSTER].nunique()),
                   "n_single_sequence_excluded": int((~usable).sum()),
                   "n_draws": N_SEQUENCE_DRAWS,
                   "n_unresampled_differs_from_emission": int(mismatch.sum()),
                   "unresampled_differs_note": "the unresampled posterior at its per-bin temperature, fused with the "
                                               "selection's prior, against the emission of the main frame (per-selection "
                                               "held-out temperature)"},
        "delta": distribution(subset, "delta_bootstrap"),
        "rates": rates_summary(subset, "r_neural_bootstrap"),
        "spearman_delta_vs_delta_bootstrap": spearman(subset["delta"], subset["delta_bootstrap"]),
        "spearman_r_neural_vs_r_neural_bootstrap": spearman(subset["r_neural"], subset["r_neural_bootstrap"]),
        "spearman_with_delta": marginal_block(point, replicates, (NCF,) + CONVENTIONAL),
        "auroc_prior_dominant": auroc_block(point, replicates, (NCF,) + CONVENTIONAL,
                                            subset["delta_bootstrap"].to_numpy() > 0),
        "q1": q1,
        "temperatures": {"source": f"dynamic_stopping_digest.calibration.{decoder}",
                         "stored_full_path_vs_stored_posterior_max_abs_difference":
                             temperatures["full_path_vs_stored_posterior_max_abs_difference"]},
    }


def decoder_block(decoder: str, priors: pd.DataFrame, draws: pd.DataFrame, prior_matrix: np.ndarray,
                  lookup: dict[str, int], positions: np.ndarray, candidates: list[np.ndarray]) -> dict:
    started = time.time()
    inputs = calibrated_inputs(decoder, priors, draws, prior_matrix, lookup)
    selections, signals = inputs["selections"], inputs["signals"]
    neural, prior, emitted = inputs["neural"], inputs["prior"], inputs["emitted"]
    flash = _flash_table(decoder, selections)
    frame = predictor_frame(inputs, flash)

    _log(f"{decoder}: interventions ({len(positions)} selections)")
    contexts = nc.draw_context_matrix(draws, positions, selections["context_prefix"].to_numpy()[positions])
    index = np.vectorize(lookup.__getitem__)(contexts)
    t_lm = signals["t_lm_used"].to_numpy(dtype=float)[positions]
    permuted = tempered_permuted_priors(prior_matrix, index, t_lm)
    rates = intervention_rates(neural[positions], prior[positions], list(permuted),
                               [neural[c] for c in candidates], rng=np.random.default_rng(SEED))
    if len(rates) != len(positions) or rates.attrs["exclusions"]["n_eligible"] != len(positions):
        raise RuntimeError(f"{decoder}: an eligible selection lost its intervention")
    expected_prior = nc.flip_share(nc.counterfactual_flips(neural[positions], emitted[positions], t_lm, prior_matrix,
                                                           index))
    prior_rates_equal = bool(np.array_equal(rates["r_prior"].to_numpy(), expected_prior))
    if not prior_rates_equal or not np.array_equal(rates["emitted"].to_numpy(), emitted[positions]):
        raise RuntimeError(f"{decoder}: R_P differs from ncf_counterfactual.counterfactual_flips")
    data = frame.iloc[positions].reset_index(drop=True)
    for column in ("r_prior", "r_neural", "delta"):
        data[column] = rates[column].to_numpy()
    for column in CONVENTIONAL:
        if not np.isfinite(data[column].to_numpy(dtype=float)).all():
            raise RuntimeError(f"{decoder}: conventional predictor {column} has missing values")

    blocks, meta = primary_analysis(data)

    _log(f"{decoder}: flash-sequence bootstrap sensitivity")
    evidence, counts = _sequence_records(decoder, flash, positions)
    stored_raw = _stack(selections["p_neural"])[positions]
    rebuilt = posterior_from_evidence(np.stack([e.sum(axis=0) for e in evidence]))
    rebuild_gap = float(np.abs(rebuilt - stored_raw).max())
    if rebuild_gap > 1e-9:
        raise RuntimeError(f"{decoder}: sequence evidence does not rebuild the stored posterior ({rebuild_gap})")
    temperatures = stopping_temperatures(decoder)
    sensitivity = sensitivity_analysis(decoder, data, evidence, counts, prior[positions], emitted[positions],
                                       temperatures)
    sensitivity["sequence_evidence_vs_stored_posterior_max_abs_difference"] = rebuild_gap

    ncf_missing_all = int(np.isnan(frame[NCF].to_numpy(dtype=float)).sum())
    counts_block = {
        "n_selections": int(len(data)),
        "n_participants": int(data[CLUSTER].nunique()),
        "n_conditions": int(data[["study", "condition"]].drop_duplicates().shape[0]),
        "n_prior_draws": int(rates["n_prior_draws"].iat[0]),
        "n_neural_draws": int(rates["n_neural_draws"].iat[0]),
        "n_ncf_missing_in_sample": int(np.isnan(data[NCF].to_numpy(dtype=float)).sum()),
        "n_ncf_missing_full_frame": ncf_missing_all,
        "n_missing_by_share_variant": {name: int(np.isnan(data[name].to_numpy(dtype=float)).sum())
                                       for name in SHARE_VARIANTS},
        "n_sequences_distribution": {str(int(k)): int(v) for k, v in
                                     data["n_sequences"].value_counts().sort_index().items()},
        "by_cell": {f"{s}/{c}": int(n) for (s, c), n in data.groupby(["study", "condition"]).size().items()},
    }
    checks = {**inputs["checks"], **meta, "prior_rates_equal_ncf_counterfactual_flips": prior_rates_equal,
              "emitted_equal_calibrated_frame": True}
    out = {
        "decoder": decoder,
        "counts": counts_block,
        "delta": distribution(data),
        "rates": rates_summary(data),
        "spearman_with_components": component_spearman(data),
        **blocks,
        "bootstrap_sensitivity": sensitivity,
        "figure_support": figure_support(data),
        "checks": checks,
        "seconds": round(time.time() - started, 1),
    }
    _log(f"{decoder}: done in {out['seconds']:.0f} s")
    return out


def main() -> None:
    started = time.time()
    headline = json.loads(VALIDITY_DIGEST.read_text())["headline_decoder"]
    if headline != HEADLINE:
        raise RuntimeError(f"decoder_validity_digest names {headline} as headline, expected {HEADLINE}")
    # Provenance is read before the analysis, so it describes the code and inputs that ran.
    inputs = ["selections.parquet", f"selections_{HEADLINE}.parquet", "priors.parquet", DRAWS.name] + \
             [f"flash_{decoder}.parquet" for decoder in DECODERS]
    provenance = {
        "code_sha": code_sha(),
        "code_files_sha256": {name: sha256_file(PROJECT / name) for name in CODE_FILES},
        "inputs_sha256": {name: sha256_file(INTERMEDIATE / name) for name in inputs},
        "stored_digests_sha256": {path.name: sha256_file(path) for path in
                                  (MEASURE_DIGEST, LADDER_DIGEST, STATS_DIGEST, STOPPING_DIGEST, VALIDITY_DIGEST)},
    }
    priors = pd.read_parquet(INTERMEDIATE / "priors.parquet")
    draws = pd.read_parquet(DRAWS)
    prior_matrix, lookup = nc._prior_matrix(priors)
    baseline = _load_selections("logistic")
    positions, candidates, eligibility = eligible_selections(baseline, draws["selection_row_id"].unique())
    _log(f"eligible static selections: {eligibility}")
    blocks = {decoder: decoder_block(decoder, priors, draws, prior_matrix, lookup, positions, candidates)
              for decoder in DECODERS}

    import scipy
    import sklearn

    digest = {
        "description": "Dual-source intervention: EEG replaced by another selection's of the same participant and "
                       "condition, context replaced by a stored permuted context; Delta = R_P - R_N as an independent "
                       "target for the prior share, with the cross-fitted partial Spearman of NCF given the "
                       "conventional summaries (Q1)",
        "code_sha": provenance["code_sha"],
        "code_files_sha256": provenance["code_files_sha256"],
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                        "scipy": scipy.__version__, "scikit_learn": sklearn.__version__,
                        "machine": platform.machine(),
                        "threads": {name: os.environ.get(name) for name in THREAD_VARIABLES}, "workers": WORKERS},
        "inputs_sha256": provenance["inputs_sha256"],
        "stored_digests_sha256": provenance["stored_digests_sha256"],
        "basis": f"reference prior {PRIMARY_PRIOR}, held-out per-source calibration (participant-grouped 5 folds, "
                 "seed 0), beta 1; static selections",
        "decoders": list(DECODERS),
        "headline_decoder": HEADLINE,
        "definitions": DEFINITIONS,
        "conventional_set": list(CONVENTIONAL),
        "share_variants": list(SHARE_VARIANTS),
        "predictor_orientation": PREDICTOR_SIGN,
        "eligibility": eligibility,
        "by_decoder": blocks,
    }
    digest["seconds"] = round(time.time() - started, 1)
    DIGEST.parent.mkdir(parents=True, exist_ok=True)
    DIGEST.write_text(json.dumps(_clean(digest), indent=2, allow_nan=False) + "\n")
    _log(f"wrote {DIGEST} in {digest['seconds']} s")


if __name__ == "__main__":
    main()
