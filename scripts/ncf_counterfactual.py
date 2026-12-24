"""Does NCF predict which unchanged decisions a different context would change?

NCF is meant to measure the prior's part in a decision even when the decision did not flip, where
disagreement is 0 by construction. This analysis takes the selections whose fused argmax equals the
neural argmax under their true context (non-reversals), swaps in the reference prior for a context
drawn from the same stratum (the 200 stored stratified draws of Table S29), and counts the share of
draws in which the emitted symbol changes. It then asks how well prior_share (1 - NCF) and neural
confidence measures, all read under the true context, rank selections by that flip share.

Frames are measure_comparison's: the logistic decoder and the headline decoder of
decoder_validity_digest.json (swlda8), the reference prior Qwen/Qwen2.5-32B, held-out per-source
temperatures (participant-grouped 5 folds, seed 0) and fusion at beta 1. Each swapped prior gets
the same held-out prior temperature as the selection's true-context prior.

Intervals: participant-cluster bootstrap with run_stats.cluster_bootstrap's draws (2,000 replicates,
seed 20260726). Every statistic is computed on the same replicates, so differences are paired.

Writes output/ncf_counterfactual_digest.json.

Usage: python scripts/ncf_counterfactual.py
"""

from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "scripts"))

from authorship.attribution import PROBABILITY_FLOOR  # noqa: E402
from authorship.measures import fuse_rows, prior_share_variants, replicate_draws  # noqa: E402
from decoder_validity import _clean  # noqa: E402
from authorship.provenance import code_provenance, sha256_file  # noqa: E402
from measure_comparison import (  # noqa: E402
    KEY_COLUMNS,
    VALIDITY_DIGEST,
    _calibrated_signal_frame,
    _load_selections,
    _stack,
    reference_frame,
)
from run_stats import (  # noqa: E402
    CLUSTER,
    INTERMEDIATE,
    N_BOOTSTRAP,
    OUTPUT,
    PRIMARY_PRIOR,
    SEED,
    calibrated_attribution_frame,
    cluster_bootstrap,
    full_prior_frame,
    participant_mean,
    permutable_selections,
)

DIGEST = OUTPUT / "ncf_counterfactual_digest.json"
DRAWS = INTERMEDIATE / "permuted_context_selections_stratified.parquet"
MEASURE_DIGEST = PROJECT / "results" / "digests" / "measure_comparison_digest.json"
LADDER_DIGEST = PROJECT / "results" / "digests" / "decoder_ladder_digest.json"
STATS_DIGEST = PROJECT / "results" / "digests" / "stats_digest.json"

# Higher oriented value = more dependent on the prior.
PREDICTOR_SIGN = {"prior_share": 1, "neural_top_p": -1, "neural_entropy_bits": 1, "neural_margin": -1}
ANY_FLIP = "auroc_any_flip"
HALF_FLIP = "auroc_flip_share_at_least_half"
KINDS = ("rho", ANY_FLIP, HALF_FLIP)
CHECK_TOLERANCE = 1e-12

DEFINITIONS_VERBATIM = """Definition
- Frames: the same calibrated frames as measure_comparison (logistic decoder and SWLDA 8 channels), reference prior Qwen/Qwen2.5-32B, calibrated fusion at beta = 1, held-out per-source temperatures.
- Selections: the permutable selections of the stored stratified draws (`output/intermediate/permuted_context_selections_stratified.parquet`, 200 draws, seeds 0-199, the same draws as Table S29; the permutable rows are 2,710 for logistic). Restrict to non-reversals: fused argmax equals neural argmax under true context. Ties break to the lowest index, as in `authorship.attribution`.
- Counterfactual: for each draw, replace the selection's p_lm with the prior for the permuted context_prefix, taken from `priors.parquet`. Apply the selection's own held-out prior temperature (the same `t_lm` as for its true context), fuse at beta = 1, and check whether the fused argmax differs from the true-context emission. The flip share is the fraction of the 200 draws with a different argmax.
- Predictors, all measured under true context: prior_share (= 1 - NCF), neural_top_p, neural_entropy_bits, neural_margin. Disagreement is 0 for every selection in this set; state that.
- Primary analysis: Spearman rho of each predictor with flip share, oriented so that higher means more dependent. Use a participant-cluster bootstrap with `run_stats.cluster_bootstrap` draws, 2,000 replicates, seed 20260726, with relabelled duplicates. Report paired differences of prior_share's rho minus each other predictor's rho, computed on the same replicate.
- Secondary analysis: AUROC for "any flip" (flip share > 0) and for "flip share >= 0.5", with the same paired bootstrap differences. Also report the counts: n selections, n participants, how many flipped in any draw, and how many in at least half.
- Sanity checks:
  - The true-context prior share mean over these rows must reproduce what `measure_comparison_digest` implies, or reproduce `revision_digest` / `decoder_ladder_digest` permutation-control values where comparable, exactly.
  - A permuted draw whose context equals the true context should not exist. Assert this."""


def _log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


# ---------------------------------------------------------------- pure pieces


def counterfactual_flips(neural, emitted, t_lm, prior_matrix, context_index) -> np.ndarray:
    """(rows, draws) bool: whether fusing with the swapped prior changes the emitted symbol.

    Row r in draw d uses prior_matrix[context_index[r, d]] raised to 1 / t_lm[r] and renormalized
    (calibration.apply_temperature), fused with neural[r] at beta 1 (attribution.fuse, ties to the
    lowest index).
    """
    neural = np.asarray(neural, dtype=float)
    emitted = np.asarray(emitted, dtype=np.int64)
    exponent = 1.0 / np.asarray(t_lm, dtype=float)[:, None]
    priors = np.asarray(prior_matrix, dtype=float)
    index = np.asarray(context_index, dtype=np.int64)
    if not (len(neural) == len(emitted) == len(exponent) == len(index)):
        raise ValueError("neural, emitted, t_lm and context_index must have one row per selection")
    flips = np.zeros(index.shape, dtype=bool)
    for draw in range(index.shape[1]):
        scaled = np.power(np.maximum(priors[index[:, draw]], PROBABILITY_FLOOR), exponent)
        swapped = scaled / scaled.sum(axis=1, keepdims=True)
        flips[:, draw] = fuse_rows(neural, swapped, 1.0).argmax(axis=1) != emitted
    return flips


def flip_share(flips: np.ndarray) -> np.ndarray:
    return np.asarray(flips, dtype=float).mean(axis=1)


def draw_context_matrix(draws: pd.DataFrame, row_ids: np.ndarray, true_prefixes: np.ndarray) -> np.ndarray:
    """(rows, draws) permuted context prefixes, rows in row_ids order and draws by permutation_index.

    Raises AssertionError when any permuted context equals the row's own true context.
    """
    wide = draws.pivot(index="selection_row_id", columns="permutation_index", values="permuted_context_prefix")
    wide = wide.sort_index(axis=1)
    missing = set(np.asarray(row_ids).tolist()) - set(wide.index.tolist())
    if missing:
        raise ValueError(f"{len(missing)} selections have no permutation draws")
    matrix = wide.loc[np.asarray(row_ids)].to_numpy(dtype=object)
    if pd.isna(matrix).any():
        raise ValueError("a selection is missing from at least one draw")
    same = matrix == np.asarray(true_prefixes, dtype=object)[:, None]
    assert not same.any(), f"{int(same.sum())} permuted contexts equal the true context"
    return matrix


def non_reversal_mask(signals: pd.DataFrame) -> np.ndarray:
    """Fused argmax equals neural argmax (signal_table's disagreement == 0; ties to the lowest index)."""
    return signals["disagreement"].to_numpy() == 0


def oriented_predictors(signals: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({name: sign * signals[name].to_numpy(dtype=float) for name, sign in PREDICTOR_SIGN.items()})


def _auroc(outcome: np.ndarray, score: np.ndarray) -> float:
    return float(roc_auc_score(outcome, score)) if np.unique(outcome).size == 2 else float("nan")


def dependence_statistics(oriented: pd.DataFrame, shares: np.ndarray) -> dict[str, float]:
    """Spearman rho with flip share and AUROC for any flip / flip share >= 0.5, plus prior_share-minus-X."""
    shares = np.asarray(shares, dtype=float)
    any_flip = (shares > 0).astype(int)
    half_flip = (shares >= 0.5).astype(int)
    out: dict[str, float] = {}
    for name in PREDICTOR_SIGN:
        values = oriented[name].to_numpy(dtype=float)
        out[f"rho:{name}"] = float(spearmanr(values, shares).correlation)
        out[f"{ANY_FLIP}:{name}"] = _auroc(any_flip, values)
        out[f"{HALF_FLIP}:{name}"] = _auroc(half_flip, values)
    for name in PREDICTOR_SIGN:
        if name == "prior_share":
            continue
        for kind in KINDS:
            out[f"{kind}:prior_share_minus_{name}"] = out[f"{kind}:prior_share"] - out[f"{kind}:{name}"]
    return out


def bootstrap_dependence(oriented: pd.DataFrame, shares: np.ndarray, clusters: np.ndarray,
                         n_replicates: int = N_BOOTSTRAP, seed: int = SEED) -> dict[str, np.ndarray]:
    """dependence_statistics on every replicate of run_stats.cluster_bootstrap's participant draws.

    Relabelling repeated draws (as cluster_bootstrap does) changes nothing here: every statistic
    pools selections and none groups by participant.
    """
    clusters = np.asarray(clusters)
    names, draws = replicate_draws(clusters, n_replicates, seed)
    position = {name: index for index, name in enumerate(names)}
    codes = np.array([position[name] for name in clusters])
    blocks = [np.flatnonzero(codes == index) for index in range(len(names))]
    shares = np.asarray(shares, dtype=float)
    collected: dict[str, list[float]] = {}
    for drawn in draws:
        rows = np.concatenate([blocks[c] for c in drawn])
        stats = dependence_statistics(oriented.iloc[rows].reset_index(drop=True), shares[rows])
        for key, value in stats.items():
            collected.setdefault(key, []).append(value)
    return {key: np.asarray(values) for key, values in collected.items()}


def interval(draws: np.ndarray, point: float) -> dict[str, float]:
    finite = np.asarray(draws, dtype=float)
    finite = finite[np.isfinite(finite)]
    return {"estimate": float(point),
            "ci_low": float(np.percentile(finite, 2.5)) if len(finite) else float("nan"),
            "ci_high": float(np.percentile(finite, 97.5)) if len(finite) else float("nan"),
            "bootstrap_replicates": int(len(finite))}


# ---------------------------------------------------------------- frames and checks


def _prior_matrix(priors: pd.DataFrame) -> tuple[np.ndarray, dict[str, int]]:
    block = priors[priors["prior_model"] == PRIMARY_PRIOR]
    lookup = {prefix: index for index, prefix in enumerate(block["context_prefix"])}
    if len(lookup) != len(block):
        raise ValueError("the reference prior has duplicate contexts")
    return np.stack(block["p_lm"].map(np.asarray).to_numpy()), lookup


def true_context_frame(selections: pd.DataFrame, priors: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """measure_comparison's calibrated frame, keeping each row's held-out temperatures and row id."""
    frame = full_prior_frame(selections, priors, PRIMARY_PRIOR, extra_columns=tuple(KEY_COLUMNS))
    calibrated = calibrated_attribution_frame(frame, group_column=CLUSTER, n_folds=5, seed=0)
    signals = _calibrated_signal_frame(calibrated)
    reference, _ = reference_frame(selections, priors)
    if not signals.equals(reference):
        raise RuntimeError("the calibrated frame differs from measure_comparison.reference_frame")
    signals["selection_row_id"] = np.arange(len(signals))
    signals["t_lm_used"] = calibrated["t_lm_used"].to_numpy()
    signals["context_prefix"] = selections["context_prefix"].to_numpy()
    neural = _stack(calibrated["p_neural_calibrated"])
    prior = _stack(calibrated["p_lm_calibrated"])
    signals["emitted"] = fuse_rows(neural, prior, 1.0).argmax(axis=1)
    return signals, calibrated


def frame_checks(decoder: str, signals: pd.DataFrame, calibrated: pd.DataFrame) -> dict[str, object]:
    """Full-frame values the stored digests imply; raises when one is not reproduced exactly."""
    measure = json.loads(MEASURE_DIGEST.read_text())
    if decoder == "logistic":
        stored_share = measure["checks"]["reference_prior_share_participant_mean"]
        stored_reversals = measure["non_reversal_share"]["n_reversals"]
    else:
        stored_share = next(row["mean_prior_share"] for row in measure["system_copy_spelling"]
                            if row["decoder"] == decoder and row["prior_model"] == PRIMARY_PRIOR
                            and row["beta"] == 1.0)
        stored_reversals = measure["headline_block"]["non_reversal_share"]["n_reversals"]
    share = participant_mean(signals, "prior_share")
    reversals = int(signals["disagreement"].sum())
    checks = {
        "full_frame_prior_share_participant_mean": share,
        "measure_comparison_digest_value": stored_share,
        "abs_difference": abs(share - stored_share),
        "n_reversals": reversals,
        "measure_comparison_digest_n_reversals": stored_reversals,
    }
    if decoder == "logistic":
        stored_folds = json.loads(STATS_DIGEST.read_text())["calibrated_primary_analysis"]["fold_temperatures"]
        folds = calibrated.attrs.get("fold_temperatures", [])
        checks["fold_temperatures_equal_stats_digest"] = bool(
            [(f["t_neural"], f["t_lm"], f["n_held_out"]) for f in folds]
            == [(f["t_neural"], f["t_lm"], f["n_held_out"]) for f in stored_folds])
        if not checks["fold_temperatures_equal_stats_digest"]:
            raise RuntimeError(f"{decoder}: fold temperatures differ from stats_digest.json")
    if share != stored_share or reversals != stored_reversals:
        raise RuntimeError(f"{decoder}: calibrated frame does not reproduce measure_comparison_digest {checks}")
    return checks


def table_s29_checks(decoder: str, selections: pd.DataFrame, priors: pd.DataFrame, draws: pd.DataFrame,
                     prior_matrix: np.ndarray, lookup: dict[str, int]) -> dict[str, object]:
    """Reproduce the calibrated permutation control (decoder_ladder_digest, stratum "full").

    Uses that control's own temperatures (fitted on the permutable subset) and this module's swap
    machinery: real-context means and the permuted phantom-agreement null mean must match exactly,
    the permuted NCF null mean (vectorized KL instead of attribution_row) within 1e-12.
    """
    stored = json.loads(LADDER_DIGEST.read_text())["by_decoder"][decoder]["permutation_control"]["strata"]["full"]
    subset = permutable_selections(selections, keep_row_id=True)
    raw = full_prior_frame(subset, priors, PRIMARY_PRIOR, extra_columns=("selection_row_id",))
    calibrated = calibrated_attribution_frame(raw, group_column=CLUSTER, n_folds=5, seed=0)
    real_ncf = float(np.nanmean(calibrated["ncf"]))
    real_phantom = float(np.mean(calibrated["phantom_agreement"]))
    neural = _stack(calibrated["p_neural_calibrated"])
    targets = calibrated["target_index"].to_numpy(dtype=int)
    neural_correct = np.maximum(neural, PROBABILITY_FLOOR).argmax(axis=1) == targets
    row_ids = calibrated["selection_row_id"].to_numpy()
    contexts = draw_context_matrix(draws, row_ids, subset["context_prefix"].to_numpy())
    index = np.vectorize(lookup.__getitem__)(contexts)
    exponent = 1.0 / calibrated["t_lm_used"].to_numpy(dtype=float)[:, None]
    ncf_by_draw, phantom_by_draw = [], []
    for draw in range(index.shape[1]):
        scaled = np.power(np.maximum(prior_matrix[index[:, draw]], PROBABILITY_FLOOR), exponent)
        swapped = scaled / scaled.sum(axis=1, keepdims=True)
        fused = fuse_rows(neural, swapped, 1.0)
        fused_correct = fused.argmax(axis=1) == targets
        phantom_by_draw.append(float(np.mean((fused_correct & ~neural_correct).tolist())))
        ncf_by_draw.append(float(np.nanmean(1.0 - prior_share_variants(fused, neural, swapped, "kl"))))
    null_ncf = float(np.mean(ncf_by_draw))
    null_phantom = float(np.mean(phantom_by_draw))
    reference = stored["permuted_context_null"]
    checks = {
        "source": f"decoder_ladder_digest.by_decoder.{decoder}.permutation_control.strata.full",
        "n_permutable": int(len(calibrated)),
        "real_ncf_mean": real_ncf, "stored_real_ncf_mean": stored["real_context"]["ncf_mean"],
        "real_phantom_mean": real_phantom, "stored_real_phantom_mean": stored["real_context"]["phantom_agreement_mean"],
        "null_phantom_mean": null_phantom, "stored_null_phantom_mean": reference["phantom_agreement_null_mean"],
        "null_ncf_mean": null_ncf, "stored_null_ncf_mean": reference["ncf_null_mean"],
        "null_ncf_abs_difference": abs(null_ncf - reference["ncf_null_mean"]),
        "exact": "real means and null phantom mean equal bitwise; null NCF mean within 1e-12",
    }
    exact = (real_ncf == checks["stored_real_ncf_mean"] and real_phantom == checks["stored_real_phantom_mean"]
             and null_phantom == checks["stored_null_phantom_mean"] and len(calibrated) == stored["n_selections_permutable"])
    if not exact or checks["null_ncf_abs_difference"] > CHECK_TOLERANCE:
        raise RuntimeError(f"{decoder}: permutation control not reproduced {checks}")
    return checks


# ---------------------------------------------------------------- main


def decoder_block(decoder: str, priors: pd.DataFrame, draws: pd.DataFrame, prior_matrix: np.ndarray,
                  lookup: dict[str, int], n_replicates: int) -> dict[str, object]:
    selections = _load_selections(decoder)
    _log(f"{decoder}: calibrated frame")
    signals, calibrated = true_context_frame(selections, priors)
    checks = {"measure_comparison_frame": frame_checks(decoder, signals, calibrated)}
    _log(f"{decoder}: permutation-control reproduction")
    checks["table_s29_permutation_control"] = table_s29_checks(decoder, selections, priors, draws, prior_matrix, lookup)

    permutable_ids = np.sort(draws["selection_row_id"].unique())
    permutable = signals.iloc[permutable_ids].reset_index(drop=True)
    keep = non_reversal_mask(permutable)
    rows = permutable[keep].reset_index(drop=True)
    if (rows["disagreement"] != 0).any():
        raise RuntimeError("a non-reversal row has disagreement 1")
    contexts = draw_context_matrix(draws, rows["selection_row_id"].to_numpy(), rows["context_prefix"].to_numpy())
    index = np.vectorize(lookup.__getitem__)(contexts)
    neural = np.stack(calibrated["p_neural_calibrated"].map(np.asarray).to_numpy())[rows["selection_row_id"].to_numpy()]
    _log(f"{decoder}: counterfactual swaps ({len(rows)} selections x {index.shape[1]} draws)")
    flips = counterfactual_flips(neural, rows["emitted"].to_numpy(), rows["t_lm_used"].to_numpy(),
                                 prior_matrix, index)
    rows["flip_share"] = flip_share(flips)
    oriented = oriented_predictors(rows)
    point = dependence_statistics(oriented, rows["flip_share"].to_numpy())
    _log(f"{decoder}: bootstrap ({n_replicates} replicates)")
    started = time.time()
    replicates = bootstrap_dependence(oriented, rows["flip_share"].to_numpy(), rows[CLUSTER].to_numpy(),
                                      n_replicates=n_replicates, seed=SEED)
    seconds = time.time() - started

    # The draws are run_stats.cluster_bootstrap's own: one statistic recomputed through it must agree.
    via_run_stats = cluster_bootstrap(
        rows[[CLUSTER, "prior_share", "flip_share"]],
        lambda data: float(spearmanr(data["prior_share"], data["flip_share"]).correlation),
        n_replicates=n_replicates, seed=SEED)
    draws_agree = bool(np.allclose(replicates["rho:prior_share"][np.isfinite(replicates["rho:prior_share"])],
                                   via_run_stats["_draws"], rtol=0, atol=1e-12))
    if not draws_agree:
        raise RuntimeError("bootstrap replicates differ from run_stats.cluster_bootstrap")
    checks["bootstrap_matches_run_stats_cluster_bootstrap"] = draws_agree

    def section(kind: str) -> dict[str, object]:
        return {
            "by_predictor": {name: interval(replicates[f"{kind}:{name}"], point[f"{kind}:{name}"])
                             for name in PREDICTOR_SIGN},
            "prior_share_minus": {name: interval(replicates[f"{kind}:prior_share_minus_{name}"],
                                                 point[f"{kind}:prior_share_minus_{name}"])
                                  for name in PREDICTOR_SIGN if name != "prior_share"},
        }

    shares = rows["flip_share"].to_numpy()
    return {
        "decoder": decoder,
        "counts": {
            "n_permutable": int(len(permutable)),
            "n_reversals_excluded": int((~keep).sum()),
            "n_selections": int(len(rows)),
            "n_participants": int(rows[CLUSTER].nunique()),
            "n_draws": int(index.shape[1]),
            "n_flipped_in_any_draw": int((shares > 0).sum()),
            "n_flipped_in_at_least_half_of_draws": int((shares >= 0.5).sum()),
            "disagreement_in_set": "0 for every selection (the set is defined by fused argmax == neural argmax)",
        },
        "flip_share": {
            "mean_selection_weighted": float(shares.mean()),
            "mean_participant_weighted": participant_mean(rows, "flip_share"),
            "median": float(np.median(shares)),
            "quartiles": [float(np.percentile(shares, 25)), float(np.percentile(shares, 75))],
        },
        "true_context_prior_share_mean_in_set": {
            "selection_weighted": float(rows["prior_share"].mean()),
            "participant_weighted": participant_mean(rows, "prior_share"),
        },
        "primary_spearman_rho": section("rho"),
        "secondary_auroc_any_flip": section(ANY_FLIP),
        "secondary_auroc_flip_share_at_least_half": section(HALF_FLIP),
        "checks": checks,
        "bootstrap_seconds": round(seconds, 1),
    }


def main() -> None:
    started = time.time()
    headline = json.loads(VALIDITY_DIGEST.read_text())["headline_decoder"]
    priors = pd.read_parquet(INTERMEDIATE / "priors.parquet")
    draws = pd.read_parquet(DRAWS)
    prior_matrix, lookup = _prior_matrix(priors)
    blocks = {decoder: decoder_block(decoder, priors, draws, prior_matrix, lookup, N_BOOTSTRAP)
              for decoder in ("logistic", headline)}

    import scipy
    import sklearn

    inputs = ["selections.parquet", f"selections_{headline}.parquet", "priors.parquet", DRAWS.name]
    digest = {
        "description": "Counterfactual test of NCF on unchanged decisions: wrong-context prior swaps",
        **code_provenance(),
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                        "scipy": scipy.__version__, "scikit_learn": sklearn.__version__,
                        "machine": platform.machine()},
        "inputs_sha256": {name: sha256_file(INTERMEDIATE / name) for name in inputs},
        "stored_digests_sha256": {path.name: sha256_file(path) for path in (MEASURE_DIGEST, LADDER_DIGEST, STATS_DIGEST)},
        "definitions_verbatim": DEFINITIONS_VERBATIM,
        "implementation_notes": {
            "predictor_orientation": PREDICTOR_SIGN,
            "any_flip": "flip share > 0", "at_least_half": "flip share >= 0.5",
            "bootstrap": f"{N_BOOTSTRAP} replicates, seed {SEED}, participant draws of run_stats.cluster_bootstrap "
                         "(authorship.measures.replicate_draws, checked against cluster_bootstrap in each block); "
                         "statistics pool selections, so relabelling repeated draws changes none of them",
            "swap": "prior for the permuted context from priors.parquet (reference prior), raised to 1 / t_lm of the "
                    "selection's true-context held-out fold and renormalized, fused with the calibrated neural "
                    "posterior at beta 1; flip = fused argmax differs from the true-context emission",
        },
        "headline_decoder": headline,
        "logistic": blocks["logistic"],
        "headline_block": blocks[headline],
    }
    digest["seconds"] = round(time.time() - started, 1)
    DIGEST.parent.mkdir(parents=True, exist_ok=True)
    DIGEST.write_text(json.dumps(_clean(digest), indent=2, allow_nan=False) + "\n")
    _log(f"wrote {DIGEST} in {digest['seconds']} s")


if __name__ == "__main__":
    main()
