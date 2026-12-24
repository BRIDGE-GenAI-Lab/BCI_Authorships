"""Attribution outcomes under every decoder, with conditional rates.

The paper's attribution outcomes are recomputed with each decoder's neural posterior: logistic,
xDAWN-Riemannian, EEGNet, the equal-weight log-linear pool of those three, and the stepwise LDA
reconstruction of the source studies' online classifier on the 8 online channels (swlda8) and on the
16 shared channels (swlda16). Each of the 25 priors is fused with each decoder's posterior under the
calibrated equal-weight fusion (revision_analyses.load_calibrated_primary: held-out,
participant-grouped temperatures fitted on the full cohort), and every outcome is estimated in three
strata:

- full: every selection;
- static: static collection (StudyB CB, StudyF Static, StudyL CB/CBCol/RC; authorship.validity);
- online_ge_70: participants whose archived online accuracy (mean archive_correct over all their
  selections) is at least 70%, defined from the archive alone, without any reconstruction.

Per decoder and stratum the digest carries, for every prior, the outcome block (neural accuracy,
fused accuracy, accuracy gain, prior share, NCF, phantom agreement, prior capture, rescue rate and
capture rate; revision_analyses.outcome_block) plus neural override and the conditional-rate counts
(conditional_rates), all participant-weighted with participant-cluster bootstrap intervals
(run_stats.cluster_bootstrap, 2,000 replicates, seed 20260726). It also carries the 21-neural-LM
ladder summary (ladder_summary), the stratified context-permutation control of Table S29 for the
reference prior under each decoder's posterior (run_stats permutation functions over the stored 200
stratified draws, temperatures fitted once on the real permutable subset), the
participant-paired contrasts of every decoder minus logistic (revision_analyses.paired_decoder_frame),
participant-paired contrasts of the rescue and capture rates (paired_conditional_rate), the headline
decoder copied from the decoder-validity digest, the swlda8 channel fallback, and
anchors that compare this run to revision_digest.json and stats_digest.json.

Reported numbers come from the pinned environment with single-threaded BLAS
(OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=VECLIB_MAXIMUM_THREADS=MKL_NUM_THREADS=1); parallelism is
worker processes only, and the result does not depend on the number of workers.

Usage: python scripts/decoder_ladder.py [--workers 4] [--decoders a,b] [--priors a,b] [--output path]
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
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "scripts"))

from authorship.validity import bootstrap_statistics, collection_stratum  # noqa: E402
from build_permuted_context_prior import DEFAULT_STRATUM_COLUMNS, permute  # noqa: E402
from decoder_validity import selections_path  # noqa: E402
from authorship.provenance import code_provenance, sha256_file  # noqa: E402
from revision_analyses import (  # noqa: E402
    PAIRED_MEASURES,
    _rate_among,
    _selection_weighted_descriptives,
    load_calibrated_primary,
    outcome_block,
    paired_decoder_frame,
)
from run_stats import (  # noqa: E402
    CLUSTER,
    INTERMEDIATE,
    N_BOOTSTRAP,
    OUTPUT,
    PRIMARY_PRIOR,
    SEED,
    calibrated_attribution_frame,
    calibrated_stratified_permutation_frames,
    cluster_bootstrap,
    full_prior_frame,
    negative_control_attribution,
    participant_mean,
    permutable_selections,
    stratified_permutation_frames,
    strip,
)

DIGEST = OUTPUT / "decoder_ladder_digest.json"
DIGESTS = PROJECT / "results" / "digests"
VALIDITY_DIGEST = DIGESTS / "decoder_validity_digest.json"
REVISION_DIGEST = DIGESTS / "revision_digest.json"
STATS_DIGEST = DIGESTS / "stats_digest.json"
SWLDA8_SUMMARY = INTERMEDIATE / "swlda_summary_swlda8.json"
PERMUTATIONS = INTERMEDIATE / "permuted_context_selections_stratified.parquet"

BASE_DECODER = "logistic"
DECODERS = ("logistic", "xdawn_riemann", "eegnet", "pool", "swlda8", "swlda16")
STRATA = ("full", "static", "online_ge_70")
ONLINE_FLOOR = 0.70
KN_PRIOR = "ngram5_kn"
N_NEURAL_LANGUAGE_MODELS = 21
LADDER_MEASURES = ("prior_share", "phantom_agreement", "ncf", "prior_capture")
KEY_COLUMNS = ["relative_path", "trial_number"]
SHARED_COLUMNS = [CLUSTER, "study", "condition", "session_id", "archive_correct", "target_symbol", "context_prefix"]
OUTCOME_COLUMNS = ("ncf", "phantom_agreement", "prior_capture", "fused_correct", "neural_correct", "neural_override")
SLIM_COLUMNS = (CLUSTER, "session_id") + OUTCOME_COLUMNS
PAIR_COLUMNS = (CLUSTER, "relative_path", "trial_number", "ncf", "phantom_agreement", "prior_capture",
                "fused_correct", "neural_correct")
BLAS_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS")
ANCHOR_TOLERANCE = 1e-12
# Stored stratified draws: draw k was generated by build_permuted_context_prior.permute(seed=k)
# (the builder's --seed-start default 0); verify_permutation_draws regenerates every draw to confirm.
PERMUTATION_SEED_START = 0
PERMUTATION_STRATA = ["position_in_phrase", "study", "context_length_bucket"]
# Conditional rates: (outcome, neural_correct value that defines the denominator).
CONDITIONAL_RATES = {"rescue_rate": ("phantom_agreement", 0), "capture_rate": ("prior_capture", 1)}
STRATUM_DEFINITIONS = {
    "full": "every selection",
    "static": "static collection: StudyB CB, StudyF Static, StudyL CB/CBCol/RC",
    "online_ge_70": "participants whose archived online accuracy (mean archive_correct over all their "
                    "selections) is at least 0.70",
}


# ---------------------------------------------------------------- new measures


def neural_language_models(prior_names) -> list[str]:
    """The neural language models of the ladder: every prior except `uniform` and the n-grams."""
    return sorted(name for name in set(prior_names) if name != "uniform" and "ngram" not in name)


def _estimate(value) -> float:
    return float(value["estimate"]) if isinstance(value, dict) else float(value)


def ladder_summary(per_prior: dict[str, dict], measures: tuple[str, ...] = LADDER_MEASURES) -> dict:
    """Median and range of each measure across the neural language models.

    `per_prior` maps a prior name to its measures, each either a number or an interval block
    carrying "estimate". `uniform` and every n-gram prior are left out (neural_language_models).
    A measure missing for any neural language model raises: it is never dropped from the summary.
    """
    models = neural_language_models(per_prior)
    if not models:
        raise ValueError("no neural language model among the priors")
    out: dict[str, object] = {"n_models": len(models), "models": models}
    for measure in measures:
        lacking = [model for model in models if measure not in per_prior[model]]
        if lacking:
            raise KeyError(f"{measure} is missing for {lacking}")
        values = pd.Series({model: _estimate(per_prior[model][measure]) for model in models})
        if values.isna().any():
            raise ValueError(f"{measure} is missing for {values[values.isna()].index.tolist()}")
        out[measure] = {
            "median": float(np.median(values.to_numpy())),
            "min": float(values.min()),
            "max": float(values.max()),
            "min_model": str(values.idxmin()),
            "max_model": str(values.idxmax()),
        }
    return out


def _indicator(frame: pd.DataFrame, column: str) -> np.ndarray:
    values = frame[column]
    if values.isna().any():
        raise ValueError(f"{column} has missing values; missing is not zero")
    as_float = values.astype(float).to_numpy()
    if not np.isin(as_float, (0.0, 1.0)).all():
        raise ValueError(f"{column} must hold only 0/1 or booleans")
    return as_float.astype(int)


def _conditional_rate(frame: pd.DataFrame, outcome: str, neural_correct_value: int) -> dict:
    neural = _indicator(frame, "neural_correct")
    hit = _indicator(frame, outcome)
    in_denominator = neural == neural_correct_value
    denominator = int(in_denominator.sum())
    numerator = int(hit[in_denominator].sum())
    if denominator == 0:
        return {"participant_weighted": None, "selection_weighted": None, "numerator": numerator,
                "denominator": 0, "n_participants": 0}
    per_participant = (
        pd.DataFrame({CLUSTER: frame[CLUSTER].to_numpy()[in_denominator], outcome: hit[in_denominator]})
        .groupby(CLUSTER)[outcome].mean()
    )
    return {
        "participant_weighted": float(per_participant.mean()),
        "selection_weighted": numerator / denominator,
        "numerator": numerator,
        "denominator": denominator,
        "n_participants": int(len(per_participant)),
    }


def conditional_rates(frame) -> dict:
    """Rescue rate (phantom agreement per neural error) and capture rate (prior capture per
    neural-correct selection).

    The participant-weighted rate averages each participant's own rate over the participants who
    have at least one selection in its denominator (as revision_analyses._rate_among, whose
    bootstrap supplies the intervals in outcome_block); the selection-weighted rate is the pooled
    count ratio. A participant without any selection in the denominator has no rate: it is left
    out, never counted as zero, and a stratum without any gives None.
    """
    return {
        "rescue_rate": _conditional_rate(frame, "phantom_agreement", 0),
        "capture_rate": _conditional_rate(frame, "prior_capture", 1),
    }


def stratum_masks(selections: pd.DataFrame) -> dict[str, np.ndarray]:
    """Boolean row masks of the three strata, in STRATA order."""
    static = np.array([collection_stratum(s, c) == "static"
                       for s, c in zip(selections["study"], selections["condition"])], dtype=bool)
    online = pd.Series(_indicator(selections, "archive_correct"), index=selections.index)
    online_accuracy = online.groupby(selections[CLUSTER]).mean()
    keep = set(online_accuracy[online_accuracy >= ONLINE_FLOOR].index)
    return {
        "full": np.ones(len(selections), dtype=bool),
        "static": static,
        "online_ge_70": selections[CLUSTER].isin(keep).to_numpy(),
    }


# ---------------------------------------------------------------- computation per decoder


def decoder_selections(name: str, baseline: pd.DataFrame | None = None) -> pd.DataFrame:
    """One decoder's selection table, checked row by row against the logistic table."""
    table = pd.read_parquet(selections_path(name))
    if baseline is None:
        baseline = pd.read_parquet(selections_path(BASE_DECODER))
    columns = KEY_COLUMNS + SHARED_COLUMNS
    if len(table) != len(baseline) or not table[columns].reset_index(drop=True).equals(
            baseline[columns].reset_index(drop=True)):
        raise ValueError(f"selections for {name} are not row-aligned with the logistic table")
    if table["p_neural"].isna().any():
        raise ValueError(f"selections for {name} carry a missing posterior")
    return table


def decoder_outcomes(calibrated: pd.DataFrame) -> dict:
    """The outcome block of revision_analyses.py plus neural override and the conditional-rate counts.

    Only the columns the measures read are passed to the bootstrap: participant_mean depends on
    the cluster and the measure alone, so the values are those of the full frame, computed faster.
    """
    slim = calibrated[list(SLIM_COLUMNS)].reset_index(drop=True)
    block = outcome_block(slim)
    block["neural_override"] = strip(cluster_bootstrap(slim, lambda d: participant_mean(d, "neural_override")))
    block["conditional_rates"] = conditional_rates(slim)
    for rate in ("rescue_rate", "capture_rate"):
        counted = block["conditional_rates"][rate]["participant_weighted"]
        bootstrapped = block[rate]["estimate"]
        same = (counted is None and (bootstrapped is None or math.isnan(bootstrapped))) or (
            counted is not None and abs(counted - bootstrapped) <= ANCHOR_TOLERANCE)
        if not same:
            raise AssertionError(f"{rate}: conditional_rates {counted} differs from outcome_block {bootstrapped}")
    return block


_CACHE: dict[str, object] = {}


def _inputs(decoder: str):
    """Per-process cache of the priors table and of one decoder's selections and strata."""
    if "priors" not in _CACHE:
        _CACHE["priors"] = pd.read_parquet(INTERMEDIATE / "priors.parquet")
        _CACHE["baseline"] = pd.read_parquet(selections_path(BASE_DECODER))
    if decoder not in _CACHE:
        selections = decoder_selections(decoder, _CACHE["baseline"])
        _CACHE[decoder] = (selections, stratum_masks(_CACHE["baseline"]))
    selections, masks = _CACHE[decoder]
    return selections, _CACHE["priors"], masks


def prior_task(decoder: str, prior: str):
    """Calibrated fusion of one decoder with one prior, summarized in every stratum."""
    started = time.time()
    selections, priors, masks = _inputs(decoder)
    calibrated = load_calibrated_primary(selections, priors, prior)
    if not calibrated[KEY_COLUMNS].reset_index(drop=True).equals(selections[KEY_COLUMNS].reset_index(drop=True)):
        raise ValueError(f"{decoder} x {prior}: calibrated frame is not in selection order")
    result: dict[str, object] = {
        "prior": prior,
        "fold_temperatures": calibrated.attrs.get("fold_temperatures"),
        "strata": {},
    }
    for stratum, mask in masks.items():
        subset = calibrated[mask]
        block = decoder_outcomes(subset)
        block.update(_selection_weighted_descriptives(subset))
        result["strata"][stratum] = block
    pairs = calibrated[list(PAIR_COLUMNS)].reset_index(drop=True) if prior == PRIMARY_PRIOR else None
    return decoder, prior, result, pairs, time.time() - started


def _one_sided(null_proportion: float, n_permutations: int) -> dict:
    count = int(round(null_proportion * n_permutations))
    return {"n_null_draws_at_or_beyond": count, "p_value": (count + 1) / (n_permutations + 1)}


def permutation_task(decoder: str):
    """Table S29's calibrated context-permutation control for the reference prior, under this
    decoder's posterior: temperatures fitted once on the real permutable subset, applied to every
    permuted draw; real and permuted means over the same rows, in every stratum."""
    started = time.time()
    selections, priors, masks = _inputs(decoder)
    permutable_with_id = permutable_selections(selections, keep_row_id=True)
    raw = full_prior_frame(permutable_with_id, priors, PRIMARY_PRIOR, extra_columns=("selection_row_id",))
    calibrated = calibrated_attribution_frame(raw, group_column=CLUSTER, n_folds=5, seed=0)
    lookup = calibrated[["selection_row_id", "t_neural_used", "t_lm_used"]]
    frames = stratified_permutation_frames(selections, priors, PRIMARY_PRIOR)
    calibrated_frames = calibrated_stratified_permutation_frames(frames, lookup)
    n_permutations = len(frames)
    out: dict[str, object] = {
        "prior": PRIMARY_PRIOR,
        "n_permutations": n_permutations,
        "stratum_columns": PERMUTATION_STRATA,
        "fold_temperatures": calibrated.attrs.get("fold_temperatures"),
        "strata": {},
    }
    for stratum, mask in masks.items():
        ids = np.flatnonzero(mask)
        real = calibrated[calibrated["selection_row_id"].isin(ids)]
        stratum_frames = []
        for frame, calibrated_frame in zip(frames, calibrated_frames):
            if len(frame) != len(calibrated_frame):
                raise ValueError("a calibrated permutation frame lost rows")
            keep = frame["selection_row_id"].isin(ids).to_numpy()
            stratum_frames.append(calibrated_frame[keep].reset_index(drop=True))
            if len(stratum_frames[-1]) != len(real):
                raise ValueError("a permuted draw does not cover the real rows of its stratum")
        real_ncf = float(np.nanmean(real["ncf"]))
        real_phantom = float(np.mean(real["phantom_agreement"]))
        null = negative_control_attribution(stratum_frames, real_ncf=real_ncf, real_phantom_agreement=real_phantom)
        out["strata"][stratum] = {
            "n_selections_permutable": int(len(real)),
            "n_participants": int(real[CLUSTER].nunique()),
            "real_context": {"ncf_mean": real_ncf, "phantom_agreement_mean": real_phantom},
            "permuted_context_null": null,
            "one_sided_permutation_p": {
                "phantom_agreement_greater": _one_sided(null["phantom_agreement_p_value"], n_permutations),
                "ncf_lower": _one_sided(null["ncf_p_value_lower_tail"], n_permutations),
                "convention": "(number of permuted draws at or beyond the real value + 1) / "
                              "(permutations + 1); phantom agreement tested in the upper tail, "
                              "NCF in the lower tail",
            },
        }
    return decoder, out, time.time() - started


def verify_permutation_draws(baseline: pd.DataFrame, combined: pd.DataFrame | None = None) -> dict:
    """Regenerate every stored stratified draw from its seed and compare it with the stored table.

    Any draw that does not regenerate identically stops the run (SystemExit): the control must use
    exactly the draws Table S29 used.
    """
    if combined is None:
        combined = pd.read_parquet(PERMUTATIONS)
    base = baseline.reset_index(drop=True)
    n_draws = int(combined["permutation_index"].nunique())
    mismatched = []
    for index, draw in combined.groupby("permutation_index", sort=True):
        permuted = permute(base, seed=PERMUTATION_SEED_START + int(index), stratum_columns=DEFAULT_STRATUM_COLUMNS)
        permuted = permuted[permuted["permutable"]]
        same = (np.array_equal(permuted.index.to_numpy(), draw["selection_row_id"].to_numpy())
                and np.array_equal(permuted["permuted_context_prefix"].to_numpy(),
                                   draw["permuted_context_prefix"].to_numpy()))
        if not same:
            mismatched.append(int(index))
    if mismatched:
        raise SystemExit(f"stored permutation draws do not regenerate from their seeds: {mismatched}")
    return {
        "n_draws": n_draws,
        "seeds": f"{PERMUTATION_SEED_START + 0} to {PERMUTATION_SEED_START + n_draws - 1} "
                 "(draw k generated by build_permuted_context_prior.permute(seed=k), stratified)",
        "n_draws_regenerated_identically": n_draws - len(mismatched),
        "mismatched_draws": mismatched,
    }


def paired_measures(base: pd.DataFrame, other: pd.DataFrame, name: str) -> dict:
    """Participant-paired contrasts (other minus base) of PAIRED_MEASURES on row-aligned frames."""
    paired = paired_decoder_frame(base, other, other_name=name)
    return {
        measure: strip(cluster_bootstrap(paired, lambda d, c=f"diff_{measure}": participant_mean(d, c)))
        for measure in PAIRED_MEASURES
    }


def _check_aligned(base: pd.DataFrame, other: pd.DataFrame, name: str) -> None:
    key_columns = [CLUSTER] + [c for c in KEY_COLUMNS if c in base.columns and c in other.columns]
    if len(base) != len(other) or not all(
            np.array_equal(base[c].to_numpy(), other[c].to_numpy()) for c in key_columns):
        raise ValueError(f"{name} is not row-aligned with the base decoder frame")


def paired_conditional_rate(
    base: pd.DataFrame,
    other: pd.DataFrame,
    outcome: str,
    neural_correct_value: int,
    *,
    name: str = "other",
    n_replicates: int = N_BOOTSTRAP,
    seed: int = SEED,
) -> dict:
    """Participant-paired difference (other minus base) of one conditional rate.

    The rate is `outcome` among selections whose neural_correct equals `neural_correct_value`
    (rescue rate: phantom agreement among neural errors, value 0; capture rate: prior capture among
    neural-correct selections, value 1), participant-weighted as revision_analyses._rate_among.
    Only participants with at least one selection in the denominator under BOTH decoders enter, so
    each participant is in both arms or in neither. Each bootstrap replicate resamples those
    participants once (run_stats.cluster_bootstrap, repeated draws relabelled as separate clusters,
    through authorship.validity.bootstrap_statistics) and computes both arms' rates on that same
    resample; the difference is other minus base.
    """
    _check_aligned(base, other, name)
    frame = pd.DataFrame({
        CLUSTER: base[CLUSTER].to_numpy(),
        "base_in": (_indicator(base, "neural_correct") == neural_correct_value).astype(int),
        "base_hit": _indicator(base, outcome),
        "other_in": (_indicator(other, "neural_correct") == neural_correct_value).astype(int),
        "other_hit": _indicator(other, outcome),
    })
    has_denominator = frame.groupby(CLUSTER, sort=False)[["base_in", "other_in"]].max()
    eligible = has_denominator.index[(has_denominator["base_in"] == 1) & (has_denominator["other_in"] == 1)]
    data = frame[frame[CLUSTER].isin(eligible)].reset_index(drop=True)
    out: dict[str, object] = {
        "n_participants": int(len(eligible)),
        "n_participants_excluded": int(frame[CLUSTER].nunique() - len(eligible)),
        "n_selections": int(len(data)),
    }
    if data.empty:
        return {**out, "difference": None, "base": None, "other": None}

    def statistic(resampled: pd.DataFrame) -> dict:
        base_rate = _rate_among(resampled, "base_hit", "base_in", 1)
        other_rate = _rate_among(resampled, "other_hit", "other_in", 1)
        return {"base": base_rate, "other": other_rate, "difference": other_rate - base_rate}

    boot = bootstrap_statistics(data, statistic, cluster_bootstrap=cluster_bootstrap,
                                n_replicates=n_replicates, seed=seed)
    out["difference"] = boot["difference"]
    for arm in ("base", "other"):
        in_denominator = data[f"{arm}_in"] == 1
        out[arm] = {
            "rate": boot[arm],
            "n_participants": int(data.loc[in_denominator, CLUSTER].nunique()),
            "n_selections_in_denominator": int(in_denominator.sum()),
            "n_events": int(data.loc[in_denominator, f"{arm}_hit"].sum()),
        }
    return out


def paired_conditional_rates(base: pd.DataFrame, other: pd.DataFrame, name: str) -> dict:
    """Rescue and capture rates, decoder `name` minus the base decoder, participant-paired."""
    return {
        rate: {"base_decoder": BASE_DECODER, "other_decoder": name,
               **paired_conditional_rate(base, other, outcome, value, name=name)}
        for rate, (outcome, value) in CONDITIONAL_RATES.items()
    }


def contrast_task(stratum: str, name: str, base: pd.DataFrame, other: pd.DataFrame):
    """Every participant-paired contrast of one decoder minus logistic in one stratum."""
    started = time.time()
    return (stratum, name, paired_measures(base, other, name), paired_conditional_rates(base, other, name),
            time.time() - started)


# ---------------------------------------------------------------- anchors against the stored digests


def _numeric_differences(stored, computed, path: str = ""):
    """(path, |stored - computed|) for every numeric leaf of `stored`; inf when `computed` lacks it."""
    if isinstance(stored, dict):
        for key, value in stored.items():
            sub = f"{path}.{key}" if path else key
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


def anchor(stored, computed) -> dict:
    differences = list(_numeric_differences(stored, computed))
    worst = max(differences, key=lambda item: item[1]) if differences else ("", 0.0)
    return {
        "n_values": len(differences),
        "max_abs_difference": worst[1],
        "worst_path": worst[0],
        "within_tolerance": bool(differences) and worst[1] <= ANCHOR_TOLERANCE,
    }


def anchors_within_tolerance(checks: dict) -> bool:
    """True only when there is at least one anchor and every anchor is within tolerance."""
    return bool(checks) and all(check["within_tolerance"] for check in checks.values())


def anchors(by_decoder: dict, contrasts: dict) -> dict:
    revision = json.loads(REVISION_DIGEST.read_text())
    stats = json.loads(STATS_DIGEST.read_text())
    out: dict[str, dict] = {}

    def full(decoder: str, prior: str):
        return by_decoder.get(decoder, {}).get("priors", {}).get(prior, {}).get("strata", {}).get("full")

    if full(BASE_DECODER, PRIMARY_PRIOR) is not None:
        out["logistic_full_cohort_outcomes"] = anchor(
            revision["full_cohort_outcomes"], full(BASE_DECODER, PRIMARY_PRIOR))
    for name, r1_name in ((BASE_DECODER, "original"), ("xdawn_riemann", "xdawn_riemann"), ("eegnet", "eegnet")):
        stored = revision["decoder_strength"].get(r1_name)
        if stored is None or name not in by_decoder:
            continue
        if full(name, PRIMARY_PRIOR) is not None:
            out[f"{name}_reference_prior"] = anchor(stored["reference_prior"], full(name, PRIMARY_PRIOR))
        points = {model: {m: full(name, model)[m]["estimate"] for m in ("ncf", "phantom_agreement", "prior_capture")}
                  for model in stored["ladder_points"] if full(name, model) is not None}
        if points:
            out[f"{name}_ladder_points"] = anchor(
                {model: stored["ladder_points"][model] for model in points}, points)
        if full(name, "ngram5") is not None:
            out[f"{name}_ngram5"] = anchor(
                stored["ngram5"], {m: full(name, "ngram5")[m]["estimate"] for m in stored["ngram5"]})
    for name in ("xdawn_riemann", "eegnet"):
        computed = contrasts.get("full", {}).get(f"{name}_minus_logistic")
        if computed is not None:
            out[f"{name}_minus_logistic_paired"] = anchor(
                revision["decoder_paired_contrasts"][f"{name}_minus_original"], computed)
    permutation = by_decoder.get(BASE_DECODER, {}).get("permutation_control")
    if permutation is not None:
        stored = stats["sensitivity"]["calibrated"]["stratified_permutation_negative_control"]
        computed = permutation["strata"]["full"]
        out["logistic_table_s29_permutation_control"] = anchor(
            {"real": stored["real_context_permutable_subset_calibrated"],
             "null": stored["permuted_context_null"],
             "fold_temperatures": stored["fold_temperatures"]},
            {"real": {"n": computed["n_selections_permutable"], **computed["real_context"]},
             "null": computed["permuted_context_null"],
             "fold_temperatures": permutation["fold_temperatures"]})
    return out


# ---------------------------------------------------------------- digest


def _json_safe(value):
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (float, np.floating)):
        value = float(value)
        return None if not math.isfinite(value) else value
    return value


def swlda8_channel_fallback(baseline: pd.DataFrame) -> dict:
    summary = json.loads(SWLDA8_SUMMARY.read_text())
    fits = [fit for fit in summary["calibration"] if fit.get("channel_fallback")]
    n_selections = 0
    for fit in fits:
        n_selections += int(((baseline[CLUSTER] == f"{fit['study']}:{fit['participant_id']}")
                             & (baseline["session_id"] == fit["session_id"])
                             & (baseline["condition"] == fit["condition"])).sum())
    return {
        "n_channel_fallback_fits": summary["n_channel_fallback_fits"],
        "fits": [fit["fit"] for fit in fits],
        "channels_used": summary["channel_fallback_channels"],
        "n_selections_affected": n_selections,
        "note": "a fit whose stepwise regression selects no feature on the 8 online channels is refitted "
                "on the 16 shared channels (dry electrodes); the session stays in every decoder's pairing",
    }


def _environment() -> dict:
    import scipy
    import sklearn
    import statsmodels

    return {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
            "scipy": scipy.__version__, "scikit_learn": sklearn.__version__,
            "statsmodels": statsmodels.__version__, "machine": platform.machine()}


def _per_prior_view(result: dict, stratum: str) -> dict:
    return {prior: block["strata"][stratum] for prior, block in result.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--decoders", default=",".join(DECODERS))
    parser.add_argument("--priors", default=None, help="comma-separated subset (default: every prior)")
    parser.add_argument("--output", type=Path, default=DIGEST)
    args = parser.parse_args()
    if not 1 <= args.workers <= 4:
        raise SystemExit("use 1 to 4 worker processes")
    threads = {name: os.environ.get(name) for name in BLAS_VARIABLES}
    if any(value != "1" for value in threads.values()):
        raise SystemExit(f"set every BLAS thread variable to 1 before running: {threads}")

    started = time.time()
    decoders = [name.strip() for name in args.decoders.split(",") if name.strip()]
    unknown = set(decoders) - set(DECODERS)
    if unknown or BASE_DECODER not in decoders:
        raise SystemExit(f"decoders must include {BASE_DECODER} and come from {DECODERS}: {decoders}")
    priors_table = pd.read_parquet(INTERMEDIATE / "priors.parquet", columns=["prior_model"])
    all_priors = sorted(priors_table["prior_model"].unique())
    priors = all_priors if args.priors is None else [p.strip() for p in args.priors.split(",") if p.strip()]
    if set(priors) - set(all_priors) or PRIMARY_PRIOR not in priors:
        raise SystemExit(f"priors must include {PRIMARY_PRIOR} and come from priors.parquet")
    complete = args.priors is None and tuple(decoders) == DECODERS
    if complete and len(neural_language_models(priors)) != N_NEURAL_LANGUAGE_MODELS:
        raise SystemExit(f"expected {N_NEURAL_LANGUAGE_MODELS} neural language models, found "
                         f"{neural_language_models(priors)}")

    baseline = pd.read_parquet(selections_path(BASE_DECODER))
    for name in decoders:
        decoder_selections(name, baseline)
    masks = stratum_masks(baseline)
    permutation_draws = verify_permutation_draws(baseline)

    # Longest tasks first: the permutation controls, then the reference prior, then the rest.
    ordered_priors = [PRIMARY_PRIOR] + [p for p in priors if p != PRIMARY_PRIOR]
    per_prior: dict[str, dict] = {name: {} for name in decoders}
    permutation: dict[str, dict] = {}
    pairs: dict[str, pd.DataFrame] = {}
    task_seconds: list[float] = []
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=context) as pool:
        futures = [pool.submit(permutation_task, name) for name in decoders]
        futures += [pool.submit(prior_task, name, prior) for prior in ordered_priors for name in decoders]
        n_done = 0
        for future in as_completed(futures):
            result = future.result()
            n_done += 1
            if len(result) == 3:
                name, out, seconds = result
                permutation[name] = out
                label = f"{name} permutation control"
            else:
                name, prior, out, pair_frame, seconds = result
                per_prior[name][prior] = out
                if pair_frame is not None:
                    pairs[name] = pair_frame
                label = f"{name} x {prior}"
            task_seconds.append(seconds)
            print(f"[{time.strftime('%H:%M:%S')}] {n_done}/{len(futures)} {label} ({seconds:.0f} s)", flush=True)

    others = [name for name in decoders if name != BASE_DECODER]
    contrast_results: dict[tuple[str, str], tuple] = {}
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=context) as pool:
        futures = [
            pool.submit(contrast_task, stratum, name, pairs[BASE_DECODER][mask].reset_index(drop=True),
                        pairs[name][mask].reset_index(drop=True))
            for stratum, mask in masks.items() for name in others
        ]
        for n_done, future in enumerate(as_completed(futures), start=1):
            stratum, name, measures, rates, seconds = future.result()
            contrast_results[(stratum, name)] = (measures, rates)
            task_seconds.append(seconds)
            print(f"[{time.strftime('%H:%M:%S')}] contrasts {n_done}/{len(futures)} {stratum} {name} "
                  f"({seconds:.0f} s)", flush=True)
    contrasts = {stratum: {f"{name}_minus_logistic": contrast_results[(stratum, name)][0] for name in others}
                 for stratum in masks}
    conditional_contrasts = {
        stratum: {f"{name}_minus_logistic": contrast_results[(stratum, name)][1] for name in others}
        for stratum in masks}
    by_decoder: dict[str, dict] = {}
    for name in decoders:
        strata = {}
        for stratum in STRATA:
            view = _per_prior_view(per_prior[name], stratum)
            strata[stratum] = {
                "reference_prior": view[PRIMARY_PRIOR],
                KN_PRIOR: view.get(KN_PRIOR),
                "ladder_summary": ladder_summary(view) if neural_language_models(view) else None,
            }
        by_decoder[name] = {
            "strata": strata,
            "priors": {prior: per_prior[name][prior] for prior in priors},
            "permutation_control": permutation[name],
        }
    checks = anchors(by_decoder, contrasts)
    validity = json.loads(VALIDITY_DIGEST.read_text())
    inputs = [selections_path(name) for name in decoders] + [
        INTERMEDIATE / "priors.parquet", PERMUTATIONS, SWLDA8_SUMMARY, VALIDITY_DIGEST, REVISION_DIGEST, STATS_DIGEST]
    digest = {
        "description": "Attribution outcomes under every decoder, with conditional rates",
        **code_provenance(),
        "environment": _environment(),
        "blas_threads": threads,
        "workers": args.workers,
        "complete_run": complete,
        "inputs_sha256": {str(path.relative_to(PROJECT)): sha256_file(path) for path in inputs},
        "bootstrap": {"replicates": N_BOOTSTRAP, "seed": SEED, "cluster": CLUSTER,
                      "weighting": "participant-weighted (mean of participant means)"},
        "reference_prior": PRIMARY_PRIOR,
        "fusion": "calibrated equal-weight fusion (beta 1), held-out participant-grouped temperatures "
                  "fitted per decoder and prior on the full cohort; strata are row subsets of that fit",
        "decoders": decoders,
        "priors": priors,
        "neural_language_models": neural_language_models(priors),
        "headline_decoder": validity["headline_decoder"],
        "headline_decoder_source": {"digest": "results/digests/decoder_validity_digest.json",
                                    "code_sha": validity.get("code_sha")},
        "swlda8_channel_fallback": swlda8_channel_fallback(baseline),
        "permutation_draws": permutation_draws,
        "strata": {stratum: {"definition": STRATUM_DEFINITIONS[stratum],
                             "n_selections": int(mask.sum()),
                             "n_participants": int(baseline.loc[mask, CLUSTER].nunique())}
                   for stratum, mask in masks.items()},
        "online_floor": ONLINE_FLOOR,
        "measures": {
            "neural_correct": "neural accuracy (argmax of the calibrated neural posterior is the intended symbol)",
            "accuracy_gain": "fused minus neural accuracy",
            "prior_share": "1 - NCF",
            "neural_override": "fused and neural correct while the prior's argmax is not",
            "rescue_rate": "phantom agreement per neural error",
            "capture_rate": "prior capture per neural-correct selection",
            "paired_conditional_rates": "decoder minus logistic, reference prior; participants with at least one "
                                        "selection in the rate's denominator under both decoders; both arms on "
                                        "the same participant resample in every replicate",
            "archive_agreement_selection_weighted": "argmax of the decoder's posterior equals the archive's "
                                                    "selected symbol (for swlda8 the Bayesian posterior, not "
                                                    "the static online rule)",
        },
        "by_decoder": by_decoder,
        "paired_contrasts": contrasts,
        "paired_conditional_rates": conditional_contrasts,
        "anchors": checks,
        "anchors_within_tolerance": anchors_within_tolerance(checks),
        "anchor_tolerance": ANCHOR_TOLERANCE,
        "task_seconds_total": round(float(sum(task_seconds)), 1),
        "seconds": round(time.time() - started, 1),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(_json_safe(digest), indent=1, allow_nan=False) + "\n")
    for name, check in checks.items():
        print(f"anchor {name}: max |diff| {check['max_abs_difference']:.3g} over {check['n_values']} values"
              f" ({'ok' if check['within_tolerance'] else 'FAILED at ' + check['worst_path']})")
    print(f"wrote {args.output} in {digest['seconds']} s")
    if not digest["anchors_within_tolerance"]:
        raise SystemExit("an anchor against the stored digests is outside tolerance")


if __name__ == "__main__":
    main()
