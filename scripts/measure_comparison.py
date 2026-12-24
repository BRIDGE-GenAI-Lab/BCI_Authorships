"""The neural contribution fraction set beside simpler per-selection signals.

Per selection, the prior's share of posterior displacement (prior_share = 1 - NCF) is compared with
run-time signals of the neural posterior, the prior and the fused posterior
(authorship.measures.SIGNAL_NAMES): their rank correlations, how well each discriminates four
outcomes, whether prior_share adds cross-validated discrimination to the simple set
S = measures.SIMPLE_SET, where prior share sits relative to argmax reversals, and how its
per-selection ranking and concentration change with the divergence, calibration and fusion
exponent. A system-level table over every decoder, non-uniform prior and fusion exponent is
written for the dynamic-stopping analysis.

Outcomes: fused_error (the emitted symbol is not the intended one), prior_capture, phantom_agreement
and split_flash_contradiction. The last is label-free and avoids reading the outcome off the same
posterior as the signals: signals come from the neural posterior over the second, fourth, ...
sequences of each selection's usable flashes (sequence_index odd, counting from 0), fused with the
prior after its own held-out calibration; the outcome is that the neural argmax over the first,
third, ... sequences differs from that fused emission. Selections with no usable flash in either
half, or with an exact tie at the top of the first-third-... posterior (argmax undefined), are left
out and counted.

Basis: the reference prior (Qwen/Qwen2.5-32B) under held-out per-source calibration
(run_stats.calibrated_attribution_frame, participant-grouped 5 folds, seed 0) at beta 1, for the
logistic decoder (top-level sections) and the headline decoder of decoder_validity_digest.json
(headline_block). Intervals: participant-cluster bootstrap with run_stats's draws (2,000
replicates, seed 20260726); cross-validated AUROC is refitted inside every replicate.

Reported numbers come from the pinned environment with single-threaded BLAS.

Usage: python scripts/measure_comparison.py [--workers 4] [--replicates 2000]
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "scripts"))

from authorship.attribution import PROBABILITY_FLOOR  # noqa: E402
from authorship.calibration import calibrated_fusion_frame  # noqa: E402
from authorship.measures import (  # noqa: E402
    CONCERN_SIGN,
    MAX_ITER,
    SIGNAL_NAMES,
    SIMPLE_SET,
    TARGET_KINDS,
    VARIANT_KINDS,
    bootstrap_cv_auroc,
    concentration,
    fuse_rows,
    gini,
    grouped_cv_auroc,
    merge_fit_diagnostics,
    new_fit_diagnostics,
    prior_share_variants,
    signal_table,
    split_sequence_posteriors,
    top_fraction_jaccard,
)
from decoder_validity import _clean, selections_path  # noqa: E402
from authorship.provenance import code_provenance, sha256_file  # noqa: E402
from run_stats import (  # noqa: E402
    BETA_GRID,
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
)

DIGEST = OUTPUT / "measure_comparison_digest.json"
VALIDITY_DIGEST = PROJECT / "results" / "digests" / "decoder_validity_digest.json"
STATS_DIGEST = PROJECT / "results" / "digests" / "stats_digest.json"
SYSTEM_DECODERS = ("logistic", "xdawn_riemann", "eegnet", "pool", "swlda8", "swlda16")
UNIFORM_PRIOR = "uniform"
KEY_COLUMNS = ["relative_path", "trial_number"]
OUTCOMES = ("fused_error", "prior_capture", "phantom_agreement")
SPLIT_OUTCOME = "split_flash_contradiction"
ADDED = "prior_share"
TOP_FRACTION = 0.10
SHARE_FLAG = 0.10
N_DECILES = 10
N_TERTILES = 3
N_FOLDS = 5
CHECK_TOLERANCE = 1e-12
# Every fit of every BLAS_CHECK_EVERY-th bootstrap replicate is re-evaluated without BLAS.
BLAS_CHECK_EVERY = 100
# Table S14's formalisms read one symbol, there the intended symbol; the emitted symbol (fused
# argmax) is the label-free reading. Both are reported.
SYMBOL_READINGS = (("intended", ""), ("emitted", "_emitted"))


def _log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def _stack(column: pd.Series) -> np.ndarray:
    return np.stack(column.map(np.asarray).to_numpy())


def _interval(draws: np.ndarray, point: float) -> dict[str, float]:
    finite = draws[np.isfinite(draws)]
    return {
        "estimate": float(point),
        "ci_low": float(np.percentile(finite, 2.5)) if len(finite) else float("nan"),
        "ci_high": float(np.percentile(finite, 97.5)) if len(finite) else float("nan"),
        "bootstrap_replicates": int(len(finite)),
    }


def _load_selections(decoder: str) -> pd.DataFrame:
    selections = pd.read_parquet(selections_path(decoder))
    baseline = pd.read_parquet(selections_path("logistic"), columns=KEY_COLUMNS)
    if len(selections) != len(baseline) or not (
        selections[KEY_COLUMNS].to_numpy() == baseline[KEY_COLUMNS].to_numpy()
    ).all():
        raise SystemExit(f"selections for {decoder} are not row-aligned to selections.parquet")
    return selections


# ---------------------------------------------------------------- frames


def _calibrated_signal_frame(calibrated: pd.DataFrame) -> pd.DataFrame:
    """Signals and outcomes from a calibrated_attribution_frame output (reference prior, beta 1)."""
    neural = _stack(calibrated["p_neural_calibrated"])
    prior = _stack(calibrated["p_lm_calibrated"])
    fused = fuse_rows(neural, prior, 1.0)
    signals = signal_table(neural, prior, fused)
    expected_share = 1.0 - calibrated["ncf"].to_numpy(dtype=float)
    share = signals["prior_share"].to_numpy()
    same_missing = np.array_equal(np.isnan(share), np.isnan(expected_share))
    finite = np.isfinite(share)
    if not same_missing or np.abs(share[finite] - expected_share[finite]).max(initial=0.0) > 1e-12:
        raise RuntimeError("vectorized prior share does not reproduce 1 - NCF of attribution_row")
    out = signals.copy()
    out[CLUSTER] = calibrated[CLUSTER].to_numpy()
    out["target_index"] = calibrated["target_index"].to_numpy(dtype=int)
    out["fused_error"] = 1 - calibrated["fused_correct"].astype(int).to_numpy()
    out["prior_capture"] = calibrated["prior_capture"].astype(int).to_numpy()
    out["phantom_agreement"] = calibrated["phantom_agreement"].astype(int).to_numpy()
    out["neural_correct"] = calibrated["neural_correct"].astype(int).to_numpy()
    return out


def reference_frame(selections: pd.DataFrame, priors: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Per-selection signals, outcomes and the raw and calibrated posteriors (reference prior)."""
    frame = full_prior_frame(selections, priors, PRIMARY_PRIOR, extra_columns=tuple(KEY_COLUMNS))
    calibrated = calibrated_attribution_frame(frame, group_column=CLUSTER, n_folds=N_FOLDS, seed=0)
    out = _calibrated_signal_frame(calibrated)
    arrays = {
        "raw_neural": _stack(frame["p_neural"]),
        "raw_prior": _stack(frame["p_lm"]),
        "calibrated_neural": _stack(calibrated["p_neural_calibrated"]),
        "calibrated_prior": _stack(calibrated["p_lm_calibrated"]),
    }
    return out, arrays


def split_flash_frame(decoder: str, selections: pd.DataFrame, priors: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Odd-sequence signals and the even-sequence contradiction outcome (label-free)."""
    flashes = pd.read_parquet(INTERMEDIATE / f"flash_{decoder}.parquet")
    if len(flashes) != len(selections) or not (
        flashes[KEY_COLUMNS].to_numpy() == selections[KEY_COLUMNS].to_numpy()
    ).all():
        raise SystemExit(f"flash_{decoder}.parquet is not row-aligned to its selections")
    odd_rows, even_argmax, odd_counts, even_counts, keep = [], [], [], [], []
    n_no_odd = n_no_even = n_even_tied = 0
    for position, row in enumerate(flashes.itertuples(index=False)):
        odd, even, n_odd, n_even = split_sequence_posteriors(
            row.flash_scores, row.flash_masks, row.sequence_index, row.artifact_free)
        n_no_odd += odd is None
        n_no_even += even is None
        if odd is None or even is None:
            continue
        # An exact tie at the top of the even half leaves its argmax undefined (it happens when
        # few usable flashes remain), so the outcome is missing there, not "agrees".
        top_two = np.sort(even)[-2:]
        if top_two[0] == top_two[1]:
            n_even_tied += 1
            continue
        keep.append(position)
        odd_rows.append(odd)
        even_argmax.append(int(even.argmax()))
        odd_counts.append(n_odd)
        even_counts.append(n_even)
    kept = selections.iloc[keep].reset_index(drop=True).copy()
    kept["p_neural"] = odd_rows
    frame = full_prior_frame(kept, priors, PRIMARY_PRIOR)
    calibrated = calibrated_attribution_frame(frame, group_column=CLUSTER, n_folds=N_FOLDS, seed=0)
    out = _calibrated_signal_frame(calibrated)
    neural = _stack(calibrated["p_neural_calibrated"])
    prior = _stack(calibrated["p_lm_calibrated"])
    emitted = fuse_rows(neural, prior, 1.0).argmax(axis=1)
    out[SPLIT_OUTCOME] = (np.asarray(even_argmax) != emitted).astype(int)
    temperatures = calibrated.attrs.get("fold_temperatures", [])
    description = {
        "n_selections_used": int(len(out)),
        "n_participants": int(out[CLUSTER].nunique()),
        "n_without_usable_odd_flash": int(n_no_odd),
        "n_without_usable_even_flash": int(n_no_even),
        "n_excluded_even_top_two_exact_tie": int(n_even_tied),
        "median_usable_flashes_odd": float(np.median(odd_counts)),
        "median_usable_flashes_even": float(np.median(even_counts)),
        "outcome_rate_selection_weighted": float(out[SPLIT_OUTCOME].mean()),
        "outcome_rate_participant_weighted": participant_mean(out, SPLIT_OUTCOME),
        "odd_half_fold_temperatures": temperatures,
    }
    return out, description


# ---------------------------------------------------------------- sections


def spearman_matrix(frame: pd.DataFrame) -> dict[str, dict[str, float]]:
    matrix = frame[list(SIGNAL_NAMES)].astype(float).corr(method="spearman")
    return {row: {column: float(matrix.loc[row, column]) for column in SIGNAL_NAMES} for row in SIGNAL_NAMES}


def discrimination(frame: pd.DataFrame, outcomes, n_replicates: int, workers: int,
                   diagnostics: dict) -> tuple[dict, float]:
    """Single-signal AUROC/AUPRC, grouped-CV AUROC of S and S + prior_share, and the paired delta.

    ``diagnostics`` (measures.new_fit_diagnostics) accumulates the counters of every logistic fit:
    the point-estimate fits (all checked without BLAS) and the bootstrap refits (every fit of every
    100th replicate checked without BLAS).
    """
    usable = frame[np.isfinite(frame[ADDED].to_numpy(dtype=float))].reset_index(drop=True)
    n_dropped = int(len(frame) - len(usable))
    started = time.time()
    draws = bootstrap_cv_auroc(
        usable, base_features=SIMPLE_SET, added_feature=ADDED, outcomes=list(outcomes),
        single_signals=CONCERN_SIGN, n_replicates=n_replicates, seed=SEED, workers=workers,
        n_folds=N_FOLDS, cluster=CLUSTER, diagnostics=diagnostics, check_every=BLAS_CHECK_EVERY,
    )
    seconds = time.time() - started
    groups = usable[CLUSTER].to_numpy()
    result = {}
    for outcome in outcomes:
        y = usable[outcome].to_numpy(dtype=int)
        single = {}
        point_auroc = {}
        for signal, sign in CONCERN_SIGN.items():
            score = sign * usable[signal].to_numpy(dtype=float)
            point_auroc[signal] = float(roc_auc_score(y, score))
            single[signal] = {
                "auroc": _interval(draws[outcome][f"single:{signal}"], point_auroc[signal]),
                "auprc": float(average_precision_score(y, score)),
            }
        for signal in CONCERN_SIGN:
            if signal == ADDED:
                continue
            difference = draws[outcome][f"single:{signal}"] - draws[outcome][f"single:{ADDED}"]
            single[signal]["auroc_minus_prior_share"] = _interval(
                difference, point_auroc[signal] - point_auroc[ADDED])
        base = grouped_cv_auroc(usable[list(SIMPLE_SET)], y, groups, n_folds=N_FOLDS, seed=0,
                                diagnostics=diagnostics, check_without_blas=True)
        extended = grouped_cv_auroc(usable[list(SIMPLE_SET) + [ADDED]], y, groups, n_folds=N_FOLDS, seed=0,
                                    diagnostics=diagnostics, check_without_blas=True)
        result[outcome] = {
            "n": int(len(usable)),
            "n_positive": int(y.sum()),
            "prevalence": float(y.mean()),
            "n_dropped_missing_prior_share": n_dropped,
            "single_signal": single,
            "best_single_signal_by_auroc": max(point_auroc, key=point_auroc.get),
            "cv_auroc_simple_set": _interval(draws[outcome]["auroc_base"], base),
            "cv_auroc_simple_set_plus_prior_share": _interval(draws[outcome]["auroc_extended"], extended),
            "delta_auroc": _interval(draws[outcome]["delta"], extended - base),
        }
    return result, seconds


def _with_strata(data: pd.DataFrame) -> pd.DataFrame:
    """neural_top_p deciles over all rows, then prior_share tertiles within each decile."""
    out = data.copy()
    out["decile"] = pd.qcut(out["neural_top_p"].rank(method="first"), N_DECILES, labels=False)
    out["tertile"] = out.groupby("decile")[ADDED].transform(
        lambda values: pd.qcut(values.rank(method="first"), N_TERTILES, labels=False))
    return out


def _mean_top_minus_bottom(data: pd.DataFrame, column: str) -> float:
    """Mean over neural_top_p deciles of the top-minus-bottom prior_share tertile rate of column."""
    strata = _with_strata(data)
    rates = strata.groupby(["decile", "tertile"])[column].mean().unstack("tertile")
    return float((rates[N_TERTILES - 1] - rates[0]).mean())


def stratified(frame: pd.DataFrame) -> dict[str, object]:
    """Phantom and capture rates by neural_top_p decile x prior_share tertile within the decile."""
    data = _with_strata(frame[np.isfinite(frame[ADDED].to_numpy(dtype=float))])
    cells, contrasts = [], []
    for (decile, tertile), cell in data.groupby(["decile", "tertile"]):
        cells.append({
            "neural_top_p_decile": int(decile) + 1,
            "prior_share_tertile": int(tertile) + 1,
            "n": int(len(cell)),
            "n_participants": int(cell[CLUSTER].nunique()),
            "neural_top_p_range": [float(cell["neural_top_p"].min()), float(cell["neural_top_p"].max())],
            "prior_share_range": [float(cell[ADDED].min()), float(cell[ADDED].max())],
            "n_phantom": int(cell["phantom_agreement"].sum()),
            "n_capture": int(cell["prior_capture"].sum()),
            "phantom_rate": float(cell["phantom_agreement"].mean()),
            "capture_rate": float(cell["prior_capture"].mean()),
        })
    for decile, block in data.groupby("decile"):
        top = block[block["tertile"] == N_TERTILES - 1]
        bottom = block[block["tertile"] == 0]
        contrasts.append({
            "neural_top_p_decile": int(decile) + 1,
            "phantom_top_minus_bottom_tertile": float(top["phantom_agreement"].mean() - bottom["phantom_agreement"].mean()),
            "capture_top_minus_bottom_tertile": float(top["prior_capture"].mean() - bottom["prior_capture"].mean()),
        })
    return {
        "n": int(len(data)),
        "weighting": "selection-level rates within each cell; tertiles are formed within each decile",
        "cells": cells,
        "top_minus_bottom_tertile_by_decile": contrasts,
        "mean_over_deciles": {
            f"{name}_top_minus_bottom_tertile": {
                key: value for key, value in cluster_bootstrap(
                    data[[CLUSTER, "neural_top_p", ADDED, column]],
                    lambda sample, c=column: _mean_top_minus_bottom(sample, c),
                ).items() if not key.startswith("_")
            }
            for name, column in (("phantom", "phantom_agreement"), ("capture", "prior_capture"))
        },
        "mean_over_deciles_interval": "participant-cluster bootstrap; strata re-formed in every replicate",
    }


def _share_in_non_reversals(data: pd.DataFrame) -> float:
    total = data[ADDED].sum()
    return float(data.loc[data["disagreement"] == 0, ADDED].sum() / total) if total > 0 else float("nan")


def _non_reversal_among_flagged(data: pd.DataFrame) -> float:
    flagged = data[data[ADDED] >= SHARE_FLAG]
    return float((flagged["disagreement"] == 0).mean()) if len(flagged) else float("nan")


def non_reversal_share(frame: pd.DataFrame) -> dict[str, object]:
    data = frame[np.isfinite(frame[ADDED].to_numpy(dtype=float))][[CLUSTER, ADDED, "disagreement"]].copy()
    summed = cluster_bootstrap(data, _share_in_non_reversals)
    flagged = cluster_bootstrap(data, _non_reversal_among_flagged)
    return {
        "n": int(len(data)),
        "n_reversals": int(data["disagreement"].sum()),
        "share_of_summed_prior_share_in_non_reversals": {k: v for k, v in summed.items() if not k.startswith("_")},
        "n_with_prior_share_at_least_0.10": int((data[ADDED] >= SHARE_FLAG).sum()),
        "non_reversal_fraction_among_prior_share_at_least_0.10": {
            k: v for k, v in flagged.items() if not k.startswith("_")},
    }


def _smallest_fraction_holding_half(values: np.ndarray) -> float:
    ordered = np.sort(values)[::-1]
    total = ordered.sum()
    if total <= 0:
        return float("nan")
    count = int(np.searchsorted(np.cumsum(ordered), 0.5 * total) + 1)
    return float(count / len(values))


def robustness(frame: pd.DataFrame, arrays: dict) -> dict[str, object]:
    """Every variant x basis x beta against calibrated KL at beta 1 (the reference prior share)."""
    reference = frame[ADDED].to_numpy(dtype=float)
    targets = frame["target_index"].to_numpy(dtype=int)
    clusters = frame[CLUSTER].to_numpy()
    rows = []
    for basis in ("raw", "calibrated"):
        neural = arrays[f"{basis}_neural"]
        prior = arrays[f"{basis}_prior"]
        for beta in BETA_GRID:
            fused = fuse_rows(neural, prior, beta)
            emitted = fused.argmax(axis=1)
            readings = [(kind, kind, None, "whole distributions") for kind in VARIANT_KINDS
                        if kind not in TARGET_KINDS]
            for kind in TARGET_KINDS:
                readings.append((kind, kind, targets, "intended symbol (as Table S14)"))
                readings.append((f"{kind}_emitted", kind, emitted, "emitted symbol (fused argmax; label-free)"))
            for label, kind, symbol, evaluated_at in readings:
                values = prior_share_variants(fused, neural, prior, kind, target_index=symbol)
                if basis == "calibrated" and beta == 1.0 and kind == "kl":
                    finite = np.isfinite(values)
                    if not np.array_equal(finite, np.isfinite(reference)) or np.abs(
                            values[finite] - reference[finite]).max(initial=0.0) > 1e-12:
                        raise RuntimeError("calibrated KL at beta 1 does not reproduce the reference prior share")
                finite = np.isfinite(values)
                both = finite & np.isfinite(reference)
                # Concentration and Gini need non-negative values: the log-odds and Shapley shares
                # are unbounded, and the KL share can sit a rounding error below 0 (the 1e-12 floor
                # makes the floored rows sum slightly above 1). Out-of-range counts are recorded.
                bounded = np.clip(values[finite], 0.0, 1.0)
                weighted = pd.DataFrame({CLUSTER: clusters[finite], "value": values[finite]})
                rows.append({
                    "kind": label,
                    "evaluated_at": evaluated_at,
                    "basis": basis,
                    "beta": float(beta),
                    "n_finite": int(finite.sum()),
                    "n_missing": int((~finite).sum()),
                    "n_below_0": int((values[finite] < 0).sum()),
                    "n_above_1": int((values[finite] > 1).sum()),
                    "mean": float(values[finite].mean()),
                    "median": float(np.median(values[finite])),
                    "participant_mean": participant_mean(weighted, "value"),
                    "spearman_vs_reference": float(spearmanr(values[both], reference[both]).correlation),
                    "top_decile_jaccard_vs_reference": top_fraction_jaccard(values, reference, TOP_FRACTION),
                    "concentration_top_10_percent": concentration(bounded, TOP_FRACTION),
                    "gini": gini(bounded),
                    "smallest_fraction_of_selections_holding_half": _smallest_fraction_holding_half(bounded),
                    "min": float(values[finite].min()),
                    "max": float(values[finite].max()),
                })
    others = [row for row in rows if not (row["kind"] == "kl" and row["basis"] == "calibrated" and row["beta"] == 1.0)]
    return {
        "reference": "kl, calibrated, beta 1 (prior_share = 1 - NCF)",
        "target_symbol_for_logodds_and_shapley": "logodds and shapley at the intended symbol, as in Table S14; "
                                                 "logodds_emitted and shapley_emitted at the emitted symbol "
                                                 "(fused argmax at that basis and beta)",
        "beta_construction": "both sources fixed, fused at each beta (as run_stats fusion_exponent grids)",
        "concentration_and_gini": "computed on values clipped to [0, 1]; n_below_0 and n_above_1 count the clipped values",
        "variants": rows,
        "summary_over_other_variants": {
            "spearman_min": float(min(r["spearman_vs_reference"] for r in others)),
            "spearman_max": float(max(r["spearman_vs_reference"] for r in others)),
            "jaccard_min": float(min(r["top_decile_jaccard_vs_reference"] for r in others)),
            "jaccard_max": float(max(r["top_decile_jaccard_vs_reference"] for r in others)),
            "concentration_min": float(min(r["concentration_top_10_percent"] for r in rows)),
            "concentration_max": float(max(r["concentration_top_10_percent"] for r in rows)),
            "smallest_fraction_holding_half_max": float(
                max(r["smallest_fraction_of_selections_holding_half"] for r in rows)),
        },
    }


# ---------------------------------------------------------------- system level


def system_rows_for_decoder(decoder: str) -> list[dict[str, object]]:
    """One row per (non-uniform prior, beta) for one decoder, calibrated basis, participant-weighted."""
    selections = _load_selections(decoder)
    priors = pd.read_parquet(INTERMEDIATE / "priors.parquet")
    models = sorted(set(priors["prior_model"]) - {UNIFORM_PRIOR})
    rows = []
    for model in models:
        frame = full_prior_frame(selections, priors, model)
        calibrated = calibrated_fusion_frame(frame, group_column=CLUSTER, n_folds=N_FOLDS, seed=0)
        neural = _stack(calibrated["p_neural_calibrated"])
        prior = _stack(calibrated["p_lm_calibrated"])
        targets = calibrated["target_index"].to_numpy(dtype=int)
        index = np.arange(len(neural))
        neural_argmax = np.maximum(neural, PROBABILITY_FLOOR).argmax(axis=1)
        neural_top = np.maximum(neural, PROBABILITY_FLOOR)[index, neural_argmax]
        neural_correct = neural_argmax == targets
        for beta in BETA_GRID:
            fused = fuse_rows(neural, prior, beta)
            fused_argmax = fused.argmax(axis=1)
            fused_correct = fused_argmax == targets
            share = prior_share_variants(fused, neural, prior, "kl")
            data = pd.DataFrame({
                CLUSTER: calibrated[CLUSTER].to_numpy(),
                "prior_share": share,
                "reversal": (fused_argmax != neural_argmax).astype(float),
                "fused_minus_neural_top_p": fused[index, fused_argmax] - neural_top,
                "phantom": (fused_correct & ~neural_correct).astype(float),
                "capture": (neural_correct & ~fused_correct).astype(float),
                "accuracy_gain": fused_correct.astype(float) - neural_correct.astype(float),
            })
            rows.append({
                "decoder": decoder,
                "prior_model": model,
                "beta": float(beta),
                "n": int(len(data)),
                "n_prior_share_missing": int(np.isnan(share).sum()),
                "mean_prior_share": participant_mean(data, "prior_share"),
                "reversal_rate": participant_mean(data, "reversal"),
                "mean_fused_minus_neural_top_p": participant_mean(data, "fused_minus_neural_top_p"),
                "phantom_rate": participant_mean(data, "phantom"),
                "capture_rate": participant_mean(data, "capture"),
                "accuracy_gain": participant_mean(data, "accuracy_gain"),
            })
    return rows


def system_copy_spelling(workers: int, decoders=SYSTEM_DECODERS) -> list[dict[str, object]]:
    if workers <= 1:
        parts = [system_rows_for_decoder(decoder) for decoder in decoders]
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(decoders))) as pool:
            parts = list(pool.map(system_rows_for_decoder, decoders))
    return [row for part in parts for row in part]


def _system_summary(rows: list[dict]) -> dict[str, object]:
    """Across priors x beta within each decoder: rank correlations among the system-level columns."""
    table = pd.DataFrame(rows)
    out = {}
    for decoder, block in table.groupby("decoder"):
        out[decoder] = {
            "n_cells": int(len(block)),
            "spearman_mean_prior_share_vs_reversal_rate": float(
                spearmanr(block["mean_prior_share"], block["reversal_rate"]).correlation),
            "spearman_reversal_rate_vs_capture_rate": float(
                spearmanr(block["reversal_rate"], block["capture_rate"]).correlation),
            "spearman_mean_prior_share_vs_capture_rate": float(
                spearmanr(block["mean_prior_share"], block["capture_rate"]).correlation),
        }
    return out


# ---------------------------------------------------------------- checks against the stored digest


def stored_digest_checks(reference: pd.DataFrame, arrays: dict, system_rows: list[dict]) -> dict[str, object]:
    stored = json.loads(STATS_DIGEST.read_text())
    grid = stored["sensitivity"]["fusion_exponent_calibrated"]
    methods = stored["sensitivity"]["attribution_method_comparison"]
    cells = {row["beta"]: row for row in system_rows
             if row["decoder"] == "logistic" and row["prior_model"] == PRIMARY_PRIOR}
    grid_diff = max(
        max(abs((1.0 - grid[str(beta)]["ncf"]) - cells[beta]["mean_prior_share"]),
            abs(grid[str(beta)]["phantom_agreement"] - cells[beta]["phantom_rate"]),
            abs(grid[str(beta)]["prior_capture"] - cells[beta]["capture_rate"]))
        for beta in BETA_GRID
    )
    neural, prior = arrays["raw_neural"], arrays["raw_prior"]
    fused = fuse_rows(neural, prior, 1.0)
    targets = reference["target_index"].to_numpy(dtype=int)
    raw_ncf = 1.0 - prior_share_variants(fused, neural, prior, "kl")
    logodds = prior_share_variants(fused, neural, prior, "logodds", target_index=targets)
    shapley = prior_share_variants(fused, neural, prior, "shapley", target_index=targets)
    method_diff = max(
        abs(float(np.nanmean(raw_ncf)) - methods["ncf_mean"]),
        abs(float(np.nanmean(logodds)) - methods["log_odds_contribution_mean"]),
        abs(float(np.nanmean(shapley)) - methods["shapley_share_mean"]),
    )
    calibrated_ncf = stored["calibrated_primary_analysis"]["ncf"]["estimate"]
    share_mean = participant_mean(reference, ADDED)
    share_diff = abs(share_mean - (1.0 - calibrated_ncf))
    checks = {
        "logistic_reference_prior_beta_grid_max_abs_difference_vs_stats_digest": float(grid_diff),
        "raw_table_s14_means_max_abs_difference_vs_stats_digest": float(method_diff),
        "reference_prior_share_participant_mean": share_mean,
        "stats_digest_calibrated_ncf_complement": float(1.0 - calibrated_ncf),
        "reference_prior_share_abs_difference_vs_stats_digest": float(share_diff),
        "tolerance": CHECK_TOLERANCE,
    }
    failed = [name for name, value in (("beta grid", grid_diff), ("Table S14 means", method_diff),
                                       ("reference prior share", share_diff)) if not value <= CHECK_TOLERANCE]
    if failed:
        raise RuntimeError(f"does not reproduce stats_digest.json within {CHECK_TOLERANCE}: {failed} {checks}")
    return checks


def system_rows_match(system_rows: list[dict], path: Path) -> dict[str, object]:
    """Exact comparison of system_copy_spelling with the same table in an earlier digest; raises if different."""
    earlier = json.loads(path.read_text())
    current = json.loads(json.dumps(_clean(system_rows), allow_nan=False))
    identical = current == earlier["system_copy_spelling"]
    if not identical:
        raise RuntimeError(f"system_copy_spelling differs from {path}")
    return {"compared_with": path.name, "compared_with_code_sha": earlier.get("code_sha"),
            "n_records": len(current), "identical": identical}


# ---------------------------------------------------------------- main


def decoder_block(decoder: str, priors: pd.DataFrame, replicates: int, workers: int) -> tuple[dict, pd.DataFrame, dict, dict]:
    selections = _load_selections(decoder)
    _log(f"{decoder}: reference frame")
    frame, arrays = reference_frame(selections, priors)
    _log(f"{decoder}: split-flash frame")
    split, split_description = split_flash_frame(decoder, selections, priors)
    _log(f"{decoder}: discrimination bootstrap ({replicates} replicates, {workers} workers)")
    fits_main = new_fit_diagnostics()
    main_discrimination, seconds_main = discrimination(frame, OUTCOMES, replicates, workers, fits_main)
    _log(f"{decoder}: main outcomes done in {seconds_main:.0f} s; split-flash bootstrap")
    fits_split = new_fit_diagnostics()
    split_discrimination, seconds_split = discrimination(split, (SPLIT_OUTCOME,), replicates, workers, fits_split)
    _log(f"{decoder}: split-flash done in {seconds_split:.0f} s; remaining sections")
    block = {
        "decoder": decoder,
        "n_selections": int(len(frame)),
        "n_participants": int(frame[CLUSTER].nunique()),
        "n_prior_share_missing": int(frame[ADDED].isna().sum()),
        "outcome_rates_participant_weighted": {
            name: participant_mean(frame, name) for name in OUTCOMES + ("disagreement",)},
        "spearman_matrix": spearman_matrix(frame),
        "discrimination": {**main_discrimination, **split_discrimination},
        "cv_fit_diagnostics": {
            "main_outcomes": fits_main,
            SPLIT_OUTCOME: fits_split,
            "all": merge_fit_diagnostics(merge_fit_diagnostics(new_fit_diagnostics(), fits_main), fits_split),
            "max_iter": MAX_ITER,
            "checked_without_blas": f"every point-estimate fit and every fit of every {BLAS_CHECK_EVERY}th "
                                    "bootstrap replicate; probabilities recomputed with einsum (no BLAS)",
            "warnings": "RuntimeWarnings ending 'encountered in matmul' are silenced around fit and predict "
                        "(NumPy 2.0 with Apple Accelerate flags them on ordinary finite products)",
        },
        "split_flash": {**split_description, "spearman_matrix_odd_half": spearman_matrix(split)},
        "stratified": stratified(frame),
        "non_reversal_share": non_reversal_share(frame),
        "robustness": robustness(frame, arrays),
    }
    timing = {"bootstrap_main_outcomes_seconds": round(seconds_main, 1),
              "bootstrap_split_flash_seconds": round(seconds_split, 1)}
    return block, frame, arrays, timing


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--replicates", type=int, default=N_BOOTSTRAP)
    parser.add_argument("--output", type=Path, default=DIGEST)
    parser.add_argument("--system-decoders", nargs="*", default=list(SYSTEM_DECODERS))
    parser.add_argument("--compare-system-with", type=Path, default=None,
                        help="an earlier measure_comparison digest whose system_copy_spelling must match exactly")
    args = parser.parse_args()
    started = time.time()
    headline = json.loads(VALIDITY_DIGEST.read_text())["headline_decoder"]
    priors = pd.read_parquet(INTERMEDIATE / "priors.parquet")

    logistic, logistic_frame, logistic_arrays, logistic_timing = decoder_block(
        "logistic", priors, args.replicates, args.workers)
    headline_block, _, _, headline_timing = decoder_block(headline, priors, args.replicates, args.workers)
    _log("system-level table")
    system_started = time.time()
    system_rows = system_copy_spelling(args.workers, tuple(args.system_decoders))
    system_seconds = time.time() - system_started
    checks = (stored_digest_checks(logistic_frame, logistic_arrays, system_rows)
              if "logistic" in args.system_decoders else {})
    if args.compare_system_with is not None:
        checks["system_copy_spelling_identical_to_earlier_digest"] = system_rows_match(
            system_rows, args.compare_system_with)

    import scipy
    import sklearn

    inputs = sorted({selections_path(name).name for name in set(args.system_decoders) | {"logistic", headline}}
                    | {"priors.parquet", "flash_logistic.parquet", f"flash_{headline}.parquet"})
    digest = {
        "description": "The neural contribution fraction set beside simpler per-selection signals",
        **code_provenance(),
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                        "scipy": scipy.__version__, "scikit_learn": sklearn.__version__,
                        "machine": platform.machine()},
        "inputs_sha256": {name: sha256_file(INTERMEDIATE / name) for name in inputs},
        "basis": {"prior_model": PRIMARY_PRIOR, "beta": 1.0,
                  "calibration": "held-out per-source temperatures, participant-grouped 5 folds, seed 0"},
        "bootstrap": {"replicates": args.replicates, "seed": SEED, "cluster": CLUSTER,
                      "draws": "run_stats.cluster_bootstrap draws (same generator and order)",
                      "cv_in_replicate": "grouped CV refitted in every replicate; fold seed = seed + replicate; "
                                         "copies of a participant drawn more than once share one fold",
                      "workers": args.workers},
        "definitions": {
            "signals": list(SIGNAL_NAMES),
            "simple_set": list(SIMPLE_SET),
            "concern_sign": CONCERN_SIGN,
            "single_signal_scoring": "AUROC and AUPRC of concern_sign * signal (fixed direction; "
                                     "below 0.5 means the signal points the other way)",
            "cv_auroc": "pooled out-of-fold AUROC, standardized features, LogisticRegression(C=1, "
                        "max_iter=1000), StratifiedGroupKFold(5, shuffle, seed 0) by participant",
            "neural_support": "calibrated neural probability of the fused argmax (the emitted symbol)",
            "reversal_margin": "neural top probability minus neural_support when the argmaxes differ, else 0",
            "fused_error": "fused argmax differs from the intended symbol",
            SPLIT_OUTCOME: "signals from the second, fourth, ... sequences (sequence_index odd) of usable "
                           "flashes, calibrated and fused with the reference prior; outcome = neural argmax "
                           "over the first, third, ... sequences differs from that fused emission; selections "
                           "with an empty half or an exact top-two tie in the even half are left out",
            "non_reversal_share": "selection-level sums; flag threshold prior_share >= 0.10",
            "stratified": "descriptive; selection-level rates per cell. Phantom agreement and prior capture "
                          "both require a reversal, so a within-decile contrast in them tracks the reversal "
                          "rate, which disagreement already flags",
            "robustness": "per-selection Spearman and top-decile Jaccard against calibrated KL at beta 1; "
                          "concentration = share of summed prior share in the top 10% of selections",
            "system_copy_spelling": "calibrated basis per (decoder, prior); participant-weighted means; "
                                    "reversal = fused argmax differs from neural argmax; accuracy_gain = "
                                    "fused minus neural accuracy",
        },
        **{key: logistic[key] for key in logistic if key != "decoder"},
        "headline_decoder": headline,
        "headline_block": headline_block,
        "system_copy_spelling": system_rows,
        "system_copy_spelling_summary": _system_summary(system_rows),
        "checks": checks,
        "runtime": {"logistic": logistic_timing, headline: headline_timing,
                    "system_copy_spelling_seconds": round(system_seconds, 1)},
    }
    digest["seconds"] = round(time.time() - started, 1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(_clean(digest), indent=2, allow_nan=False) + "\n")
    _log(f"wrote {args.output} in {digest['seconds']} s")


if __name__ == "__main__":
    main()
