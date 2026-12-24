"""Calibration sensitivity of the source attribution, and the Holm-adjusted headline tests.

Two blocks of output/ncf_headlines_digest.json.

holm: the three headline questions of the construct-validity analysis, each with its estimate, its interval and the
raw two-sided bootstrap p that enters the family; Holm's step-down adjustment is applied across these three only.
Every p, estimate and interval is read from the digest that holds it, never typed here:
- Q1, ncf_intervention_digest: the cross-fitted partial Spearman correlation of the prior share with the dual-source
  intervention difference given the conventional summaries (swlda8, static selections). The p is the refit check's
  (residual models refitted inside 200 replicates), the interval beside it is the refit interval; the fixed-model
  interval, which holds the residual models fixed, is recorded as a lower bound on the width.
- Q2, stopping_arms_digest: the accuracy difference between the commit rule that adds the prior share and the one that
  does not, under a misleading context (unweighted commit models on the extended threshold grid). The p is the refit
  check's.
- Q3, stopping_arms_digest: the accuracy difference between the rule that waits for the neural and fused argmaxes to
  agree and the rule that adds the prior share, same setting; no fitted model, so the p is the bootstrap p.

calibration_sensitivity: the held-out temperature of each source is multiplied by 0.8 or 1.25, the two sources
independently (four combinations), for the headline decoder (swlda8) and the logistic decoder, reference prior
(Qwen/Qwen2.5-32B) at beta 1. The temperatures are not refitted at the scaled values. Per combination:
- the co-primary estimates, prior share (1 - NCF) and phantom agreement, participant-weighted with participant-cluster
  bootstrap intervals (decoder_ladder's computation);
- the Spearman correlation of per-selection NCF with the unscaled primary's, over selections where both are defined;
- the single-signal AUROCs of the prior share, neural confidence (top probability), neural entropy and disagreement for
  the four outcomes of measure_comparison, and their contrasts with the prior share, with the same bootstrap draws.
The unscaled primary is rebuilt first and must reproduce decoder_ladder_digest and measure_comparison_digest exactly,
or the run stops without writing the digest.

Intervals use run_stats.cluster_bootstrap's participant draws (2,000 replicates, seed 20260726). Writes
output/ncf_headlines_digest.json.

Usage: python scripts/ncf_headlines.py [--workers 2] [--replicates 2000] [--output path]
"""

from __future__ import annotations

import os

THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
for _name in THREAD_VARIABLES:
    os.environ.setdefault(_name, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import platform  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from contextlib import contextmanager  # noqa: E402
from datetime import datetime  # noqa: E402
from pathlib import Path  # noqa: E402
from zoneinfo import ZoneInfo  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "scripts"))

import authorship.calibration as calibration  # noqa: E402
from authorship.calibration import apply_temperature  # noqa: E402
from authorship.measures import CONCERN_SIGN  # noqa: E402
from decoder_validity import _clean, code_sha  # noqa: E402
from authorship.provenance import sha256_file  # noqa: E402
from measure_comparison import (  # noqa: E402
    ADDED,
    KEY_COLUMNS,
    N_FOLDS,
    OUTCOMES,
    SPLIT_OUTCOME,
    VALIDITY_DIGEST,
    _calibrated_signal_frame,
    _interval,
    _load_selections,
    _stack,
    split_flash_frame,
)
from ncf_measurement import single_signal_draws  # noqa: E402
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
)

DIGEST = OUTPUT / "ncf_headlines_digest.json"
DIGESTS = PROJECT / "results" / "digests"
LADDER_DIGEST = DIGESTS / "decoder_ladder_digest.json"
MEASURE_DIGEST = DIGESTS / "measure_comparison_digest.json"
INTERVENTION_DIGEST = DIGESTS / "ncf_intervention_digest.json"
STOPPING_DIGEST = DIGESTS / "stopping_arms_digest.json"
CODE_FILES = ("scripts/ncf_headlines.py",)

DECODERS = ("swlda8", "logistic")
HEADLINE = "swlda8"
SCALES = (0.8, 1.25)
COMBINATIONS = tuple((neural, prior) for neural in SCALES for prior in SCALES)
SIGNALS = ("neural_top_p", "neural_entropy_bits", "disagreement", ADDED)
SIGNAL_SIGN = {name: CONCERN_SIGN[name] for name in SIGNALS}
CONTRAST_SIGNALS = tuple(name for name in SIGNALS if name != ADDED)
ALL_OUTCOMES = OUTCOMES + (SPLIT_OUTCOME,)
INTERVAL_FIELDS = ("estimate", "ci_low", "ci_high", "bootstrap_replicates")
ALPHA = 0.05
MAX_WORKERS = 2

HOLM_SOURCES = {
    "Q1": {
        "digest": "ncf_intervention_digest",
        "p": ("by_decoder", HEADLINE, "q1", "refit_check", "refit_two_sided_p"),
        "interval": ("by_decoder", HEADLINE, "q1", "refit_check", "refit_percentile_interval"),
        "fixed_model_interval": ("by_decoder", HEADLINE, "q1", "oriented_rho_interval"),
        "describe": ("by_decoder", HEADLINE, "q1"),
        "description_keys": ("statistic", "n_selections", "n_participants"),
    },
    "Q2": {
        "digest": "stopping_arms_digest",
        "p": ("headlines", "Q2", "holm_input", "p_two_sided"),
        "interval": ("headlines", "Q2", "refit_check"),
        "fixed_model_interval": ("headlines", "Q2"),
        "describe": ("headlines", "Q2"),
        "description_keys": ("contrast", "prior", "decoder", "scope", "metric", "model", "scheme"),
    },
    "Q3": {
        "digest": "stopping_arms_digest",
        "p": ("headlines", "Q3", "holm_input", "p_two_sided"),
        "interval": ("headlines", "Q3"),
        "fixed_model_interval": None,
        "describe": ("headlines", "Q3"),
        "description_keys": ("contrast", "prior", "decoder", "scope", "metric", "scheme"),
    },
}

DEFINITIONS = {
    "holm": "Holm's step-down adjustment across the three headline questions (Q1, Q2, Q3) only: with the p values "
            "sorted ascending, adjusted p(i) = max over j <= i of min(1, (m - j + 1) p(j)), m = 3; every other "
            "result in this digest is an estimate with its interval",
    "holm_inputs": "each raw two-sided bootstrap p is read from the digest that holds it (paths in "
                   "holm.tests.<Q>.source); where a headline carries a check that refits its fitted models inside "
                   "the replicates, that check's p is the one entering the family, with the interval beside it "
                   "from the same check; the interval with the fitted models held fixed is recorded as "
                   "fixed_model_interval",
    "temperature_scaling": "the held-out temperature T of a source in each calibration fold (fitted on the other "
                           "folds' participants) is multiplied by the scale s, so the calibrated posterior is "
                           "p^(1 / (s T)) renormalized and floored at 1e-12, as authorship.calibration; s < 1 "
                           "sharpens a source and s > 1 flattens it; the neural and prior scales are crossed "
                           "(0.8 and 1.25 each), four combinations; temperatures are not refitted at the scaled "
                           "values; the unscaled primary is s = 1 for both",
    "scaling_check": "each scaled frame is checked against the unscaled primary and the run stops on any "
                     "difference: every row's temperatures are the primary's times the scales; the raw posteriors "
                     "are unchanged; every calibrated posterior is rebuilt from the scaled temperatures; the key "
                     "columns and participants equal the primary's, so the per-selection NCF of the two frames pair "
                     "by position; and the split-flash frame's odd-half fold temperatures are the primary split's "
                     "times the same scales, in the same folds",
    "co_primary": "prior share = 1 - NCF and phantom agreement, participant-weighted (run_stats.participant_mean), "
                  "participant-cluster bootstrap (run_stats.cluster_bootstrap), decoder_ladder's computation on "
                  "the full cohort; NCF is undefined (missing, never 0 or 1) when both divergence terms are "
                  "<= 1e-12, those selections leave a participant's mean and are counted in n_ncf_missing",
    "spearman_ncf_with_unscaled": "Spearman correlation of per-selection NCF with the unscaled primary's NCF over "
                                  "selections where both are defined (counts of the others given); interval: "
                                  "participant-cluster bootstrap",
    "auroc": "AUROC of sign * signal for each outcome, signs as measure_comparison (neural_top_p -1, "
             "neural_entropy_bits +1, disagreement +1, prior_share +1), same participant draws and row order as "
             "measure_comparison's single-signal draws; auroc_minus_prior_share = AUROC of the signal minus "
             "AUROC of the prior share (positive: the signal separates the outcome better); selections with an "
             "undefined prior share are dropped and counted; neural confidence is neural_top_p",
    "outcomes": "fused_error (the fused emission is not the target character), prior_capture, "
                "phantom_agreement, and split_flash_contradiction (label-free; signals from the odd sequences "
                "of usable flashes, outcome = the even-sequence neural argmax differs from the odd-sequence "
                "fused emission), as measure_comparison; the split-flash frame is rebuilt at each scale with "
                "that scale's temperatures fitted on the odd-sequence posteriors",
}


def _log(message: str) -> None:
    stamp = datetime.now(ZoneInfo("America/New_York")).strftime("%H:%M:%S %Z")
    print(f"[{stamp}] {message}", flush=True)


# ---------------------------------------------------------------- Holm


def holm_adjust(p_values) -> list[float]:
    """Holm's step-down adjusted p values, in the order of the input. A missing p is an error, not a 0."""
    values = []
    for p in p_values:
        if p is None or isinstance(p, bool) or not math.isfinite(float(p)) or not 0.0 <= float(p) <= 1.0:
            raise ValueError(f"p value must be a number in [0, 1], got {p!r}")
        values.append(float(p))
    m = len(values)
    order = sorted(range(m), key=lambda index: values[index])
    adjusted = [0.0] * m
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (m - rank) * values[index]))
        adjusted[index] = running
    return adjusted


def _at(digest: dict, path: tuple[str, ...]):
    node = digest
    for key in path:
        if not isinstance(node, dict) or key not in node:
            raise KeyError(f"{'.'.join(path)} (missing at {key!r})")
        node = node[key]
    return node


def _interval_of(block: dict) -> dict[str, float]:
    return {key: block[key] for key in INTERVAL_FIELDS if key in block}


def holm_block(intervention: dict, stopping: dict) -> dict[str, object]:
    digests = {"ncf_intervention_digest": intervention, "stopping_arms_digest": stopping}
    raw, tests = [], {}
    for question, source in HOLM_SOURCES.items():
        digest = digests[source["digest"]]
        p = _at(digest, source["p"])
        interval = _at(digest, source["interval"])
        raw.append(p)
        replicates = interval.get("bootstrap_replicates", interval.get("n_replicates"))
        entry = {
            "description": {key: value for key, value in _at(digest, source["describe"]).items()
                            if key in source["description_keys"]},
            "estimate": interval["estimate"],
            "ci_low": interval["ci_low"],
            "ci_high": interval["ci_high"],
            "interval_replicates": replicates,
            "raw_two_sided_p": p,
            "source": {"p": ".".join((source["digest"],) + source["p"]),
                       "interval": ".".join((source["digest"],) + source["interval"])},
        }
        if source["fixed_model_interval"] is not None:
            entry["fixed_model_interval"] = _interval_of(_at(digest, source["fixed_model_interval"]))
            entry["source"]["fixed_model_interval"] = ".".join((source["digest"],) + source["fixed_model_interval"])
        tests[question] = entry
    for question, adjusted in zip(HOLM_SOURCES, holm_adjust(raw)):
        tests[question]["holm_adjusted_p"] = adjusted
    return {
        "method": "Holm step-down across the three headline questions",
        "family": list(HOLM_SOURCES),
        "family_size": len(HOLM_SOURCES),
        "alpha": ALPHA,
        "tests": tests,
        "n_adjusted_p_below_alpha": int(sum(test["holm_adjusted_p"] < ALPHA for test in tests.values())),
    }


# ---------------------------------------------------------------- temperature scaling


def rescale_calibrated(calibrated: pd.DataFrame, neural_scale: float, prior_scale: float) -> pd.DataFrame:
    """Re-apply each row's own held-out temperature, multiplied by the scale, to its raw posteriors."""
    neural = _stack(calibrated["p_neural"])
    prior = _stack(calibrated["p_lm"])
    t_neural = calibrated["t_neural_used"].to_numpy(dtype=float) * neural_scale
    t_prior = calibrated["t_lm_used"].to_numpy(dtype=float) * prior_scale
    out = calibrated.copy()
    out["p_neural_calibrated"] = [apply_temperature(row, t) for row, t in zip(neural, t_neural)]
    out["p_lm_calibrated"] = [apply_temperature(row, t) for row, t in zip(prior, t_prior)]
    out["t_neural_used"] = t_neural
    out["t_lm_used"] = t_prior
    out.attrs["fold_temperatures"] = [
        {"t_neural": fold["t_neural"] * neural_scale, "t_lm": fold["t_lm"] * prior_scale,
         "n_held_out": fold["n_held_out"]}
        for fold in calibrated.attrs.get("fold_temperatures", [])
    ]
    return out


@contextmanager
def scaled_temperatures(neural_scale: float, prior_scale: float):
    """Inside the block, authorship.calibration.calibrated_fusion_frame returns the calibrated posteriors with each
    source's held-out temperature multiplied by its scale. run_stats.calibrated_attribution_frame looks the function
    up at call time, so measure_comparison's own frame builders run unchanged. Scales of 1 patch nothing."""
    original = calibration.calibrated_fusion_frame
    if neural_scale == 1.0 and prior_scale == 1.0:
        yield
        return

    def scaled(frame, group_column, n_folds=5, seed=0):
        return rescale_calibrated(original(frame, group_column, n_folds=n_folds, seed=seed),
                                  neural_scale, prior_scale)

    calibration.calibrated_fusion_frame = scaled
    try:
        yield
    finally:
        calibration.calibrated_fusion_frame = original


def combination_key(neural_scale: float, prior_scale: float) -> str:
    return f"neural_{neural_scale:g}_prior_{prior_scale:g}"


def build_frames(decoder: str, priors: pd.DataFrame, neural_scale: float, prior_scale: float) -> dict[str, object]:
    """measure_comparison's reference and split-flash frames (and the calibrated frame with NCF) at the scales."""
    selections = _load_selections(decoder)
    with scaled_temperatures(neural_scale, prior_scale):
        frame = full_prior_frame(selections, priors, PRIMARY_PRIOR, extra_columns=tuple(KEY_COLUMNS))
        calibrated = calibrated_attribution_frame(frame, group_column=CLUSTER, n_folds=N_FOLDS, seed=0)
        signals = _calibrated_signal_frame(calibrated)
        split, description = split_flash_frame(decoder, selections, priors)
    return {"neural_scale": neural_scale, "prior_scale": prior_scale, "calibrated": calibrated,
            "signals": signals, "split": split, "split_description": description,
            "fold_temperatures": calibrated.attrs.get("fold_temperatures", [])}


def scaling_check(frames: dict, primary: dict) -> dict[str, object]:
    """The scaled frames are the primary's with the temperatures multiplied, nothing else changed.

    Main frame: every row's temperatures are the primary's times the scales, the raw posteriors are untouched, every
    calibrated posterior is rebuilt from the scaled temperatures, and the rows are the primary's rows (the key
    columns and participants agree), so the per-selection NCF of the two frames pair by position. Split-flash frame:
    the odd-half fold temperatures (fitted on the odd-sequence posteriors, then scaled) are the primary split's times
    the same scales, in the same folds. Any other result stops the run.
    """
    scaled, base = frames["calibrated"], primary["calibrated"]
    if len(scaled) != len(base):
        raise RuntimeError(f"scaled frame has {len(scaled)} rows, the primary {len(base)}")
    aligned = all(np.array_equal(scaled[column].to_numpy(), base[column].to_numpy())
                  for column in list(KEY_COLUMNS) + [CLUSTER])
    split_scaled = frames["split_description"]["odd_half_fold_temperatures"]
    split_base = primary["split_description"]["odd_half_fold_temperatures"]
    split_folds_match = bool(len(split_scaled) == len(split_base) > 0 and all(
        a["n_held_out"] == b["n_held_out"] for a, b in zip(split_scaled, split_base)))
    split_neural = np.array([a["t_neural"] / b["t_neural"] for a, b in zip(split_scaled, split_base)]
                            ) if split_folds_match else np.empty(0)
    split_prior = np.array([a["t_lm"] / b["t_lm"] for a, b in zip(split_scaled, split_base)]
                           ) if split_folds_match else np.empty(0)
    ratio_neural = scaled["t_neural_used"].to_numpy() / base["t_neural_used"].to_numpy()
    ratio_prior = scaled["t_lm_used"].to_numpy() / base["t_lm_used"].to_numpy()
    raw_unchanged = (np.array_equal(_stack(scaled["p_neural"]), _stack(base["p_neural"]))
                     and np.array_equal(_stack(scaled["p_lm"]), _stack(base["p_lm"])))
    neural = _stack(scaled["p_neural"])
    prior = _stack(scaled["p_lm"])
    rebuilt = all(
        np.array_equal(scaled["p_neural_calibrated"].iloc[row],
                       apply_temperature(neural[row], scaled["t_neural_used"].iloc[row]))
        and np.array_equal(scaled["p_lm_calibrated"].iloc[row],
                           apply_temperature(prior[row], scaled["t_lm_used"].iloc[row]))
        for row in range(len(scaled)))
    check = {
        "neural_temperature_ratio_min_max": [float(ratio_neural.min()), float(ratio_neural.max())],
        "prior_temperature_ratio_min_max": [float(ratio_prior.min()), float(ratio_prior.max())],
        "raw_posteriors_unchanged": bool(raw_unchanged),
        "calibrated_rows_rebuilt_from_scaled_temperatures": bool(rebuilt),
        "rows_aligned_with_primary": bool(aligned),
        "split_flash_folds_match_primary_split": split_folds_match,
        "split_flash_neural_temperature_ratio_min_max": (
            [float(split_neural.min()), float(split_neural.max())] if split_neural.size else None),
        "split_flash_prior_temperature_ratio_min_max": (
            [float(split_prior.min()), float(split_prior.max())] if split_prior.size else None),
    }
    wanted = (frames["neural_scale"], frames["prior_scale"])
    ok = (np.allclose(ratio_neural, wanted[0], rtol=0, atol=1e-12)
          and np.allclose(ratio_prior, wanted[1], rtol=0, atol=1e-12) and raw_unchanged and rebuilt
          and aligned and split_folds_match
          and np.allclose(split_neural, wanted[0], rtol=0, atol=1e-12)
          and np.allclose(split_prior, wanted[1], rtol=0, atol=1e-12))
    if not ok:
        raise RuntimeError(f"scaled frame does not match scales {wanted}: {check}")
    return check


# ---------------------------------------------------------------- per-scenario statistics


def co_primary_block(calibrated: pd.DataFrame, n_replicates: int) -> dict[str, object]:
    """Prior share (1 - NCF) and phantom agreement, as decoder_ladder's outcome_block computes them."""
    ncf = calibrated["ncf"].to_numpy(dtype=float)
    data = pd.DataFrame({
        CLUSTER: calibrated[CLUSTER].to_numpy(),
        "prior_share": 1.0 - ncf,
        "phantom_agreement": calibrated["phantom_agreement"].to_numpy(),
    })
    block: dict[str, object] = {}
    for name in ("prior_share", "phantom_agreement"):
        result = cluster_bootstrap(data, lambda sample, column=name: participant_mean(sample, column),
                                   n_replicates=n_replicates, seed=SEED)
        block[name] = {key: value for key, value in result.items() if not key.startswith("_")}
    block["n_selections"] = int(len(data))
    block["n_participants"] = int(data[CLUSTER].nunique())
    block["n_ncf_missing"] = int(np.isnan(ncf).sum())
    return block


def ncf_spearman(ncf, primary_ncf, clusters, n_replicates: int) -> dict[str, object]:
    """Spearman correlation of NCF with the primary's NCF over the selections where both are defined.

    The two NCF arrays and the participant labels must be row-aligned and are paired by position: element i of each
    is the same selection. build_frames makes every scale's frame from the same selections in the same order, and
    scaling_check verifies that the key columns and participants of the scaled frame equal the primary's; here only
    the lengths can be checked, and unequal lengths stop the run.
    """
    scaled = np.asarray(ncf, dtype=float)
    primary = np.asarray(primary_ncf, dtype=float)
    if not len(scaled) == len(primary) == len(clusters):
        raise ValueError(f"ncf ({len(scaled)}), primary_ncf ({len(primary)}) and clusters ({len(clusters)}) must be "
                         "row-aligned and of equal length")
    data = pd.DataFrame({CLUSTER: np.asarray(clusters), "scaled": scaled, "primary": primary})

    def statistic(sample: pd.DataFrame) -> float:
        a, b = sample["scaled"].to_numpy(), sample["primary"].to_numpy()
        both = np.isfinite(a) & np.isfinite(b)
        return float(spearmanr(a[both], b[both]).correlation)

    result = cluster_bootstrap(data, statistic, n_replicates=n_replicates, seed=SEED)
    both = np.isfinite(scaled) & np.isfinite(primary)
    return {
        **{key: value for key, value in result.items() if not key.startswith("_")},
        "n_pairs": int(both.sum()),
        "n_missing_in_scaled": int(np.isnan(scaled).sum()),
        "n_missing_in_primary": int(np.isnan(primary).sum()),
        "n_missing_in_either": int((~both).sum()),
    }


def auroc_contrasts(frame: pd.DataFrame, outcomes, n_replicates: int, seed: int = SEED) -> dict[str, object]:
    """Single-signal AUROC, AUPRC and contrast with the prior share for each outcome (measure_comparison's
    single-signal machinery); selections with an undefined prior share are left out and counted."""
    usable = frame[np.isfinite(frame[ADDED].to_numpy(dtype=float))].reset_index(drop=True)
    n_dropped = int(len(frame) - len(usable))
    draws = single_signal_draws(usable, SIGNAL_SIGN, outcomes, n_replicates, seed)
    result = {}
    for outcome in outcomes:
        y = usable[outcome].to_numpy(dtype=int)
        point = {name: float(roc_auc_score(y, sign * usable[name].to_numpy(dtype=float)))
                 for name, sign in SIGNAL_SIGN.items()}
        block = {}
        for name, sign in SIGNAL_SIGN.items():
            entry = {"auroc": _interval(draws[outcome][name], point[name]),
                     "auprc": float(average_precision_score(y, sign * usable[name].to_numpy(dtype=float)))}
            if name != ADDED:
                entry["auroc_minus_prior_share"] = _interval(
                    draws[outcome][name] - draws[outcome][ADDED], point[name] - point[ADDED])
            block[name] = entry
        result[outcome] = {"n": int(len(usable)), "n_positive": int(y.sum()),
                           "n_dropped_missing_prior_share": n_dropped, "single_signal": block}
    return result


def scenario_block(frames: dict, primary_ncf, n_replicates: int) -> dict[str, object]:
    calibrated = frames["calibrated"]
    block: dict[str, object] = {
        "neural_scale": frames["neural_scale"],
        "prior_scale": frames["prior_scale"],
        "fold_temperatures": frames["fold_temperatures"],
        "co_primary": co_primary_block(calibrated, n_replicates),
    }
    if primary_ncf is not None:
        block["spearman_ncf_with_unscaled"] = ncf_spearman(
            calibrated["ncf"].to_numpy(dtype=float), primary_ncf, calibrated[CLUSTER].to_numpy(), n_replicates)
    block["auroc"] = {**auroc_contrasts(frames["signals"], OUTCOMES, n_replicates),
                      **auroc_contrasts(frames["split"], (SPLIT_OUTCOME,), n_replicates)}
    block["split_flash"] = frames["split_description"]
    return block


# ---------------------------------------------------------------- reproduction of the stored digests


def _compare(mine, stored, path: str, counter: dict, intervals: bool = True) -> None:
    """Exact comparison of every leaf of stored (a stored digest node) with mine; mismatches are listed."""
    if isinstance(stored, dict):
        for key, value in stored.items():
            if key not in mine:
                counter["mismatches"].append(f"{path}.{key} (absent)")
                counter["n"] += 1
                continue
            _compare(mine[key], value, f"{path}.{key}", counter, intervals)
    elif isinstance(stored, list):
        if not isinstance(mine, list) or len(mine) != len(stored):
            counter["mismatches"].append(f"{path} (length)")
            counter["n"] += 1
            return
        for index, (a, b) in enumerate(zip(mine, stored)):
            _compare(a, b, f"{path}[{index}]", counter, intervals)
    else:
        if not intervals and path.rsplit(".", 1)[-1] in ("ci_low", "ci_high", "bootstrap_replicates"):
            return
        counter["n"] += 1
        if mine != stored:
            counter["mismatches"].append(f"{path}: {mine!r} != {stored!r}")


def reproduction_check(decoder: str, block: dict, ladder: dict, measure: dict, intervals: bool = True) -> dict:
    """The unscaled scenario against decoder_ladder_digest (co-primary estimates, fold temperatures) and
    measure_comparison_digest (single-signal AUROCs, AUPRCs, contrasts, counts): every value equal, or a
    RuntimeError. With intervals=False only the point values are compared (fewer replicates than the digests)."""
    mine = json.loads(json.dumps(_clean(block), allow_nan=False))
    reference = ladder["by_decoder"][decoder]["strata"]["full"]["reference_prior"]
    source = measure if decoder == "logistic" else measure["headline_block"]
    if source.get("decoder", decoder) != decoder:
        raise RuntimeError(f"measure_comparison block is for {source.get('decoder')}, not {decoder}")
    counter = {"n": 0, "mismatches": []}
    stored_co_primary = {
        "prior_share": reference["prior_share"], "phantom_agreement": reference["phantom_agreement"],
        "n_selections": reference["n_selections"], "n_participants": reference["n_participants"],
        "n_ncf_missing": source["n_prior_share_missing"],
    }
    _compare(mine["co_primary"], stored_co_primary, "co_primary", counter, intervals)
    if "fold_temperatures" in mine:
        stored_folds = ladder["by_decoder"][decoder]["priors"][PRIMARY_PRIOR]["fold_temperatures"]
        _compare(mine["fold_temperatures"], stored_folds, "fold_temperatures", counter, intervals)
    for outcome, entry in mine["auroc"].items():
        stored = source["discrimination"][outcome]
        wanted = {key: stored[key] for key in ("n", "n_positive", "n_dropped_missing_prior_share")}
        wanted["single_signal"] = {
            name: {key: value for key, value in stored["single_signal"][name].items()
                   if key in ("auroc", "auprc", "auroc_minus_prior_share")}
            for name in SIGNAL_SIGN}
        _compare(entry, wanted, f"auroc.{outcome}", counter, intervals)
    if "split_flash" in mine:
        stored_split = {key: value for key, value in source["split_flash"].items() if key in mine["split_flash"]}
        _compare(mine["split_flash"], stored_split, "split_flash", counter, intervals)
    if counter["mismatches"]:
        raise RuntimeError(f"{decoder}: the unscaled primary differs from the stored digests in "
                           f"{len(counter['mismatches'])} values: {counter['mismatches'][:10]}")
    return {"n_values_compared": counter["n"], "n_mismatches": 0, "intervals_compared": bool(intervals),
            "compared_with": [LADDER_DIGEST.name, MEASURE_DIGEST.name]}


# ---------------------------------------------------------------- one decoder


def decoder_task(decoder: str, n_replicates: int) -> tuple[str, dict[str, object]]:
    started = time.time()
    priors = pd.read_parquet(INTERMEDIATE / "priors.parquet")
    ladder = json.loads(LADDER_DIGEST.read_text())
    measure = json.loads(MEASURE_DIGEST.read_text())
    _log(f"{decoder}: unscaled primary")
    primary = build_frames(decoder, priors, 1.0, 1.0)
    unscaled = scenario_block(primary, None, n_replicates)
    reproduction = reproduction_check(decoder, unscaled, ladder, measure, intervals=n_replicates == N_BOOTSTRAP)
    _log(f"{decoder}: unscaled primary reproduces the stored digests ({reproduction['n_values_compared']} values)")
    primary_ncf = primary["calibrated"]["ncf"].to_numpy(dtype=float)
    combinations, scaling = {}, {}
    for neural_scale, prior_scale in COMBINATIONS:
        key = combination_key(neural_scale, prior_scale)
        frames = build_frames(decoder, priors, neural_scale, prior_scale)
        scaling[key] = scaling_check(frames, primary)
        combinations[key] = scenario_block(frames, primary_ncf, n_replicates)
        _log(f"{decoder}: {key} done ({time.time() - started:.0f} s)")
    return decoder, {"unscaled": unscaled, "combinations": combinations,
                     "checks": {"unscaled_reproduces_stored_digests": reproduction, "scaling_applied": scaling},
                     "seconds": round(time.time() - started, 1)}


def _excludes_zero(interval: dict) -> bool:
    return bool(interval["ci_low"] > 0 or interval["ci_high"] < 0)


def sensitivity_summary(by_decoder: dict) -> dict[str, object]:
    """Ranges across the four combinations, and how many AUROC contrasts change sign or change whether their
    interval excludes 0 relative to the unscaled primary."""
    summary = {}
    for decoder, block in by_decoder.items():
        combos = list(block["combinations"].values())
        unscaled = block["unscaled"]
        changed_sign = changed_excludes = cells = 0
        for combo in combos:
            for outcome in ALL_OUTCOMES:
                for signal in CONTRAST_SIGNALS:
                    mine = combo["auroc"][outcome]["single_signal"][signal]["auroc_minus_prior_share"]
                    base = unscaled["auroc"][outcome]["single_signal"][signal]["auroc_minus_prior_share"]
                    cells += 1
                    changed_sign += int(np.sign(mine["estimate"]) != np.sign(base["estimate"]))
                    changed_excludes += int(_excludes_zero(mine) != _excludes_zero(base))

        def span(values):
            return [float(min(values)), float(max(values))]

        summary[decoder] = {
            "n_combinations": len(combos),
            "prior_share_estimate_min_max": span([c["co_primary"]["prior_share"]["estimate"] for c in combos]),
            "phantom_agreement_estimate_min_max": span(
                [c["co_primary"]["phantom_agreement"]["estimate"] for c in combos]),
            "unscaled_prior_share_estimate": unscaled["co_primary"]["prior_share"]["estimate"],
            "unscaled_phantom_agreement_estimate": unscaled["co_primary"]["phantom_agreement"]["estimate"],
            "spearman_ncf_with_unscaled_min_max": span(
                [c["spearman_ncf_with_unscaled"]["estimate"] for c in combos]),
            "n_ncf_missing_max": int(max(c["co_primary"]["n_ncf_missing"] for c in combos)),
            "auroc_contrasts": {
                "n_contrasts": cells,
                "contrast": "AUROC of neural confidence, neural entropy or disagreement minus AUROC of the prior "
                            "share, for each of the four outcomes, in each combination",
                "n_sign_differs_from_unscaled": changed_sign,
                "n_interval_excludes_zero_differs_from_unscaled": changed_excludes,
            },
        }
    return summary


# ---------------------------------------------------------------- main


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--workers", type=int, default=MAX_WORKERS)
    parser.add_argument("--replicates", type=int, default=N_BOOTSTRAP)
    parser.add_argument("--output", type=Path, default=DIGEST)
    args = parser.parse_args()
    if not 1 <= args.workers <= MAX_WORKERS:
        raise SystemExit(f"at most {MAX_WORKERS} workers")
    started = time.time()
    headline = json.loads(VALIDITY_DIGEST.read_text())["headline_decoder"]
    if headline != HEADLINE:
        raise RuntimeError(f"decoder_validity_digest names {headline} as headline, expected {HEADLINE}")
    # Provenance is read before the analysis, so it describes the code and inputs that ran.
    inputs = ["selections.parquet", f"selections_{HEADLINE}.parquet", "priors.parquet"] + \
             [f"flash_{decoder}.parquet" for decoder in DECODERS]
    stored = (LADDER_DIGEST, MEASURE_DIGEST, INTERVENTION_DIGEST, STOPPING_DIGEST, VALIDITY_DIGEST)
    provenance = {
        "code_sha": code_sha(),
        "code_files_sha256": {name: sha256_file(PROJECT / name) for name in CODE_FILES},
        "inputs_sha256": {name: sha256_file(INTERMEDIATE / name) for name in inputs},
        "stored_digests_sha256": {path.name: sha256_file(path) for path in stored},
    }
    holm = holm_block(json.loads(INTERVENTION_DIGEST.read_text()), json.loads(STOPPING_DIGEST.read_text()))
    _log(f"Holm: raw {[t['raw_two_sided_p'] for t in holm['tests'].values()]} -> adjusted "
         f"{[t['holm_adjusted_p'] for t in holm['tests'].values()]}")
    if args.workers == 1:
        parts = [decoder_task(decoder, args.replicates) for decoder in DECODERS]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(decoder_task, decoder, args.replicates) for decoder in DECODERS]
            parts = [future.result() for future in futures]
    by_decoder = dict(parts)
    checks = {
        "unscaled_reproduces_stored_digests": {
            "n_values_compared": sum(b["checks"]["unscaled_reproduces_stored_digests"]["n_values_compared"]
                                     for b in by_decoder.values()),
            "n_mismatches": 0,
            "by_decoder": {d: b["checks"]["unscaled_reproduces_stored_digests"] for d, b in by_decoder.items()},
        },
    }

    import scipy
    import sklearn

    ladder_environment = json.loads(LADDER_DIGEST.read_text())["environment"]
    environment = {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                   "scipy": scipy.__version__, "scikit_learn": sklearn.__version__,
                   "machine": platform.machine(),
                   "threads": {name: os.environ.get(name) for name in THREAD_VARIABLES}, "workers": args.workers}
    digest = {
        "description": "Calibration sensitivity of the source attribution (each source's held-out temperature "
                       "scaled by 0.8 and 1.25, independently) and Holm's adjustment across the three headline "
                       "questions of the construct-validity analysis",
        "code_sha": provenance["code_sha"],
        "code_files_sha256": provenance["code_files_sha256"],
        "environment": environment,
        "environment_matches_stored_digests": {
            key: environment[key] == ladder_environment[key]
            for key in ("python", "numpy", "pandas", "scipy", "scikit_learn", "machine")},
        "inputs_sha256": provenance["inputs_sha256"],
        "stored_digests_sha256": provenance["stored_digests_sha256"],
        "basis": f"reference prior {PRIMARY_PRIOR}, held-out per-source calibration (participant-grouped 5 folds, "
                 "seed 0), beta 1",
        "bootstrap": {"replicates": args.replicates, "seed": SEED, "cluster": CLUSTER,
                      "draws": "run_stats.cluster_bootstrap draws (same generator and order)"},
        "decoders": list(DECODERS),
        "headline_decoder": HEADLINE,
        "definitions": DEFINITIONS,
        "holm": holm,
        "calibration_sensitivity": {
            "scales": list(SCALES),
            "combinations": [combination_key(n, p) for n, p in COMBINATIONS],
            "signals": list(SIGNALS),
            "outcomes": list(ALL_OUTCOMES),
            "by_decoder": by_decoder,
            "summary": sensitivity_summary(by_decoder),
            "checks": checks,
        },
    }
    digest["seconds"] = round(time.time() - started, 1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(_clean(digest), indent=2, allow_nan=False) + "\n")
    _log(f"wrote {args.output} in {digest['seconds']} s")


if __name__ == "__main__":
    main()
