"""Two-candidate confirmation scored in correct characters per minute.

For the logistic decoder and the headline decoder of decoder_validity_digest.json, with the reference
prior (Qwen/Qwen2.5-32B) fused at beta 1 after held-out per-source calibration
(run_stats.calibrated_attribution_frame, participant-grouped 5 folds, seed 0) and every recorded
flash used, a selection is flagged by a run-time signal and, when flagged, the user confirms one of
two candidates or rejects both (authorship.confirmation for the cost rules).

Flag signals: low fused top probability, low neural support, high reversal margin and low NCF
(prior share = 1 - NCF) at 5, 10 and 15% target flag rates with held-out thresholds, and
disagreement of the neural and fused argmax symbols at its own rate. Candidate pairs: the two
sources' symbols {fused argmax, neural argmax} and the fused top two. Confirmation cost c in
{0.1, 0.25, 0.5, 1.0} selections; unflagged errors noticed with probability 1.0 or 0.8; confirming
correctly with probability 1.0 or 0.9; reselection accuracy = the participant's fused accuracy.
Outputs per policy and scenario: correct characters per minute against no confirmation, residual
errors and residual prior captures per 100 characters, the share of flagged candidate pairs
holding the intended symbol, and the break-even cost c*. Every setting is reported, including those
that never pay, and per signal the spread (minimum, median, maximum) over the whole grid of settings
is summarized; no setting is singled out. Sensitivities score the same policies with a free deletion
and with the reselection accuracy of the other participants (leave-one-participant-out).

Intervals: participant-cluster bootstrap with run_stats's draws (2,000 replicates, seed 20260726),
all estimates participant-weighted. Reported numbers come from the pinned environment
with single-threaded BLAS.

--strict-nesting scores the same policies with strictly nested calibration: for each outer fold of the flag
thresholds (participants dealt into 5 folds with seed 0) the neural and prior temperatures are fitted on the other
folds' participants only (strict_calibration.nested_temperatures: a training participant's own rows with an inner
cross-fit, the fold's own participants with the temperatures of every training participant), the fold's threshold
is set on its training participants' signals under that calibration, and the fold's participants are scored
under it (strict_decoder_block). It writes confirmation_strict_digest.json and refuses the stored name.

Usage: python scripts/confirmation_time.py [--replicates 2000] [--decoders logistic,swlda8] [--output path]
       [--strict-nesting]
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "scripts"))

from authorship.confirmation import (  # noqa: E402
    BREAK_EVEN_GRID,
    COSTS,
    CONFIRM_PROBABILITIES,
    DELETE_COST,
    FLAG_SIGNALS,
    FOLD_SEED,
    N_FOLDS,
    NOTICE_PROBABILITIES,
    OWN_RATE_SIGNALS,
    PAIRS,
    PAUSE_SECONDS,
    RATE_SIGNALS,
    RATES,
    SECONDS_PER_FLASH,
    bootstrap_weights,
    build_confirmation_frame,
    confirmation_summary,
    flag_threshold_heldout,
    no_confirmation_summary,
    policy_flags,
)
from authorship.calibration import apply_temperature  # noqa: E402
from authorship.confirmation import _fold_of_groups  # noqa: E402
from authorship.grid import symbol_index  # noqa: E402
from authorship.strict_calibration import nested_temperatures  # noqa: E402
from authorship.measures import CONCERN_SIGN, fuse_rows  # noqa: E402
from decoder_validity import _clean, selections_path  # noqa: E402
from authorship.provenance import code_provenance, sha256_file  # noqa: E402
from run_stats import (  # noqa: E402
    CLUSTER,
    INTERMEDIATE,
    N_BOOTSTRAP,
    OUTPUT,
    PRIMARY_PRIOR,
    SEED,
    calibrated_attribution_frame,
    full_prior_frame,
    participant_mean,
)

DIGEST = OUTPUT / "confirmation_digest.json"
STRICT_DIGEST = OUTPUT / "confirmation_strict_digest.json"
VALIDITY_DIGEST = PROJECT / "results" / "digests" / "decoder_validity_digest.json"
LADDER_DIGEST = PROJECT / "results" / "digests" / "decoder_ladder_digest.json"
KEY_COLUMNS = ["relative_path", "trial_number"]
BLAS_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS")
ANCHOR_TOLERANCE = 1e-12
SIGNAL_LABELS = {
    "fused_top_p": "low fused top probability",
    "neural_support": "low neural support (neural probability of the fused argmax)",
    "reversal_margin": "high reversal margin",
    "prior_share": "low NCF (prior share = 1 - NCF)",
    "disagreement": "neural and fused argmax symbols differ",
}
REFERENCE_SCENARIO = (1.0, 1.0)
ZERO_GAP = 1e-9


def _log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def _stack(column: pd.Series) -> np.ndarray:
    return np.stack(column.map(np.asarray).to_numpy())


def _scenario_id(p_notice: float, p_confirm: float) -> str:
    return f"notice_{p_notice}_confirm_{p_confirm}"


def _cost_id(c: float) -> str:
    return f"c_{c}"


def _policy_id(signal: str, rate: float | None, pair: str) -> str:
    return f"{signal}_{'own' if rate is None else int(round(rate * 100))}_{pair}"


def _policy_grid() -> list[tuple[str, float | None]]:
    return [(signal, rate) for signal in RATE_SIGNALS for rate in RATES] + [
        (signal, None) for signal in OWN_RATE_SIGNALS]


# ---------------------------------------------------------------- frames


def _load_selections(decoder: str) -> pd.DataFrame:
    selections = pd.read_parquet(selections_path(decoder))
    baseline = pd.read_parquet(selections_path("logistic"), columns=KEY_COLUMNS)
    if len(selections) != len(baseline) or not (
        selections[KEY_COLUMNS].to_numpy() == baseline[KEY_COLUMNS].to_numpy()
    ).all():
        raise SystemExit(f"selections for {decoder} are not row-aligned to selections.parquet")
    return selections


def _recorded_flashes(selections: pd.DataFrame) -> np.ndarray:
    """Flashes recorded per selection: the used flashes plus those the decoder's artefact rule dropped."""
    return (selections["n_flashes"] + selections["n_flashes_dropped"]).to_numpy(dtype=np.int64)


def check_recorded_flashes(selections: pd.DataFrame) -> dict:
    """The recorded count equals the number of flashes of the stored recording (flash_logistic.parquet)."""
    flashes = pd.read_parquet(INTERMEDIATE / "flash_logistic.parquet", columns=["flash_masks"])
    stored = flashes["flash_masks"].map(len).to_numpy()
    recorded = _recorded_flashes(selections)
    if len(stored) != len(recorded) or not np.array_equal(stored, recorded):
        raise SystemExit("recorded flashes differ from the stored recordings")
    return {"n_selections_checked": int(len(recorded)), "all_equal": True}


def anchor_check(decoder: str, calibrated: pd.DataFrame) -> dict:
    """Participant-weighted outcomes of the calibrated frame against decoder_ladder_digest.json."""
    ladder = json.loads(LADDER_DIGEST.read_text())
    stored = ladder["by_decoder"][decoder]["strata"]["full"]["reference_prior"]
    rows = {}
    for measure in ("ncf", "phantom_agreement", "prior_capture", "neural_correct", "fused_correct"):
        mine = participant_mean(calibrated.assign(**{measure: calibrated[measure].astype(float)}), measure)
        rows[measure] = {"here": mine, "ladder_digest": stored[measure]["estimate"],
                         "abs_difference": abs(mine - stored[measure]["estimate"])}
    worst = max(row["abs_difference"] for row in rows.values())
    return {"values": rows, "max_abs_difference": worst, "tolerance": ANCHOR_TOLERANCE,
            "within_tolerance": bool(worst <= ANCHOR_TOLERANCE)}


def decoder_frame(decoder: str, priors: pd.DataFrame, require_anchors: bool = True) -> tuple[pd.DataFrame, dict]:
    """Per-selection frame of confirmation signals, pairs and outcomes, plus the checks that tie it to the stored outcome frames."""
    selections = _load_selections(decoder)
    raw = full_prior_frame(selections, priors, PRIMARY_PRIOR)
    calibrated = calibrated_attribution_frame(raw, group_column=CLUSTER, n_folds=N_FOLDS, seed=0)
    neural = _stack(calibrated["p_neural_calibrated"])
    prior = _stack(calibrated["p_lm_calibrated"])
    fused = fuse_rows(neural, prior, 1.0)
    recorded = _recorded_flashes(selections)
    frame = build_confirmation_frame(neural, prior, fused, calibrated["target_index"].to_numpy(dtype=int),
                                     calibrated[CLUSTER].to_numpy(), recorded)
    emitted = calibrated["emitted_symbol"].map(symbol_index).to_numpy()
    if not (np.array_equal(frame["fused_index"].to_numpy(), emitted)
            and np.array_equal(frame["fused_correct"].to_numpy(), calibrated["fused_correct"].astype(int).to_numpy())
            and np.array_equal(frame["prior_capture"].to_numpy(), calibrated["prior_capture"].astype(int).to_numpy())
            and np.array_equal(frame["neural_correct"].to_numpy(), calibrated["neural_correct"].astype(int).to_numpy())):
        raise SystemExit(f"{decoder}: the confirmation frame does not reproduce the calibrated attribution frame")
    share = 1.0 - calibrated["ncf"].to_numpy(dtype=float)
    mine = frame["prior_share"].to_numpy()
    finite = np.isfinite(share)
    if not np.array_equal(np.isnan(mine), np.isnan(share)) or np.abs(mine[finite] - share[finite]).max(initial=0.0) > 1e-12:
        raise SystemExit(f"{decoder}: prior share does not reproduce 1 - NCF")
    anchors = anchor_check(decoder, calibrated)
    if require_anchors and not anchors["within_tolerance"]:
        raise SystemExit(f"{decoder}: the calibrated frame does not reproduce decoder_ladder_digest.json "
                         f"(max difference {anchors['max_abs_difference']}); run from the pinned environment")
    seconds = recorded * SECONDS_PER_FLASH + PAUSE_SECONDS
    description = {
        "n_selections": int(len(frame)),
        "n_participants": int(frame[CLUSTER].nunique()),
        "recorded_flashes": {"mean": float(recorded.mean()), "median": float(np.median(recorded)),
                             "min": int(recorded.min()), "max": int(recorded.max())},
        "seconds_per_selection": {"mean": float(seconds.mean()), "median": float(np.median(seconds)),
                                  "min": float(seconds.min()), "max": float(seconds.max())},
        "n_missing_signal": {signal: int(frame[signal].isna().sum()) for signal in FLAG_SIGNALS},
        "outcomes_selection_weighted": {
            "fused_accuracy": float(frame["fused_correct"].mean()),
            "neural_accuracy": float(frame["neural_correct"].mean()),
            "prior_capture": float(frame["prior_capture"].mean()),
            "disagreement": float(frame["disagreement"].mean()),
            "target_in_sources_pair": float(frame["in_pair_sources"].mean()),
            "target_in_fused_top2_pair": float(frame["in_pair_fused_top2"].mean()),
            "sources_pair_one_symbol": float(1.0 - frame["pair_sources_distinct"].mean()),
        },
        "anchors_vs_decoder_ladder_digest": anchors,
    }
    return frame, description


# ---------------------------------------------------------------- policies


def _cost_row(summary: dict) -> dict:
    return {"id": _cost_id(summary["c"]), "c": summary["c"], "cpm": summary["cpm"],
            "cpm_difference": summary["cpm_difference"]}


RESIDUAL_FIELDS = (
    "residual_errors_per_100_no_confirmation",
    "residual_errors_per_100",
    "residual_errors_per_100_difference",
    "residual_prior_captures_per_100_no_confirmation",
    "residual_prior_captures_per_100",
    "residual_prior_captures_per_100_difference",
)


def policy_block(frame: pd.DataFrame, signal: str, rate: float | None, pair: str, flags: np.ndarray,
                 weights, n_replicates: int, delete_cost: float, compact: bool,
                 accuracy_basis: str = "own") -> dict:
    """One flag signal, rate and candidate pair scored in every cost scenario."""
    scenarios, flagged_description = [], None
    for p_notice, p_confirm in itertools.product(NOTICE_PROBABILITIES, CONFIRM_PROBABILITIES):
        by_cost, first = [], None
        for c in COSTS:
            summary = confirmation_summary(
                frame, signal, rate, pair, c, p_notice, p_confirm, n_replicates=n_replicates, seed=SEED,
                delete_cost=delete_cost, flagged=flags, weights=weights, accuracy_basis=accuracy_basis)
            first = first or summary
            by_cost.append(_cost_row(summary))
        flagged_description = flagged_description or first["flagged"]
        scenario = {
            "id": _scenario_id(p_notice, p_confirm),
            "p_notice": p_notice,
            "p_confirm": p_confirm,
            "break_even_c": first["break_even_c"],
            "confirmation_helps_at_zero_cost": first["confirmation_helps_at_zero_cost"],
            "cpm_difference_at_zero_cost": first["cpm_difference_at_zero_cost"],
            "cpm_no_confirmation": first["cpm_no_confirmation"],
            "by_cost": by_cost,
        }
        if not compact:
            # residuals do not depend on the confirmation cost: a flagged selection leaves none
            for field in RESIDUAL_FIELDS:
                scenario[field] = first[field]
        scenarios.append(scenario)
    block = {"id": _policy_id(signal, rate, pair), "flag_signal": signal, "flag_label": SIGNAL_LABELS[signal],
             "rate_target": rate, "pair": pair, "scenarios": scenarios}
    if not compact:
        block["flagged"] = flagged_description
        block["n_unscored_not_flagged"] = first["n_unscored_not_flagged"]
    return block


def fold_thresholds(frame: pd.DataFrame, signal: str, rate: float | None) -> list[float] | None:
    """The held-out thresholds of a rate policy on the signal's own scale (one per fold)."""
    if rate is None:
        return None
    sign = CONCERN_SIGN[signal]
    concern = sign * frame[signal].to_numpy(dtype=float)
    values = np.unique(flag_threshold_heldout(concern, frame[CLUSTER].to_numpy(), rate, N_FOLDS, FOLD_SEED))
    return sorted(float(sign * value) for value in values)


def policies_for(frame: pd.DataFrame, weights, n_replicates: int, delete_cost: float, compact: bool,
                 label: str, accuracy_basis: str = "own", flagger=None, thresholder=None) -> list[dict]:
    """Every policy of the grid scored on ``frame``; ``flagger(signal, rate)`` and ``thresholder(signal, rate)``
    replace the held-out flags and fold thresholds (strict nesting), and default to policy_flags and
    fold_thresholds."""
    blocks = []
    for signal, rate in _policy_grid():
        flags = policy_flags(frame, signal, rate, N_FOLDS, FOLD_SEED) if flagger is None else flagger(signal, rate)
        if compact:
            thresholds = None
        else:
            thresholds = fold_thresholds(frame, signal, rate) if thresholder is None else thresholder(signal, rate)
        for pair in PAIRS:
            block = policy_block(frame, signal, rate, pair, flags, weights, n_replicates, delete_cost, compact,
                                 accuracy_basis)
            if not compact:
                block["fold_thresholds_on_signal_scale"] = thresholds
            blocks.append(block)
        _log(f"{label}: {signal} {rate} done")
    return blocks


def _scenario(policy: dict, scenario_id: str) -> dict:
    return next(s for s in policy["scenarios"] if s["id"] == scenario_id)


def _scenario_ids(policies: list[dict]) -> list[str]:
    return [scenario["id"] for scenario in policies[0]["scenarios"]] if policies else []


def _spread(values) -> dict:
    values = np.asarray(values, dtype=float)
    return {"min": float(values.min()), "median": float(np.median(values)), "max": float(values.max())}


def signal_summary(policies: list[dict], scenario_id: str) -> list[dict]:
    """Per signal, the spread of break-even cost and gain over every rate x pair setting of the grid.

    Reports the minimum, median and maximum of the settings' point estimates (no setting is singled
    out), the number of settings with c* > 0 and with c* >= 1.0, the spread of the characters-per-minute
    difference from no confirmation at each cost, and, for full policy blocks, the spread of residual
    errors and residual prior captures per 100 characters beside the no-confirmation values of the
    scenario. ``settings`` lists every setting's c*.
    """
    rows = []
    for signal in FLAG_SIGNALS:
        members = [p for p in policies if p["flag_signal"] == signal]
        if not members:
            continue
        scenarios = [_scenario(p, scenario_id) for p in members]
        stars = [s["break_even_c"]["estimate"] for s in scenarios]
        row = {
            "id": f"{signal}_{scenario_id}",
            "flag_signal": signal,
            "scenario": scenario_id,
            "n_settings": len(members),
            "break_even_c": _spread(stars),
            "n_break_even_positive": int(sum(star > 0.0 for star in stars)),
            "n_break_even_at_least_1": int(sum(star >= 1.0 for star in stars)),
            "cpm_no_confirmation": scenarios[0]["cpm_no_confirmation"]["estimate"],
            "cpm_difference_by_cost": [
                {"id": _cost_id(c), "c": c, **_spread(gains),
                 "n_positive": int(sum(g > 0.0 for g in gains))}
                for c in COSTS
                for gains in [[next(r for r in s["by_cost"] if r["c"] == c)["cpm_difference"]["estimate"]
                               for s in scenarios]]
            ],
            "settings": [{"policy": p["id"], "rate_target": p["rate_target"], "pair": p["pair"],
                          "break_even_c": star} for p, star in zip(members, stars)],
        }
        if "residual_errors_per_100" in scenarios[0]:
            row["residual_errors_per_100"] = _spread([s["residual_errors_per_100"]["estimate"] for s in scenarios])
            row["residual_prior_captures_per_100"] = _spread(
                [s["residual_prior_captures_per_100"]["estimate"] for s in scenarios])
            row["residual_errors_per_100_no_confirmation"] = scenarios[0][
                "residual_errors_per_100_no_confirmation"]["estimate"]
            row["residual_prior_captures_per_100_no_confirmation"] = scenarios[0][
                "residual_prior_captures_per_100_no_confirmation"]["estimate"]
        rows.append(row)
    return rows


def signal_summaries(policies: list[dict]) -> list[dict]:
    return [row for scenario_id in _scenario_ids(policies) for row in signal_summary(policies, scenario_id)]


def scenario_counts(policies: list[dict]) -> list[dict]:
    """Settings whose break-even cost is 0, by why: slower than no confirmation even for free, a tie at
    zero cost, or a gain at zero cost that is gone by the first grid cost (0.05)."""
    rows = []
    for scenario_id in _scenario_ids(policies):
        groups = {"slower_at_zero_cost": [], "tie_at_zero_cost": [], "helps_only_below_first_grid_cost": []}
        for policy in policies:
            scenario = _scenario(policy, scenario_id)
            if scenario["break_even_c"]["estimate"] != 0.0:
                continue
            gap = scenario["cpm_difference_at_zero_cost"]
            if gap < -ZERO_GAP:
                groups["slower_at_zero_cost"].append(policy["id"])
            elif gap <= ZERO_GAP:
                groups["tie_at_zero_cost"].append(policy["id"])
            else:
                groups["helps_only_below_first_grid_cost"].append(policy["id"])
        first = _scenario(policies[0], scenario_id)
        rows.append({
            "id": scenario_id, "p_notice": first["p_notice"], "p_confirm": first["p_confirm"],
            "n_policies": len(policies),
            "n_break_even_zero": int(sum(len(ids) for ids in groups.values())),
            **{f"n_{name}": len(ids) for name, ids in groups.items()},
            **groups,
        })
    return rows


def c_star_shift(primary: list[dict], other: list[dict], scenario_id: str) -> list[dict]:
    """Per signal, how the break-even cost of each setting moves from the primary scoring to ``other``."""
    if [p["id"] for p in primary] != [p["id"] for p in other]:
        raise ValueError("the two scorings must cover the same policies in the same order")
    rows = []
    for signal in FLAG_SIGNALS:
        pairs = [(_scenario(a, scenario_id)["break_even_c"]["estimate"],
                  _scenario(b, scenario_id)["break_even_c"]["estimate"])
                 for a, b in zip(primary, other) if a["flag_signal"] == signal]
        if not pairs:
            continue
        shifts = np.round(np.array([after - before for before, after in pairs]), 10)
        rows.append({
            "id": f"{signal}_{scenario_id}", "flag_signal": signal, "scenario": scenario_id,
            "n_settings": len(pairs), "shift": _spread(shifts),
            "n_lower": int((shifts < -1e-9).sum()), "n_equal": int((np.abs(shifts) <= 1e-9).sum()),
            "n_higher": int((shifts > 1e-9).sum()),
        })
    return rows


def sensitivity_block(name: str, description: str, policies: list[dict], primary: list[dict],
                      no_confirmation: list[dict]) -> dict:
    return {
        "description": description,
        "policies": policies,
        "signal_summary": signal_summaries(policies),
        "scenario_counts": scenario_counts(policies),
        "c_star_shift_vs_primary": [row for scenario_id in _scenario_ids(policies)
                                    for row in c_star_shift(primary, policies, scenario_id)],
        "no_confirmation": no_confirmation,
    }


def decoder_block(decoder: str, priors: pd.DataFrame, n_replicates: int, require_anchors: bool = True) -> dict:
    _log(f"{decoder}: frame")
    frame, description = decoder_frame(decoder, priors, require_anchors)
    description["recorded_flashes_equal_stored_recording"] = check_recorded_flashes(_load_selections(decoder))
    clusters, matrix = bootstrap_weights(frame[CLUSTER].to_numpy(), n_replicates, SEED)
    weights = (clusters, matrix)
    baselines = []
    for p_notice in NOTICE_PROBABILITIES:
        summary = no_confirmation_summary(frame, p_notice, n_replicates=n_replicates, seed=SEED, weights=weights)
        baselines.append({"p_notice": p_notice, **summary})
    description["reselection_accuracy_participant_weighted"] = baselines[0]["reselection_accuracy_participant_weighted"]
    description["reselection_accuracy_participant_minimum"] = baselines[0]["reselection_accuracy_participant_minimum"]
    started = time.time()
    policies = policies_for(frame, weights, n_replicates, DELETE_COST, False, f"{decoder}")
    _log(f"{decoder}: free-deletion sensitivity")
    free_deletion = policies_for(frame, weights, n_replicates, 0.0, True, f"{decoder} free deletion")
    _log(f"{decoder}: leave-one-out reselection accuracy sensitivity")
    leave_one_out = policies_for(frame, weights, n_replicates, DELETE_COST, True, f"{decoder} leave-one-out",
                                 accuracy_basis="leave_one_out")
    loo_baselines = [{"p_notice": p, **no_confirmation_summary(
        frame, p, n_replicates=n_replicates, seed=SEED, weights=weights, accuracy_basis="leave_one_out")}
        for p in NOTICE_PROBABILITIES]
    free_baselines = [{"p_notice": p, "cpm": no_confirmation_summary(
        frame, p, n_replicates=n_replicates, seed=SEED, delete_cost=0.0, weights=weights)["cpm"]}
        for p in NOTICE_PROBABILITIES]
    return {
        "decoder": decoder,
        **description,
        "no_confirmation": baselines,
        "policies": policies,
        "signal_summary": signal_summaries(policies),
        "scenario_counts": scenario_counts(policies),
        "sensitivity_free_deletion": {"delete_cost": 0.0, **sensitivity_block(
            "free_deletion", "a deletion costs no selection (noticed unflagged errors cost 1 + 1/a)",
            free_deletion, policies, free_baselines)},
        "sensitivity_leave_one_out_accuracy": {"accuracy_basis": "leave_one_out", **sensitivity_block(
            "leave_one_out_accuracy",
            "reselection accuracy a = pooled fused accuracy of the other participants' selections",
            leave_one_out, policies, loo_baselines)},
        "policy_seconds": round(time.time() - started, 1),
    }


# ---------------------------------------------------------------- strict nesting


def digest_output(output, strict: bool) -> Path:
    """Where the digest goes: the stored name by default, STRICT_DIGEST under --strict-nesting.

    A strict rerun never writes a file with the stored digest's name, in any folder; without the flag a given
    path is taken as it is."""
    if output is None:
        return STRICT_DIGEST if strict else DIGEST
    path = Path(output)
    if strict and path.name == DIGEST.name:
        raise SystemExit(f"--strict-nesting never writes the stored digest name {DIGEST.name}; "
                         f"write {STRICT_DIGEST.name}")
    return path


def _calibrated_rows(column: pd.Series, participants, temperatures: dict) -> np.ndarray:
    """Every row's distribution at its participant's temperature (calibration.apply_temperature, row by row)."""
    return np.stack([apply_temperature(np.asarray(row), temperatures[participant])
                     for row, participant in zip(column.to_numpy(), participants)])


def strict_fold_frame(raw: pd.DataFrame, train_participants, recorded) -> tuple[pd.DataFrame, dict]:
    """The confirmation frame of every selection under one outer fold's strictly nested calibration.

    ``raw`` is the uncalibrated frame (p_neural, p_lm, target_index, participant). The neural and prior
    temperatures come from strict_calibration.nested_temperatures with the fold's training participants: a
    training participant's rows take an inner cross-fit, every other row the temperatures fitted on every training
    participant. With every participant in training it is the stored frame (tested)."""
    train = sorted(train_participants, key=str)
    t_neural = nested_temperatures(raw, "neural", train)
    t_prior = nested_temperatures(raw, "prior", train)
    participants = raw[CLUSTER].tolist()
    neural = _calibrated_rows(raw["p_neural"], participants, t_neural)
    prior = _calibrated_rows(raw["p_lm"], participants, t_prior)
    frame = build_confirmation_frame(neural, prior, fuse_rows(neural, prior, 1.0),
                                     raw["target_index"].to_numpy(dtype=int), raw[CLUSTER].to_numpy(), recorded)
    record = {"neural_temperature_by_participant": {str(p): float(t) for p, t in sorted(t_neural.items())},
              "prior_temperature_by_participant": {str(p): float(t) for p, t in sorted(t_prior.items())}}
    return frame, record


def held_out_frame(versions: list[pd.DataFrame], folds) -> pd.DataFrame:
    """Every selection from its own outer fold's version of the frame, in the original row order."""
    fold = np.asarray(folds, dtype=int)
    parts = [versions[k][fold == k] for k in range(len(versions)) if (fold == k).any()]
    return pd.concat(parts).loc[versions[0].index]


def strict_fold_threshold(version: pd.DataFrame, folds, k: int, signal: str, rate: float) -> float:
    """Fold k's flag threshold (concern scale): the 1 - rate quantile of the other folds' finite concern scores in
    fold k's version of the frame, as authorship.confirmation.flag_threshold_heldout sets it."""
    concern = CONCERN_SIGN[signal] * version[signal].to_numpy(dtype=float)
    training = concern[np.asarray(folds) != k]
    training = training[np.isfinite(training)]
    if not len(training):
        raise ValueError(f"fold {k} has no finite training score")
    return float(np.quantile(training, 1.0 - rate))


def strict_policy_flags(versions: list[pd.DataFrame], folds, signal: str, rate: float | None) -> np.ndarray:
    """policy_flags under strict nesting: fold k's selections are flagged against fold k's threshold, both read in
    fold k's version of the frame; disagreement flags its own rate in each selection's own version."""
    fold = np.asarray(folds, dtype=int)
    if signal in OWN_RATE_SIGNALS:
        if rate is not None:
            raise ValueError(f"{signal} flags its own rate; no target rate applies")
        values = held_out_frame(versions, fold)[signal].to_numpy(dtype=float)
        if not np.isin(values, (0.0, 1.0)).all():
            raise ValueError(f"{signal} must be 0/1 with no missing values")
        return values == 1.0
    if signal not in RATE_SIGNALS or rate is None:
        raise ValueError(f"{signal} needs a target flag rate and must be one of {FLAG_SIGNALS}")
    flags = np.zeros(len(fold), dtype=bool)
    for k in range(N_FOLDS):
        mine = fold == k
        if not mine.any():
            continue
        version = versions[0] if len(versions) == 1 else versions[k]
        threshold = strict_fold_threshold(version, fold, k, signal, rate)
        concern = CONCERN_SIGN[signal] * version[signal].to_numpy(dtype=float)
        scored = mine & np.isfinite(concern)
        flags[scored] = concern[scored] > threshold
    return flags


def _frame_description(frame: pd.DataFrame, recorded: np.ndarray) -> dict:
    seconds = recorded * SECONDS_PER_FLASH + PAUSE_SECONDS
    return {
        "n_selections": int(len(frame)),
        "n_participants": int(frame[CLUSTER].nunique()),
        "recorded_flashes": {"mean": float(recorded.mean()), "median": float(np.median(recorded)),
                             "min": int(recorded.min()), "max": int(recorded.max())},
        "seconds_per_selection": {"mean": float(seconds.mean()), "median": float(np.median(seconds)),
                                  "min": float(seconds.min()), "max": float(seconds.max())},
        "n_missing_signal": {signal: int(frame[signal].isna().sum()) for signal in FLAG_SIGNALS},
        "outcomes_selection_weighted": {
            "fused_accuracy": float(frame["fused_correct"].mean()),
            "neural_accuracy": float(frame["neural_correct"].mean()),
            "prior_capture": float(frame["prior_capture"].mean()),
            "disagreement": float(frame["disagreement"].mean()),
            "target_in_sources_pair": float(frame["in_pair_sources"].mean()),
            "target_in_fused_top2_pair": float(frame["in_pair_fused_top2"].mean()),
            "sources_pair_one_symbol": float(1.0 - frame["pair_sources_distinct"].mean()),
        },
    }


def strict_decoder_block(decoder: str, priors: pd.DataFrame, n_replicates: int) -> dict:
    """decoder_block under strict nesting: every outer fold calibrated, thresholded and scored on its own."""
    _log(f"{decoder}: strict frames")
    stored_frame, stored_description = decoder_frame(decoder, priors, require_anchors=True)
    selections = _load_selections(decoder)
    raw = full_prior_frame(selections, priors, PRIMARY_PRIOR)
    recorded = _recorded_flashes(selections)
    folds = _fold_of_groups(raw[CLUSTER].to_numpy(), N_FOLDS, FOLD_SEED)
    everyone, _ = strict_fold_frame(raw, set(raw[CLUSTER]), recorded)
    reproduces = bool(everyone.equals(stored_frame))
    versions, records = [], []
    for k in range(N_FOLDS):
        held = set(raw.loc[folds == k, CLUSTER])
        version, record = strict_fold_frame(raw, set(raw[CLUSTER]) - held, recorded)
        versions.append(version)
        records.append({"fold": k, "outer_test_participants": sorted(map(str, held)), **record})
    frame = held_out_frame(versions, folds)
    description = _frame_description(frame, recorded)
    description["recorded_flashes_equal_stored_recording"] = check_recorded_flashes(selections)
    clusters, matrix = bootstrap_weights(frame[CLUSTER].to_numpy(), n_replicates, SEED)
    weights = (clusters, matrix)

    def flagger(signal: str, rate: float | None) -> np.ndarray:
        return strict_policy_flags(versions, folds, signal, rate)

    def thresholder(signal: str, rate: float | None):
        if rate is None:
            return None
        sign = CONCERN_SIGN[signal]
        return sorted({float(sign * strict_fold_threshold(versions[k], folds, k, signal, rate)) for k in range(N_FOLDS)})

    baselines = [{"p_notice": p, **no_confirmation_summary(frame, p, n_replicates=n_replicates, seed=SEED,
                                                           weights=weights)} for p in NOTICE_PROBABILITIES]
    description["reselection_accuracy_participant_weighted"] = baselines[0]["reselection_accuracy_participant_weighted"]
    description["reselection_accuracy_participant_minimum"] = baselines[0]["reselection_accuracy_participant_minimum"]
    started = time.time()
    policies = policies_for(frame, weights, n_replicates, DELETE_COST, False, decoder, flagger=flagger,
                            thresholder=thresholder)
    free_deletion = policies_for(frame, weights, n_replicates, 0.0, True, f"{decoder} free deletion", flagger=flagger)
    leave_one_out = policies_for(frame, weights, n_replicates, DELETE_COST, True, f"{decoder} leave-one-out",
                                 accuracy_basis="leave_one_out", flagger=flagger)
    loo_baselines = [{"p_notice": p, **no_confirmation_summary(
        frame, p, n_replicates=n_replicates, seed=SEED, weights=weights, accuracy_basis="leave_one_out")}
        for p in NOTICE_PROBABILITIES]
    free_baselines = [{"p_notice": p, "cpm": no_confirmation_summary(
        frame, p, n_replicates=n_replicates, seed=SEED, delete_cost=0.0, weights=weights)["cpm"]}
        for p in NOTICE_PROBABILITIES]
    return {
        "decoder": decoder,
        **description,
        "no_confirmation": baselines,
        "policies": policies,
        "signal_summary": signal_summaries(policies),
        "scenario_counts": scenario_counts(policies),
        "sensitivity_free_deletion": {"delete_cost": 0.0, **sensitivity_block(
            "free_deletion", "a deletion costs no selection (noticed unflagged errors cost 1 + 1/a)",
            free_deletion, policies, free_baselines)},
        "sensitivity_leave_one_out_accuracy": {"accuracy_basis": "leave_one_out", **sensitivity_block(
            "leave_one_out_accuracy",
            "reselection accuracy a = pooled fused accuracy of the other participants' selections",
            leave_one_out, policies, loo_baselines)},
        "outer_folds": {str(p): int(f) for p, f in sorted(dict(zip(raw[CLUSTER], folds)).items())},
        "strict_calibration_by_fold": records,
        "stored_frame": {"anchors_vs_decoder_ladder_digest": stored_description["anchors_vs_decoder_ladder_digest"],
                         "everyone_in_training_reproduces_stored_frame": reproduces},
        "policy_seconds": round(time.time() - started, 1),
    }


STRICT_DEFINITIONS = {
    "strict_nesting": "the outer folds are the folds of the flag thresholds (participants dealt into 5 folds with "
                      "seed 0); for outer fold k the neural and prior temperatures are fitted on the other folds' "
                      "participants only, a training participant's own rows with an inner participant-grouped 5-fold "
                      "cross-fit and fold k's participants with the temperatures fitted on every training "
                      "participant; fold k's flag threshold is the 1 - rate quantile of the training participants' "
                      "concern scores under that calibration, and fold k's participants are scored, flagged and "
                      "costed under it. One partition throughout: calibration and thresholds use the same folds",
    "stored_frame": "the stored calibration (cross-fitted once on the full cohort) must reproduce "
                    "decoder_ladder_digest.json, and the strict calibration with every participant in training must "
                    "reproduce the stored frame exactly",
}


def _environment() -> dict:
    import scipy
    import sklearn

    return {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
            "scipy": scipy.__version__, "scikit_learn": sklearn.__version__, "machine": platform.machine()}


def digest_definitions() -> dict:
    return {
        "seconds_per_selection": f"recorded flashes x {SECONDS_PER_FLASH} s + {PAUSE_SECONDS} s; a selection "
                                 "that is repeated, deleted, confirmed or rejected takes the time of the "
                                 "selection it belongs to, per selection-equivalent",
        "cpm": "correct characters per minute: 60 x expected correct characters / expected seconds, per "
               "participant, then averaged over participants; always read beside the residual errors, because "
               "an error that goes unnoticed saves the time of a correction",
        "no_confirmation": "every selection emitted at once; errors are noticed with probability p_notice and "
                           "then deleted and reselected",
        "cost_rules": "unflagged correct: 1 selection; unflagged wrong: noticed with p_notice -> the wrong "
                      "selection, its deletion and the reselections, 1 + delete_cost + 1/a selections, and a "
                      "correct character, unnoticed -> 1 selection and a residual error; flagged: 1 + c "
                      "selections, then, when the intended symbol is among the two candidates, correct with "
                      "probability p_confirm, otherwise the user rejects the pair and reselects; a rejection "
                      "emits no wrong character, so there is no deletion and it adds 1/a selections, and "
                      "delivers a correct character; flagged selections leave no residual error; a = the "
                      "participant's fused accuracy; delete_cost = 1",
        "sensitivities": {
            "free_deletion": "delete_cost = 0: a noticed unflagged error costs 1 + 1/a; rejections are unchanged",
            "leave_one_out_accuracy": "a = the pooled fused accuracy of the other participants' selections "
                                      "(leave-one-participant-out) instead of the participant's own in-sample value",
        },
        "flag_signals": {signal: SIGNAL_LABELS[signal] for signal in FLAG_SIGNALS},
        "flag_rule": "concern score (sign x signal, measures.CONCERN_SIGN) strictly above the 1 - rate quantile "
                     "of the other folds' scores (participant-grouped, 5 folds, seed 0); disagreement flags "
                     "its own rate; missing signals are never flagged and are counted",
        "pairs": {"sources": "{fused argmax, neural argmax}; one symbol when they agree",
                  "fused_top2": "the two most probable symbols of the fused posterior"},
        "rates": list(RATES), "costs": list(COSTS),
        "p_notice": list(NOTICE_PROBABILITIES), "p_confirm": list(CONFIRM_PROBABILITIES),
        "intervals": "percentile intervals of participant-cluster bootstrap replicates; the bounds are "
                     "interpolated percentiles (numpy linear method, as in run_stats.cluster_bootstrap), so a "
                     "bound of the break-even cost can fall between grid values",
        "break_even_c": f"largest confirmation cost on a 0.05 grid (0 to {BREAK_EVEN_GRID[-1]}) at which "
                        "characters per minute are at least those of no confirmation; 0 when no grid cost "
                        "reaches it; confirmation_helps_at_zero_cost and cpm_difference_at_zero_cost say whether "
                        "a break-even of 0 is a tie, a gain gone before the first grid cost, or slower at zero cost",
        "residuals": "expected residual errors, and residual prior captures (residual errors among selections "
                     "where the neural argmax was the intended symbol and the fused argmax was not), per 100 "
                     "characters written",
        "target_in_pair_share": "share of flagged selections whose two candidates contain the intended symbol, "
                                "participant-weighted over participants with at least one flagged selection",
        "signal_summary": "per signal and scenario, the minimum, median and maximum of the break-even cost and of "
                          "the characters-per-minute difference over every rate x pair setting of the grid "
                          "(settings are not ranked or selected), the number of settings with c* > 0 and with "
                          "c* >= 1.0, and the spread of the residuals; point estimates",
        "scenario_counts": "settings whose break-even cost is 0, split into slower than no confirmation even at "
                           "zero cost, a tie at zero cost (within 1e-9 characters per minute), and a gain at zero "
                           "cost that is gone by the first grid cost",
        "id_conventions": "policy id = <signal>_<rate percent or own>_<pair>; scenario id = "
                          "notice_<p_notice>_confirm_<p_confirm>; cost id = c_<c>",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--replicates", type=int, default=N_BOOTSTRAP)
    parser.add_argument("--decoders", default=None, help="comma-separated (default: logistic and the headline decoder)")
    parser.add_argument("--output", type=Path, default=None,
                        help=f"default {DIGEST.relative_to(PROJECT)} ({STRICT_DIGEST.relative_to(PROJECT)} with "
                             "--strict-nesting)")
    parser.add_argument("--allow-unanchored", action="store_true",
                        help="run from an environment that does not reproduce decoder_ladder_digest.json "
                             "(smoke tests only; the output must go somewhere other than the digest path)")
    parser.add_argument("--strict-nesting", action="store_true",
                        help="strictly nested calibration for every outer fold; writes the strict digest")
    args = parser.parse_args()
    # Before anything else: a strict rerun never takes the stored digest's name.
    args.output = digest_output(args.output, args.strict_nesting)
    if args.strict_nesting and args.allow_unanchored:
        raise SystemExit("--strict-nesting checks the stored frame against its anchors; drop --allow-unanchored")
    if args.allow_unanchored and args.output.resolve() == DIGEST.resolve():
        raise SystemExit("--allow-unanchored may not write the digest path")
    threads = {name: os.environ.get(name) for name in BLAS_VARIABLES}
    if any(value != "1" for value in threads.values()):
        raise SystemExit(f"set every BLAS thread variable to 1 before running: {threads}")
    started = time.time()
    headline = json.loads(VALIDITY_DIGEST.read_text())["headline_decoder"]
    decoders = [name.strip() for name in (args.decoders or f"logistic,{headline}").split(",") if name.strip()]
    priors = pd.read_parquet(INTERMEDIATE / "priors.parquet")
    if args.strict_nesting:
        blocks = {decoder: strict_decoder_block(decoder, priors, args.replicates) for decoder in decoders}
    else:
        blocks = {decoder: decoder_block(decoder, priors, args.replicates, not args.allow_unanchored)
                  for decoder in decoders}
    inputs = sorted({selections_path(name) for name in set(decoders) | {"logistic"}}
                    | {INTERMEDIATE / "priors.parquet", INTERMEDIATE / "flash_logistic.parquet"})
    digest = {
        "description": "Two-candidate confirmation scored in correct characters per minute",
        **code_provenance(),
        "environment": _environment(),
        "blas_threads": threads,
        "workers": 1,
        "inputs_sha256": {str(path.relative_to(PROJECT)): sha256_file(path) for path in inputs}
        | {str(path.relative_to(PROJECT)): sha256_file(path) for path in (VALIDITY_DIGEST, LADDER_DIGEST)},
        "basis": {"prior_model": PRIMARY_PRIOR, "beta": 1.0,
                  "calibration": "held-out per-source temperatures, participant-grouped 5 folds, seed 0",
                  "flashes": "every recorded flash (full length)", "decoders": decoders,
                  "headline_decoder": headline},
        "bootstrap": {"replicates": args.replicates, "seed": SEED, "cluster": CLUSTER,
                      "draws": "run_stats.cluster_bootstrap draws (same generator and order)",
                      "weighting": "participant-weighted (mean of participant means); flag decisions are the "
                                   "held-out decisions and are not refitted inside a replicate"},
        "definitions": digest_definitions(),
        "headline_decoder": headline,
        "decoders": blocks,
    }
    if args.strict_nesting:
        digest["description"] = ("Two-candidate confirmation scored in correct characters per minute, with strictly "
                                 "nested calibration")
        digest["code_files_sha256"] = {name: sha256_file(PROJECT / name) for name in (
            "scripts/confirmation_time.py", "authorship/confirmation.py", "authorship/strict_calibration.py",
            "authorship/calibration.py", "authorship/measures.py")}
        digest["basis"]["calibration"] = ("strictly nested per-source temperatures: for each outer fold of the flag "
                                          "thresholds, fitted on the other folds' participants only")
        digest["definitions"] = {**digest["definitions"], **STRICT_DEFINITIONS}
        digest["stored_digest"] = DIGEST.name
        digest["checks"] = {decoder: block["stored_frame"] for decoder, block in blocks.items()}
        failures = [decoder for decoder, check in digest["checks"].items()
                    if not (check["everyone_in_training_reproduces_stored_frame"]
                            and check["anchors_vs_decoder_ladder_digest"]["within_tolerance"])]
        if failures:
            raise SystemExit(f"the stored frame is not reproduced for {failures}; nothing written")
    digest["seconds"] = round(time.time() - started, 1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(_clean(digest), indent=2, allow_nan=False) + "\n")
    _log(f"wrote {args.output} in {digest['seconds']} s")


if __name__ == "__main__":
    main()
