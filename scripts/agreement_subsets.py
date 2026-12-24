"""Outcomes by session-level archive agreement, for both decoders (Table S35, Note S1.20).

Does the smaller language-model contribution in sessions where the reconstructed decoder agrees with the
archived online choices point to reconstruction quality? The same definition of agreement is applied to each
decoder's own posterior.

Session agreement. For one participant-session (study_participant_id and session_id, all conditions) it is the
share of selections whose reconstructed neural top choice equals the archived online symbol, computed per decoder
from that decoder's own neural-only choices on unrounded values. A session is in the "at least 80%" or "at least
90%" set when that share is at least 0.80 or 0.90 (an integer comparison, not a rounded one). Temperatures are
the ones fitted on the whole calibrated frame (held-out per-source calibration, participant-grouped 5 folds,
seed 0, beta 1); they are not refitted inside a subset. Static-only results apply the same session membership to
the static rows. Because a session can mix collection modes, a separately labelled sensitivity recomputes the
share from the static rows alone.

Reported per decoder, membership and collection: sessions, participants, selections, participants with a neural
error and with a correct neural choice, neural errors and correct choices, neural, fused and archived accuracy,
agreement, NCF, prior share, rescue, capture, total change, wrong-to-wrong, net gain, rescue per neural error and
capture per neural-correct decision, all participant-weighted with participant-cluster bootstrap intervals (2,000
replicates, seed 20260726; one set of draws per cell), with the numerators and denominators beside them. A
conditional rate averages over the participants with a non-empty denominator and reports how many those are.

Within-person contrasts. Where the same participants have sessions both inside and outside a membership set, the
difference between their two rates is taken per participant and averaged over the participants eligible for both
(paired draws). These contrasts describe the same people; the cell intervals above are independent descriptive
intervals and are not an interaction test.

The run stops unless it reproduces the stored logistic Table S35 (revision_digest) and the stored SWLDA session
counts (decoder_validity_digest).

Usage (project root, pinned environment, BLAS threads 1):
    python scripts/agreement_subsets.py [--replicates 2000] [--output output/agreement_subsets_digest.json]
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "scripts"))

from authorship.provenance import (  # noqa: E402
    OVERRIDE_FLAG,
    code_provenance,
    environment,
    require_pinned_environment,
    sha256_file,
)
from authorship.validity import bootstrap_statistics, collection_stratum  # noqa: E402
from decoder_validity import selections_path  # noqa: E402
from phantom_audit import DECODERS, _json_safe, load_selections  # noqa: E402
from revision_analyses import load_calibrated_primary  # noqa: E402
from run_stats import (  # noqa: E402
    CLUSTER,
    INTERMEDIATE,
    N_BOOTSTRAP,
    OUTPUT,
    PRIMARY_PRIOR,
    SEED,
    cluster_bootstrap,
    participant_mean,
)
from authorship.grid import symbol_index  # noqa: E402

DIGEST = OUTPUT / "agreement_subsets_digest.json"
RESULTS_DIGEST = PROJECT / "results" / "digests" / "agreement_subsets_digest.json"
REVISION_DIGEST = PROJECT / "results" / "digests" / "revision_digest.json"
VALIDITY_DIGEST = PROJECT / "results" / "digests" / "decoder_validity_digest.json"

THRESHOLDS = {"ge80": (4, 5), "ge90": (9, 10)}          # share >= numerator / denominator, compared in integers
MEMBERSHIPS = ("all_sessions", *THRESHOLDS)
COLLECTIONS = ("all", "static")
TOLERANCE = 1e-9
SIMPLE = ("neural_correct", "fused_correct", "archived_correct", "agree", "ncf", "prior_share", "rescue",
          "capture", "changed", "wrong_to_wrong", "net")
CONDITIONAL = ("rescue_per_neural_error", "capture_per_neural_correct", "wrong_to_wrong_per_neural_error")

DEFINITIONS = {
    "session": "study_participant_id and session_id (all conditions of the session)",
    "session_agreement": "share of the session's selections whose reconstructed neural top choice equals the "
                         "archived online symbol, per decoder, on unrounded values",
    "membership": "ge80 / ge90: session agreement >= 0.80 / 0.90 (integer comparison); all_sessions: no restriction",
    "rescue": "neural choice wrong and fused choice equal to the target character",
    "capture": "neural choice equal to the target character and fused choice different",
    "wrong_to_wrong": "neural and fused choices differ and both differ from the target character",
    "rescue_per_neural_error": "rescue among the participant's neural errors (participants with no neural error "
                               "are absent, not zero)",
    "capture_per_neural_correct": "capture among the participant's correct neural choices",
    "prior_share": "1 - NCF",
}


def _log(message: str) -> None:
    print(f"[agreement_subsets] {message}", file=sys.stderr, flush=True)


# ---------------------------------------------------------------- frame


def subset_frame(attribution: pd.DataFrame, selections: pd.DataFrame) -> pd.DataFrame:
    """One row per selection, in selection order: participant, session, collection, the 0/1 indicators and the
    derived columns this script reads. A missing archived symbol or target stops the run."""
    for column in (CLUSTER, "session_id"):
        if not attribution[column].reset_index(drop=True).equals(selections[column].reset_index(drop=True)):
            raise ValueError(f"{column} is not row-aligned between the attribution frame and the selections")
    if attribution["archive_selected_symbol"].isna().any() or attribution["target_index"].isna().any():
        raise ValueError("archived symbol or target missing; missing is not zero")
    archive = attribution["archive_selected_symbol"].map(symbol_index).to_numpy()
    target = attribution["target_index"].to_numpy().astype(int)
    neural = attribution["neural_only_symbol"].map(symbol_index).to_numpy()
    fused = attribution["emitted_symbol"].map(symbol_index).to_numpy()
    neural_ok = (neural == target).astype(int)
    fused_ok = (fused == target).astype(int)
    rescue = attribution["phantom_agreement"].to_numpy().astype(int)
    capture = attribution["prior_capture"].to_numpy().astype(int)
    if not (np.array_equal(rescue, (1 - neural_ok) * fused_ok) and np.array_equal(capture, neural_ok * (1 - fused_ok))):
        raise ValueError("rescue or capture disagree with their definitions")
    wtw = ((neural != fused) & (neural_ok == 0) & (fused_ok == 0)).astype(int)
    out = pd.DataFrame({
        CLUSTER: attribution[CLUSTER].to_numpy(),
        "session_id": attribution["session_id"].to_numpy(),
        "collection": [collection_stratum(study, condition)
                       for study, condition in zip(selections["study"], selections["condition"])],
        "neural_correct": neural_ok,
        "fused_correct": fused_ok,
        "archived_correct": (archive == target).astype(int),
        "agree": (neural == archive).astype(int),
        "ncf": attribution["ncf"].to_numpy().astype(float),
        "rescue": rescue,
        "capture": capture,
        "wrong_to_wrong": wtw,
    })
    if out["ncf"].isna().any():
        raise ValueError("NCF is undefined for some selections; handle and count before reading this table")
    out["prior_share"] = 1.0 - out["ncf"]
    out["changed"] = out["rescue"] + out["capture"] + out["wrong_to_wrong"]
    out["net"] = out["rescue"] - out["capture"]
    return out


def session_agreement(frame: pd.DataFrame, rows: np.ndarray | None = None) -> pd.DataFrame:
    """Per participant-session: selections, selections where the neural top choice equals the archive, and the
    memberships by integer comparison. `rows` restricts the selections read (the static-only sensitivity)."""
    data = frame if rows is None else frame[rows]
    sessions = data.groupby([CLUSTER, "session_id"]).agg(n=("agree", "size"), k=("agree", "sum")).reset_index()
    for name, (num, den) in THRESHOLDS.items():
        sessions[name] = (sessions["k"] * den >= num * sessions["n"])
    sessions["share"] = sessions["k"] / sessions["n"]
    return sessions


def membership_mask(frame: pd.DataFrame, sessions: pd.DataFrame, name: str) -> np.ndarray:
    if name == "all_sessions":
        return np.ones(len(frame), dtype=bool)
    keep = sessions.loc[sessions[name], [CLUSTER, "session_id"]]
    keys = pd.MultiIndex.from_frame(keep)
    return pd.MultiIndex.from_frame(frame[[CLUSTER, "session_id"]]).isin(keys)


# ---------------------------------------------------------------- statistics


def conditional_mean(draw: pd.DataFrame, column: str, mask: pd.Series) -> float:
    sub = draw[mask]
    if sub.empty:
        return float("nan")
    return float(sub.groupby(CLUSTER)[column].mean().mean())


def _statistic(draw: pd.DataFrame) -> dict[str, float]:
    values = {name: participant_mean(draw, name) for name in SIMPLE}
    error, correct = draw["neural_correct"] == 0, draw["neural_correct"] == 1
    values["rescue_per_neural_error"] = conditional_mean(draw, "rescue", error)
    values["capture_per_neural_correct"] = conditional_mean(draw, "capture", correct)
    values["wrong_to_wrong_per_neural_error"] = conditional_mean(draw, "wrong_to_wrong", error)
    return values


def _percent(block: dict) -> dict:
    out = {}
    for key, value in block.items():
        if key in ("estimate", "ci_low", "ci_high"):
            value = 100.0 * value
            value = float(value) if np.isfinite(value) else None
        out[key] = value
    return out


def counts_block(data: pd.DataFrame) -> dict:
    per = data.groupby(CLUSTER)[["neural_correct"]].agg(["min", "max"])
    errors = data[data["neural_correct"] == 0]
    correct = data[data["neural_correct"] == 1]
    return {
        "n_sessions": int(data.groupby([CLUSTER, "session_id"]).ngroups),
        "n_participants": int(data[CLUSTER].nunique()),
        "n_selections": int(len(data)),
        "n_participants_with_neural_error": int((per[("neural_correct", "min")] == 0).sum()),
        "n_participants_with_correct_choice": int((per[("neural_correct", "max")] == 1).sum()),
        "n_neural_errors": int(len(errors)),
        "n_neural_correct": int(len(correct)),
        "n_rescue": int(data["rescue"].sum()),
        "n_capture": int(data["capture"].sum()),
        "n_changed": int(data["changed"].sum()),
        "n_wrong_to_wrong": int(data["wrong_to_wrong"].sum()),
        "rescues_over_neural_errors": [int(errors["rescue"].sum()), int(len(errors))],
        "captures_over_neural_correct": [int(correct["capture"].sum()), int(len(correct))],
        "eligible_participants": {
            "rescue_per_neural_error": int(errors[CLUSTER].nunique()),
            "capture_per_neural_correct": int(correct[CLUSTER].nunique()),
        },
    }


def cell_block(data: pd.DataFrame, n_replicates: int = N_BOOTSTRAP, seed: int = SEED) -> dict:
    """Counts and participant-weighted estimates with intervals for one subset. Empty means no rates."""
    if len(data) == 0:
        return {"n_selections": 0}
    block = counts_block(data)
    keep = data[[CLUSTER, *SIMPLE]]
    boot = bootstrap_statistics(keep, _statistic, cluster_bootstrap=cluster_bootstrap, n_replicates=n_replicates,
                                seed=seed)
    block["percent_participant_weighted"] = {name: _percent(boot[name]) for name in (*SIMPLE, *CONDITIONAL)}
    block["net_gain_points"] = block["percent_participant_weighted"]["net"]
    return block


def within_person(data: pd.DataFrame, member: np.ndarray, n_replicates: int, seed: int) -> dict:
    """Per participant, rate inside the set minus rate outside it, over participants with selections in both;
    paired draws. Conditional rates also need a neural error (or a correct choice) in both."""
    frame = data[[CLUSTER, *SIMPLE]].copy()
    frame["inside"] = member.astype(int)
    metrics = {"prior_share": None, "rescue": None, "net": None, "neural_correct": None,
               "rescue_per_neural_error": ("rescue", "neural_correct", 0)}

    def paired(draw: pd.DataFrame, column: str, mask: pd.Series | None) -> float:
        sub = draw if mask is None else draw[mask]
        table = sub.groupby([CLUSTER, "inside"])[column].mean().unstack("inside")
        table = table.reindex(columns=[0, 1]).dropna()
        return float((table[1] - table[0]).mean()) if len(table) else float("nan")

    def statistic(draw: pd.DataFrame) -> dict[str, float]:
        out = {}
        for name, spec in metrics.items():
            if spec is None:
                out[name] = paired(draw, name, None)
            else:
                column, condition, value = spec
                out[name] = paired(draw, column, draw[condition] == value)
        return out

    boot = bootstrap_statistics(frame, statistic, cluster_bootstrap=cluster_bootstrap, n_replicates=n_replicates,
                                seed=seed)
    eligible = {}
    for name, spec in metrics.items():
        sub = frame if spec is None else frame[frame[spec[1]] == spec[2]]
        table = sub.groupby([CLUSTER, "inside"]).size().unstack("inside").reindex(columns=[0, 1]).dropna()
        eligible[name] = int(len(table))
    return {"eligible_participants": eligible, "points_inside_minus_outside": {k: _percent(v) for k, v in boot.items()}}


# ---------------------------------------------------------------- reproduction


def reproduce_logistic(cells: dict, revision: dict, intervals: bool) -> dict:
    """The logistic all-selection cells against the stored Table S35 blocks (revision_digest)."""
    pairs = {"ncf": "ncf", "prior_share": "prior_share", "rescue": "phantom_agreement", "capture": "prior_capture",
             "net": "accuracy_gain", "neural_correct": "neural_correct", "fused_correct": "fused_correct",
             "rescue_per_neural_error": "rescue_rate", "capture_per_neural_correct": "capture_rate"}
    keys = ("estimate", "ci_low", "ci_high") if intervals else ("estimate",)
    mismatches, compared, worst = [], 0, 0.0
    for name, stored_key in (("ge80", "archive_agreement_ge_0.80"), ("ge90", "archive_agreement_ge_0.90")):
        stored, mine = revision["fidelity_restricted"][stored_key], cells[name]["all"]
        for label in ("n_selections", "n_participants", "n_sessions"):
            if mine[label] != stored[label]:
                mismatches.append(f"{name}.{label}: {mine[label]} != {stored[label]}")
            compared += 1
        if mine["n_participants_with_neural_error"] != stored["n_participants_with_neural_error"]:
            mismatches.append(f"{name}.n_participants_with_neural_error")
        for mine_name, theirs in pairs.items():
            for key in keys:
                a = mine["percent_participant_weighted"][mine_name][key]
                b = 100.0 * stored[theirs][key]
                diff = abs(a - b)
                worst = max(worst, diff)
                compared += 1
                if diff > TOLERANCE:
                    mismatches.append(f"{name}.{mine_name}.{key}: {a!r} != {b!r}")
    if mismatches:
        raise RuntimeError(f"logistic differs from the stored Table S35 in {len(mismatches)} values: {mismatches[:8]}")
    return {"n_values_compared": compared, "n_mismatches": 0, "max_abs_difference": worst,
            "intervals_compared": bool(intervals), "compared_with": REVISION_DIGEST.name}


# ---------------------------------------------------------------- one decoder


def decoder_block(decoder: str, frame: pd.DataFrame, n_replicates: int, seed: int) -> dict:
    sessions = session_agreement(frame)
    static_rows = (frame["collection"] == "static").to_numpy()
    mixed = frame.groupby([CLUSTER, "session_id"])["collection"].nunique()
    block = {
        "sessions": {
            "n_sessions": int(len(sessions)),
            "n_ge80": int(sessions["ge80"].sum()), "n_ge90": int(sessions["ge90"].sum()),
            "agreement_quartiles": [float(x) for x in sessions["share"].quantile([0.25, 0.5, 0.75])],
            "n_sessions_mixing_collection_modes": int((mixed > 1).sum()),
        },
        "cells": {}, "static_membership_sensitivity": {}, "within_person": {},
    }
    for name in MEMBERSHIPS:
        member = membership_mask(frame, sessions, name)
        block["cells"][name] = {}
        for collection in COLLECTIONS:
            rows = member & (static_rows if collection == "static" else True)
            started = time.time()
            block["cells"][name][collection] = cell_block(frame[rows], n_replicates, seed)
            _log(f"{decoder} {name} {collection}: {int(rows.sum())} selections ({time.time() - started:.0f} s)")
    static_sessions = session_agreement(frame, static_rows)
    for name in THRESHOLDS:
        keys = pd.MultiIndex.from_frame(static_sessions.loc[static_sessions[name], [CLUSTER, "session_id"]])
        member = pd.MultiIndex.from_frame(frame[[CLUSTER, "session_id"]]).isin(keys) & static_rows
        block["static_membership_sensitivity"][name] = {
            "n_static_sessions_in_set": int(static_sessions[name].sum()),
            "static": cell_block(frame[member], n_replicates, seed)}
    for name in THRESHOLDS:
        member = membership_mask(frame, sessions, name)
        block["within_person"][name] = within_person(frame, member, n_replicates, seed)
    return block


# ---------------------------------------------------------------- main


def build_digest(n_replicates: int, pinned, started: float) -> dict:
    inputs = ["selections.parquet", "selections_swlda8.parquet", "priors.parquet"]
    provenance = {
        **code_provenance(),
        "environment": {**environment(), "pinned": pinned},
        "inputs_sha256": {name: sha256_file(INTERMEDIATE / name) for name in inputs},
        "stored_digests_sha256": {path.name: sha256_file(path) for path in (REVISION_DIGEST, VALIDITY_DIGEST)},
    }
    revision = json.loads(REVISION_DIGEST.read_text())
    validity = json.loads(VALIDITY_DIGEST.read_text())
    priors = pd.read_parquet(INTERMEDIATE / "priors.parquet")
    baseline = pd.read_parquet(selections_path("logistic"))
    by_decoder = {}
    for decoder in DECODERS:
        selections = load_selections(decoder, baseline)
        attribution = load_calibrated_primary(selections, priors, PRIMARY_PRIOR)
        frame = subset_frame(attribution, selections)
        by_decoder[decoder] = decoder_block(decoder, frame, n_replicates, SEED)
    checks = {
        "reproduces_logistic_table_s35": reproduce_logistic(by_decoder["logistic"]["cells"], revision,
                                                           intervals=n_replicates == N_BOOTSTRAP),
        "swlda_session_counts_against_decoder_validity_digest": {},
    }
    for decoder, key in (("swlda8", "swlda8"), ("logistic", "logistic")):
        stored = validity["near_ceiling_subset"][key]
        mine = by_decoder[decoder]["sessions"]
        ok = mine["n_sessions"] == stored["n_sessions"] and mine["n_ge90"] == stored["n_sessions_agreement_ge_90"]
        checks["swlda_session_counts_against_decoder_validity_digest"][decoder] = {
            "this_digest": [mine["n_sessions"], mine["n_ge90"]],
            "decoder_validity_digest": [stored["n_sessions"], stored["n_sessions_agreement_ge_90"]], "equal": bool(ok)}
        if not ok:
            raise RuntimeError(f"{decoder}: session counts differ from decoder_validity_digest")
    return {
        "description": "Outcomes by session-level archive agreement (at least 80% and at least 90%) for the "
                       "reconstructed SWLDA and logistic decoders: counts, accuracy, NCF and prior share, rescue, "
                       "capture, wrong-to-wrong, net gain and the conditional rescue and capture rates, for all "
                       "sessions and the static collection, with a static-only membership sensitivity and "
                       "within-person contrasts",
        **provenance,
        "basis": f"reference prior {PRIMARY_PRIOR}, held-out per-source calibrated equal-weight fusion "
                 "(participant-grouped 5 folds, seed 0, beta 1); temperatures not refitted per subset",
        "bootstrap": {"replicates": n_replicates, "seed": SEED, "cluster": CLUSTER,
                      "draws": "run_stats.cluster_bootstrap, participants relabelled per draw; every statistic of "
                               "a cell reads the same draws"},
        "decoders": list(DECODERS), "memberships": list(MEMBERSHIPS), "collections": list(COLLECTIONS),
        "units": {"percent_participant_weighted": "percent (percentage points for net gain), mean over participants"},
        "definitions": DEFINITIONS,
        "by_decoder": by_decoder,
        "checks": checks,
        "seconds": round(time.time() - started, 1),
    }


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--replicates", type=int, default=N_BOOTSTRAP)
    parser.add_argument("--output", type=Path, default=DIGEST)
    parser.add_argument(OVERRIDE_FLAG, dest="allow_unpinned", action="store_true")
    args = parser.parse_args(argv)
    started = time.time()
    pinned = require_pinned_environment(allow=args.allow_unpinned)
    digest = build_digest(args.replicates, pinned, started)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(_json_safe(digest), indent=2, allow_nan=False) + "\n")
    _log(f"wrote {args.output} in {digest['seconds']} s")
    if args.output.resolve() == DIGEST.resolve() and args.replicates == N_BOOTSTRAP:
        RESULTS_DIGEST.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(args.output, RESULTS_DIGEST)
        _log(f"copied to {RESULTS_DIGEST}")


if __name__ == "__main__":
    main()
