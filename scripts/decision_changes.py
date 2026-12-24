"""The complete decision-change table: what adding the reference prior does to each selection.

For every selection the reconstructed decoder's own top choice N and the fused top choice F (reference prior
Qwen/Qwen2.5-32B, held-out per-source calibrated equal-weight fusion, beta 1; the same frame as
phantom_audit and online_comparison) are read against the target character Y. Exactly one class applies:

- unchanged_correct: N == F and N == Y
- unchanged_wrong:   N == F and N != Y
- rescue:            N != Y and F == Y            (phantom agreement)
- capture:           N == Y and F != Y            (prior capture)
- wrong_to_wrong:    N != F and N != Y and F != Y (the prior moved the choice from one wrong symbol to another)

changed = rescue + capture + wrong_to_wrong, and fused accuracy minus neural accuracy = rescue - capture at the
same weighting. A different wrong symbol is not a rescue and is not credited with an intent.

Three weightings are named in the digest, never mixed:
- pooled: every selection counted once (counts, and shares of the changes);
- participant-weighted: each participant's rate on their own selections, then the mean over participants
  (run_stats.participant_mean), the headline for rates per selection;
- conditional participant-weighted: a rate among a participant's changes, over the participants who have at
  least one change (the others are absent from that endpoint, not zero); their number is reported.

Intervals come from one participant-cluster bootstrap per decoder and collection (run_stats.cluster_bootstrap,
2,000 replicates, seed 20260726, participants relabelled per draw), so every statistic of a cell reads the same
draws. The identity changed = rescue + capture + wrong_to_wrong and fused - neural accuracy = rescue - capture
is checked on every row, every participant and every draw.

The run stops unless the participant-weighted rescue and capture rates reproduce phantom_audit_digest.

Usage (project root, pinned environment, BLAS threads 1):
    python scripts/decision_changes.py [--replicates 2000] [--output output/decision_changes_digest.json]
writes the digest to output/ and copies it to results/digests/ (default output only).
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
from authorship.validity import bootstrap_statistics  # noqa: E402
from decoder_validity import selections_path  # noqa: E402
from phantom_audit import (  # noqa: E402
    COLLECTIONS,
    DECODERS,
    _json_safe,
    calibrated_audit_frame,
    load_selections,
)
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

DIGEST = OUTPUT / "decision_changes_digest.json"
RESULTS_DIGEST = PROJECT / "results" / "digests" / "decision_changes_digest.json"
PHANTOM_DIGEST = PROJECT / "results" / "digests" / "phantom_audit_digest.json"

CLASSES = ("unchanged_correct", "unchanged_wrong", "rescue", "capture", "wrong_to_wrong")
TOLERANCE = 1e-9
IDENTITY_TOLERANCE = 1e-12

# Counts quoted in the manuscript (Table 3 and Table S40), set beside the computed ones as a cross-check.
DRAFT_SWLDA_ALL = {"n_selections": 3373, "unchanged": 2973, "rescue": 123, "capture": 61,
                   "wrong_to_wrong": 216, "changed": 400}

DEFINITIONS = {
    "N": "the reconstructed decoder's own top choice (no language prior)",
    "F": "the top choice of the decoder fused with the reference prior (held-out per-source calibrated, beta 1)",
    "Y": "the target character",
    "classes": "exactly one per selection: unchanged_correct, unchanged_wrong, rescue (N != Y, F == Y), "
               "capture (N == Y, F != Y), wrong_to_wrong (N != F, N != Y, F != Y)",
    "changed": "rescue + capture + wrong_to_wrong",
    "net_gain": "rescue rate minus capture rate; equal to fused accuracy minus neural accuracy at the same weighting",
    "pooled": "every selection counted once",
    "participant_weighted": "each participant's rate on their own selections, then the mean over participants",
    "conditional_participant_weighted": "a rate among a participant's own changes, averaged over the participants "
                                        "with at least one change; participants without a change are absent",
}


def _log(message: str) -> None:
    print(f"[decision_changes] {message}", file=sys.stderr, flush=True)


# ---------------------------------------------------------------- classes


def class_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """One row per selection with the five class indicators (0/1, exactly one set), the correctness of both
    arms and the derived columns. A missing symbol stops the run: missing is not zero."""
    for column in (CLUSTER, "target", "neural_choice", "fused_choice"):
        if frame[column].isna().any():
            raise ValueError(f"{column} has missing values; missing is not zero")
    target = frame["target"].to_numpy()
    neural = frame["neural_choice"].to_numpy()
    fused = frame["fused_choice"].to_numpy()
    neural_ok = neural == target
    fused_ok = fused == target
    same = neural == fused
    out = pd.DataFrame({
        CLUSTER: frame[CLUSTER].to_numpy(),
        "unchanged_correct": (same & neural_ok).astype(int),
        "unchanged_wrong": (same & ~neural_ok).astype(int),
        "rescue": (~neural_ok & fused_ok).astype(int),
        "capture": (neural_ok & ~fused_ok).astype(int),
        "wrong_to_wrong": (~same & ~neural_ok & ~fused_ok).astype(int),
        "neural_correct": neural_ok.astype(int),
        "fused_correct": fused_ok.astype(int),
    })
    if "collection" in frame.columns:
        out["collection"] = frame["collection"].to_numpy()
    if not (out[list(CLASSES)].sum(axis=1) == 1).all():
        raise ValueError("a selection falls in zero or several decision classes")
    out["changed"] = out["rescue"] + out["capture"] + out["wrong_to_wrong"]
    out["net"] = out["rescue"] - out["capture"]
    if not ((out["changed"] == (~same).astype(int)).all()
            and (out["fused_correct"] - out["neural_correct"] == out["net"]).all()):
        raise ValueError("the row identities changed = N != F and fused - neural = rescue - capture fail")
    return out


def _statistic(draw: pd.DataFrame) -> dict[str, float]:
    """All statistics of one resample (or of the full data). Rates are on the 0-1 scale."""
    values = {name: participant_mean(draw, name) for name in (*CLASSES, "changed", "net", "neural_correct",
                                                               "fused_correct")}
    if abs((values["fused_correct"] - values["neural_correct"]) - values["net"]) > IDENTITY_TOLERANCE:
        raise ValueError("fused - neural accuracy differs from rescue - capture in a resample")
    if abs(values["changed"] - (values["rescue"] + values["capture"] + values["wrong_to_wrong"])) > IDENTITY_TOLERANCE:
        raise ValueError("changed differs from rescue + capture + wrong_to_wrong in a resample")
    sums = draw[["changed", "wrong_to_wrong", "rescue", "capture"]].sum()
    changed = float(sums["changed"])
    values["share_of_changes_wrong_to_wrong_pooled"] = float(sums["wrong_to_wrong"]) / changed if changed else float("nan")
    values["share_of_changes_rescue_pooled"] = float(sums["rescue"]) / changed if changed else float("nan")
    values["share_of_changes_capture_pooled"] = float(sums["capture"]) / changed if changed else float("nan")
    per = draw.groupby(CLUSTER)[["changed", "wrong_to_wrong"]].sum()
    per = per[per["changed"] > 0]
    values["share_of_changes_wrong_to_wrong_conditional"] = (
        float((per["wrong_to_wrong"] / per["changed"]).mean()) if len(per) else float("nan"))
    values["pooled_changed_rate"] = float(draw["changed"].mean())
    values["pooled_net_gain"] = float(draw["net"].mean())
    return values


def _percent(block: dict) -> dict:
    """A bootstrap block on the 0-1 scale as percent (or percentage points). A non-finite value is None."""
    out = {}
    for key, value in block.items():
        if key in ("estimate", "ci_low", "ci_high"):
            value = 100.0 * value
            value = float(value) if np.isfinite(value) else None
        out[key] = value
    return out


def cell_block(slim: pd.DataFrame, n_replicates: int = N_BOOTSTRAP, seed: int = SEED) -> dict:
    """The table for one decoder and collection: counts, the three weightings and their intervals. An empty
    collection has no rates (None), never 0."""
    n = int(len(slim))
    if n == 0:
        return {"n_selections": 0, "n_participants": 0, "counts": {name: 0 for name in (*CLASSES, "changed")}}
    per_participant = slim.groupby(CLUSTER)[list(CLASSES) + ["changed"]].sum()
    counts = {name: int(slim[name].sum()) for name in (*CLASSES, "changed")}
    block = {
        "n_selections": n,
        "n_participants": int(slim[CLUSTER].nunique()),
        "counts": counts,
        "participants_with_at_least_one": {name: int((per_participant[name] > 0).sum())
                                           for name in (*CLASSES, "changed")},
        "pooled_percent_of_selections": {name: 100.0 * counts[name] / n for name in (*CLASSES, "changed")},
        "pooled_percent_of_changes": (
            {name: 100.0 * counts[name] / counts["changed"] for name in ("rescue", "capture", "wrong_to_wrong")}
            if counts["changed"] else None),
    }
    keep = slim[[CLUSTER, *CLASSES, "changed", "net", "neural_correct", "fused_correct"]]
    boot = bootstrap_statistics(keep, _statistic, cluster_bootstrap=cluster_bootstrap, n_replicates=n_replicates,
                                seed=seed)
    block["participant_weighted_percent_of_selections"] = {
        name: _percent(boot[name]) for name in (*CLASSES, "changed")}
    block["accuracy_participant_weighted_percent"] = {
        "neural": _percent(boot["neural_correct"]), "fused": _percent(boot["fused_correct"])}
    block["net_gain_points_participant_weighted"] = _percent(boot["net"])
    block["net_gain_points_pooled"] = _percent(boot["pooled_net_gain"])
    block["pooled_changed_rate_percent"] = _percent(boot["pooled_changed_rate"])
    block["share_of_changes_percent"] = {
        "wrong_to_wrong_pooled": _percent(boot["share_of_changes_wrong_to_wrong_pooled"]),
        "rescue_pooled": _percent(boot["share_of_changes_rescue_pooled"]),
        "capture_pooled": _percent(boot["share_of_changes_capture_pooled"]),
        "wrong_to_wrong_conditional_participant_weighted": _percent(boot["share_of_changes_wrong_to_wrong_conditional"]),
        "participants_with_a_change": int((per_participant["changed"] > 0).sum()),
    }
    return block


def decoder_cells(frame: pd.DataFrame, n_replicates: int = N_BOOTSTRAP, seed: int = SEED) -> dict[str, dict]:
    slim = class_frame(frame)
    out = {}
    for collection in COLLECTIONS:
        subset = slim if collection == "all" else slim[slim["collection"] == collection]
        started = time.time()
        out[collection] = cell_block(subset, n_replicates=n_replicates, seed=seed)
        _log(f"{collection}: {out[collection]['n_selections']} selections ({time.time() - started:.0f} s)")
    return out


# ---------------------------------------------------------------- reproduction


def reproduction_check(decoder: str, cells: dict, phantom: dict, intervals: bool) -> dict:
    """Agreement of the participant-weighted rescue and capture rates with phantom_audit_digest (same frame,
    same draws), or a RuntimeError. Intervals are compared when the run uses the stored 2,000 replicates."""
    mismatches: list[str] = []
    compared, worst = 0, 0.0
    for collection in COLLECTIONS:
        for mine_name, stored_name in (("rescue", "phantom_agreement"), ("capture", "prior_capture")):
            stored = phantom["rates"][decoder][collection][stored_name]
            mine = cells[collection]["participant_weighted_percent_of_selections"][mine_name]
            for key in (("estimate", "ci_low", "ci_high") if intervals else ("estimate",)):
                difference = abs(mine[key] - 100.0 * stored[key])
                worst = max(worst, difference)
                compared += 1
                if difference > TOLERANCE:
                    mismatches.append(f"{collection}.{mine_name}.{key}: {mine[key]!r} != {100.0 * stored[key]!r}")
    if mismatches:
        raise RuntimeError(f"{decoder}: differs from phantom_audit_digest in {len(mismatches)} values: {mismatches[:6]}")
    return {"n_values_compared": compared, "n_mismatches": 0, "max_abs_difference": worst,
            "intervals_compared": bool(intervals), "compared_with": PHANTOM_DIGEST.name}


def draft_cross_check(cells: dict) -> dict:
    """The manuscript's SWLDA counts against the computed ones. A difference is reported, not forced."""
    counts = cells["all"]["counts"]
    found = {"n_selections": cells["all"]["n_selections"],
             "unchanged": counts["unchanged_correct"] + counts["unchanged_wrong"],
             "rescue": counts["rescue"], "capture": counts["capture"],
             "wrong_to_wrong": counts["wrong_to_wrong"], "changed": counts["changed"]}
    return {"draft": DRAFT_SWLDA_ALL, "computed": found,
            "all_equal": all(found[key] == DRAFT_SWLDA_ALL[key] for key in DRAFT_SWLDA_ALL),
            "pooled_wrong_to_wrong_share_of_changes_percent":
                100.0 * counts["wrong_to_wrong"] / counts["changed"] if counts["changed"] else None,
            "pooled_net_gain_points": 100.0 * (counts["rescue"] - counts["capture"]) / found["n_selections"]}


# ---------------------------------------------------------------- main


def build_digest(n_replicates: int, pinned: bool, started: float) -> dict:
    inputs = ["selections.parquet", "selections_swlda8.parquet", "priors.parquet"]
    provenance = {
        **code_provenance(),
        "environment": {**environment(), "pinned": pinned},
        "inputs_sha256": {name: sha256_file(INTERMEDIATE / name) for name in inputs},
        "stored_digests_sha256": {PHANTOM_DIGEST.name: sha256_file(PHANTOM_DIGEST)},
    }
    phantom = json.loads(PHANTOM_DIGEST.read_text())
    priors = pd.read_parquet(INTERMEDIATE / "priors.parquet")
    baseline = pd.read_parquet(selections_path("logistic"))
    by_decoder, checks = {}, {"reproduces_phantom_audit_digest": {}}
    for decoder in DECODERS:
        step = time.time()
        selections = load_selections(decoder, baseline)
        frame = calibrated_audit_frame(decoder, priors, selections)
        _log(f"{decoder}: calibrated frame ({time.time() - step:.0f} s)")
        by_decoder[decoder] = decoder_cells(frame, n_replicates=n_replicates, seed=SEED)
        checks["reproduces_phantom_audit_digest"][decoder] = reproduction_check(
            decoder, by_decoder[decoder], phantom, intervals=n_replicates == N_BOOTSTRAP)
    checks["draft_cross_check_swlda8_all"] = draft_cross_check(by_decoder["swlda8"])
    return {
        "description": "The five decision classes (unchanged correct, unchanged wrong, rescue, capture, "
                       "wrong-to-wrong) of adding the reference prior to the reconstructed decoder, with total "
                       "changes and net gain, pooled and participant-weighted, for all selections, the static "
                       "collection and the dynamic collection",
        **provenance,
        "basis": f"reference prior {PRIMARY_PRIOR}, held-out per-source calibrated equal-weight fusion "
                 "(participant-grouped 5 folds, seed 0, beta 1)",
        "bootstrap": {"replicates": n_replicates, "seed": SEED, "cluster": CLUSTER,
                      "draws": "run_stats.cluster_bootstrap (participants relabelled per draw); every statistic of "
                               "a cell reads the same draws (authorship.validity.bootstrap_statistics)"},
        "decoders": list(DECODERS),
        "collections": list(COLLECTIONS),
        "units": {"participant_weighted_percent_of_selections": "percent of a participant's selections, mean over "
                  "participants", "net_gain_points": "percentage points", "pooled_percent": "percent of all "
                  "selections or of all changes"},
        "definitions": DEFINITIONS,
        "by_decoder": by_decoder,
        "checks": checks,
        "seconds": round(time.time() - started, 1),
    }


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--replicates", type=int, default=N_BOOTSTRAP)
    parser.add_argument("--output", type=Path, default=DIGEST)
    parser.add_argument(OVERRIDE_FLAG, dest="allow_unpinned", action="store_true",
                        help="record a run made outside the pinned environment instead of stopping")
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
