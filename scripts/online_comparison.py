"""The reconstructed neural-only and fused decoders against the archived online decisions.

Each selection carries the symbol the source study's online speller selected (`archive_selected_symbol`).
Three accuracies are read on every selection, each as "the decision equals the target character":

- archived: the archived online decision;
- neural: the argmax of the reconstructed decoder's own posterior (no language prior);
- fused: the argmax of the reconstructed decoder fused with the reference prior (Qwen/Qwen2.5-32B), held-out
  per-source calibrated equal-weight fusion (revision_analyses.load_calibrated_primary: participant-grouped
  5 folds, seed 0, beta 1).

Within each participant the three paired differences are taken selection by selection (a 0/1 indicator
minus a 0/1 indicator) and averaged over the participant's selections; the participant values are then
averaged with equal weight (run_stats.participant_mean). The accuracy of each arm is the same mean of its own
indicator, so every paired difference equals the difference of the participant-weighted accuracies.
Intervals come from one participant-cluster bootstrap per decoder and collection (run_stats.cluster_bootstrap,
2,000 replicates, seed 20260726, participants relabelled per draw), read through
authorship.validity.bootstrap_statistics: the three accuracies and the three differences of a cell are
computed on the same resampled participants, so a contrast resamples the same participants for both arms.

Collections are the decoder-validity strata (authorship.validity.collection_stratum): all selections, the
static collection and online Bayesian dynamic stopping. A selection with no archived symbol is left out of
every arm of every collection and counted in `n_excluded`; it is never scored as a wrong archived decision.
A collection with no selection left has no rates, only a zero count. The online-bigram selections (Study F
DynBigram, whose archived decisions already used a bigram prior) are counted per collection.

The run stops unless it reproduces the stored digests it overlaps: decoder_ladder_digest (neural and fused
accuracy and their difference, all selections and static collection, for both decoders) and
decoder_validity_digest (archived accuracy, all three collections).

Usage (project root, pinned environment, BLAS threads 1):
    python scripts/online_comparison.py [--replicates 2000] [--output output/online_comparison_digest.json]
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
    LADDER_DIGEST,
    LADDER_STRATUM,
    N_BIGRAM_SELECTIONS,
    VALIDITY_DIGEST,
    _clean_block,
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

DIGEST = OUTPUT / "online_comparison_digest.json"
RESULTS_DIGEST = PROJECT / "results" / "digests" / "online_comparison_digest.json"

ARMS = ("archived", "neural", "fused")
CONTRASTS = {
    "fused_minus_archived": ("fused", "archived"),
    "neural_minus_archived": ("neural", "archived"),
    "fused_minus_neural": ("fused", "neural"),
}
STATIC_AND_DYNAMIC = ("static", "dynamic")
# Both sides of a reproduced value come from the same arithmetic on a percentage scale; they may differ
# only by floating-point rounding.
TOLERANCE = 1e-9

DEFINITIONS = {
    "archived": "the archived online decision (archive_selected_symbol) equals the target character",
    "neural": "the argmax of the reconstructed decoder's own posterior equals the target character",
    "fused": "the argmax of the reconstructed decoder fused with the reference prior (held-out per-source "
             "calibrated, beta 1) equals the target character",
    "paired": "per participant, the mean over its selections of one 0/1 indicator minus another, then the "
              "participant-weighted mean (equal to the difference of the participant-weighted accuracies)",
    "unweighted": "the share of selections, every selection counted once",
    "n_excluded": "selections whose archived symbol is missing, left out of every arm of the collection",
    "n_online_bigram": "selections of the Study F DynBigram condition, where the online speller used a bigram "
                       "prior, so the archived decision is not neural-only",
    "collection": "authorship.validity.collection_stratum: static = StudyB CB, StudyF Static, StudyL "
                  "CB/CBCol/RC; dynamic = StudyF Dyn/DynBigram, StudyN Dry/Wet; all = both",
}


def _log(message: str) -> None:
    print(f"[online_comparison] {message}", file=sys.stderr, flush=True)


# ---------------------------------------------------------------- the comparison frame


def correctness_frame(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """One row per selection with a recorded archived decision: participant, collection, online-bigram flag
    and the 0/1 indicators `archived`, `neural` and `fused`. Selections whose archived symbol is missing are
    left out, and counted per collection (`all`, `static`, `dynamic`); they are never scored as wrong. A
    missing target, reconstructed decision, participant or collection stops the run."""
    for column in (CLUSTER, "collection", "target", "neural_choice", "fused_choice", "online_bigram"):
        if frame[column].isna().any():
            raise ValueError(f"{column} has missing values; missing is not zero")
    unknown = set(frame["collection"]) - set(STATIC_AND_DYNAMIC)
    if unknown:
        raise ValueError(f"unknown collections: {sorted(unknown)}")
    recorded = frame["archive"].notna().to_numpy()
    collection = frame["collection"].to_numpy()
    excluded = {"all": int((~recorded).sum())}
    for name in STATIC_AND_DYNAMIC:
        excluded[name] = int((~recorded & (collection == name)).sum())
    kept = frame[recorded]
    target = kept["target"].to_numpy()
    slim = pd.DataFrame({
        CLUSTER: kept[CLUSTER].to_numpy(),
        "collection": kept["collection"].to_numpy(),
        "online_bigram": kept["online_bigram"].to_numpy().astype(int),
        "archived": (kept["archive"].to_numpy() == target).astype(int),
        "neural": (kept["neural_choice"].to_numpy() == target).astype(int),
        "fused": (kept["fused_choice"].to_numpy() == target).astype(int),
    })
    return slim, excluded


# ---------------------------------------------------------------- one cell


def _percent(block: dict) -> dict:
    """A bootstrap block on the 0-1 scale as percent (or percentage points)."""
    return _clean_block({
        key: (100.0 * value if key in ("estimate", "ci_low", "ci_high") else value)
        for key, value in block.items()
    })


def comparison_block(slim: pd.DataFrame, n_replicates: int = N_BOOTSTRAP, seed: int = SEED) -> dict:
    """Accuracy of the three arms, the three paired differences and the plain shares of one collection, from
    one participant-cluster bootstrap in which every statistic reads the same draws. Percent and percentage
    points. An empty collection has no rates (None), never 0."""
    n_selections = int(len(slim))
    block: dict = {"n_selections": n_selections,
                   "n_participants": int(slim[CLUSTER].nunique()) if n_selections else 0,
                   "n_online_bigram": int(slim["online_bigram"].sum()) if n_selections else 0}
    if n_selections == 0:
        block.update({"accuracy": {arm: None for arm in ARMS},
                      "paired": {name: None for name in CONTRASTS},
                      "unweighted": {arm: None for arm in ARMS},
                      "n_correct": {arm: None for arm in ARMS}})
        return block
    data = pd.DataFrame({CLUSTER: slim[CLUSTER].to_numpy()})
    for arm in ARMS:
        data[arm] = slim[arm].to_numpy().astype(int)
    for name, (first, second) in CONTRASTS.items():
        data[name] = data[first] - data[second]

    def statistic(draw: pd.DataFrame) -> dict[str, float]:
        return {name: participant_mean(draw, name) for name in (*ARMS, *CONTRASTS)}

    boot = bootstrap_statistics(data, statistic, cluster_bootstrap=cluster_bootstrap,
                                n_replicates=n_replicates, seed=seed)
    block["accuracy"] = {arm: _percent(boot[arm]) for arm in ARMS}
    block["paired"] = {name: _percent(boot[name]) for name in CONTRASTS}
    block["unweighted"] = {arm: 100.0 * float(slim[arm].mean()) for arm in ARMS}
    block["n_correct"] = {arm: int(slim[arm].sum()) for arm in ARMS}
    return block


def decoder_comparison(frame: pd.DataFrame, n_replicates: int = N_BOOTSTRAP, seed: int = SEED) -> dict[str, dict]:
    """The comparison for one decoder's audit frame, for all selections, the static collection and the
    dynamic collection."""
    slim, excluded = correctness_frame(frame)
    out = {}
    for collection in COLLECTIONS:
        subset = slim if collection == "all" else slim[slim["collection"] == collection]
        started = time.time()
        block = comparison_block(subset, n_replicates=n_replicates, seed=seed)
        block["n_excluded"] = excluded[collection]
        out[collection] = block
        _log(f"{collection}: {block['n_selections']} selections ({time.time() - started:.0f} s)")
    return out


# ---------------------------------------------------------------- reproduction


def _compare(mine, stored, label: str, mismatches: list, scale: float = 1.0) -> float:
    """Record a mismatch when `mine` differs from `stored * scale` by more than the tolerance; the absolute
    difference is returned."""
    if mine is None or stored is None:
        mismatches.append(f"{label}: {mine!r} against {stored!r}")
        return float("nan")
    difference = abs(float(mine) - scale * float(stored))
    if difference > TOLERANCE:
        mismatches.append(f"{label}: {mine!r} != {scale * float(stored)!r}")
    return difference


def _compare_interval(mine: dict, stored: dict, label: str, mismatches: list, intervals: bool) -> tuple[int, float]:
    keys = ("estimate", "ci_low", "ci_high") if intervals else ("estimate",)
    worst = 0.0
    for key in keys:
        worst = max(worst, _compare(mine[key], stored[key], f"{label}.{key}", mismatches, scale=100.0))
    if intervals and mine["bootstrap_replicates"] != stored["bootstrap_replicates"]:
        mismatches.append(f"{label}.bootstrap_replicates: {mine['bootstrap_replicates']} != "
                          f"{stored['bootstrap_replicates']}")
    return len(keys), worst


def reproduction_check(decoder: str, results: dict, fold_temperatures, ladder: dict, validity: dict,
                       intervals: bool) -> dict:
    """Agreement with decoder_ladder_digest (neural and fused accuracy and their difference, all selections
    and static collection) and with decoder_validity_digest (archived accuracy, every collection), or a
    RuntimeError. Intervals are compared when the run uses the stored 2,000 replicates."""
    stored = ladder["by_decoder"][decoder]
    mismatches: list[str] = []
    compared, worst = 0, 0.0
    theirs = json.loads(json.dumps(_json_safe(fold_temperatures)))
    mine = stored["priors"][PRIMARY_PRIOR]["fold_temperatures"]
    if theirs != mine:
        mismatches.append(f"fold_temperatures: {theirs!r} != {mine!r}")
    compared += 1
    for collection, stratum in LADDER_STRATUM.items():
        reference = stored["strata"][stratum]["reference_prior"]
        cell = results[collection]
        for label, found, wanted in (
                ("n_selections", cell["n_selections"], reference["n_selections"]),
                ("n_participants", cell["n_participants"], reference["n_participants"])):
            if found != wanted:
                mismatches.append(f"{collection}.{label}: {found} != {wanted}")
            compared += 1
        for label, block, wanted in (
                ("neural_correct", cell["accuracy"]["neural"], reference["neural_correct"]),
                ("fused_correct", cell["accuracy"]["fused"], reference["fused_correct"]),
                ("accuracy_gain", cell["paired"]["fused_minus_neural"], reference["accuracy_gain"])):
            count, difference = _compare_interval(block, wanted, f"{collection}.{label}", mismatches, intervals)
            compared += count
            worst = max(worst, difference)
    other_intervals = {}
    for collection in COLLECTIONS:
        reference = validity["accuracy_agreement"]["by_stratum"][collection]
        cell = results[collection]
        for label, found, wanted in (("n_selections", cell["n_selections"], reference["n_selections"]),
                                     ("n_participants", cell["n_participants"], reference["n_participants"])):
            if found != wanted:
                mismatches.append(f"validity {collection}.{label}: {found} != {wanted}")
            compared += 1
        stored_archived = reference["entries"]["online"]["accuracy_participant_weighted"]
        mine_archived = cell["accuracy"]["archived"]
        # decoder_validity_digest bootstraps all participants once and takes each collection's rows inside every
        # draw, whereas the ladder and this digest bootstrap each collection's own participants. The two designs
        # give the same point estimate and, for all selections, the same interval; for a collection they differ.
        same_draws = collection == "all"
        count, difference = _compare_interval(mine_archived, stored_archived, f"validity {collection}.archived",
                                              mismatches, intervals and same_draws)
        compared += count
        worst = max(worst, difference)
        if not same_draws:
            other_intervals[collection] = {
                "this_digest": [mine_archived["ci_low"], mine_archived["ci_high"]],
                "decoder_validity_digest": [100.0 * stored_archived["ci_low"], 100.0 * stored_archived["ci_high"]]}
    if mismatches:
        raise RuntimeError(f"{decoder}: differs from the stored digests in {len(mismatches)} values: "
                           f"{mismatches[:10]}")
    return {"n_values_compared": compared, "n_mismatches": 0, "max_abs_difference": worst,
            "intervals_compared": bool(intervals),
            "compared_with": [LADDER_DIGEST.name, VALIDITY_DIGEST.name],
            "archived_accuracy_interval_other_bootstrap_design": other_intervals}


# ---------------------------------------------------------------- main


def build_digest(args_replicates: int, pinned: bool, started: float) -> dict:
    # Provenance is read before the analysis, so it describes the code and inputs that ran.
    inputs = ["selections.parquet", "selections_swlda8.parquet", "priors.parquet"]
    provenance = {
        **code_provenance(),
        "environment": {**environment(), "pinned": pinned},
        "inputs_sha256": {name: sha256_file(INTERMEDIATE / name) for name in inputs},
        "stored_digests_sha256": {path.name: sha256_file(path) for path in (LADDER_DIGEST, VALIDITY_DIGEST)},
    }
    ladder = json.loads(LADDER_DIGEST.read_text())
    validity = json.loads(VALIDITY_DIGEST.read_text())
    priors = pd.read_parquet(INTERMEDIATE / "priors.parquet")
    baseline = pd.read_parquet(selections_path("logistic"))

    results, checks = {}, {"reproduces_decoder_ladder_and_validity_digests": {}}
    for decoder in DECODERS:
        step = time.time()
        selections = load_selections(decoder, baseline)
        frame = calibrated_audit_frame(decoder, priors, selections)
        _log(f"{decoder}: calibrated frame ({time.time() - step:.0f} s)")
        results[decoder] = decoder_comparison(frame, n_replicates=args_replicates, seed=SEED)
        checks["reproduces_decoder_ladder_and_validity_digests"][decoder] = reproduction_check(
            decoder, results[decoder], frame.attrs["fold_temperatures"], ladder, validity,
            intervals=args_replicates == N_BOOTSTRAP)
        _log(f"{decoder}: reproduces the stored digests")
    n_bigram = results["swlda8"]["all"]["n_online_bigram"]
    if n_bigram != N_BIGRAM_SELECTIONS:
        raise RuntimeError(f"online-bigram selections: {n_bigram}, expected {N_BIGRAM_SELECTIONS}")
    checks["online_bigram_selections"] = {"n": n_bigram, "expected": N_BIGRAM_SELECTIONS}
    static = results["swlda8"]["static"]["paired"]["fused_minus_neural"]
    checks["static_fused_minus_neural_swlda8"] = {
        "this_digest": {key: static[key] for key in ("estimate", "ci_low", "ci_high")},
        "decoder_ladder_digest": {
            key: 100.0 * ladder["by_decoder"]["swlda8"]["strata"]["static"]["reference_prior"][
                "accuracy_gain"][key] for key in ("estimate", "ci_low", "ci_high")},
        "units": "percentage points",
    }

    def by_cell(keep) -> dict:
        return {decoder: {collection: keep(results[decoder][collection]) for collection in COLLECTIONS}
                for decoder in DECODERS}

    count_keys = ("n_selections", "n_participants", "n_excluded", "n_online_bigram", "n_correct")
    digest = {
        "description": "Accuracy of the archived online decisions, of the reconstructed neural-only decoder "
                       "and of the reconstructed fused decoder (reference prior, calibrated) on the same "
                       "selections, with the three paired differences, participant-weighted, for all "
                       "selections, the static collection and the dynamic collection",
        **provenance,
        "basis": f"reference prior {PRIMARY_PRIOR}, held-out per-source calibrated equal-weight fusion "
                 "(participant-grouped 5 folds, seed 0, beta 1)",
        "bootstrap": {"replicates": args_replicates, "seed": SEED, "cluster": CLUSTER,
                      "draws": "run_stats.cluster_bootstrap (participants relabelled per draw); the three "
                               "accuracies and three differences of a cell read the same draws "
                               "(authorship.validity.bootstrap_statistics)",
                      "weighting": "participant-weighted (mean of participant means)"},
        "decoders": list(DECODERS),
        "collections": list(COLLECTIONS),
        "units": {"accuracy": "percent, participant-weighted", "paired": "percentage points, "
                  "participant-weighted", "unweighted": "percent of selections"},
        "definitions": DEFINITIONS,
        "accuracy": by_cell(lambda cell: {
            **cell["accuracy"], **{key: cell[key] for key in count_keys}}),
        "paired": by_cell(lambda cell: cell["paired"]),
        "unweighted": by_cell(lambda cell: cell["unweighted"]),
        "checks": checks,
    }
    digest["seconds"] = round(time.time() - started, 1)
    return digest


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
