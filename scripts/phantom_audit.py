"""Event-level audit of phantom agreement and prior capture against the archived online decisions.

Each selection carries the symbol the source study's online speller selected (`archive_selected_symbol`).
A phantom-agreement event (fused choice correct while the reconstructed neural choice is wrong) whose
archived online decision was also wrong is corroborated: the online system, too, did not reach the target
character from the EEG alone. An event whose archived decision was correct may instead come from the
reconstruction. Prior capture (neural choice correct, fused choice wrong) is audited the same way.

Basis: reference prior Qwen/Qwen2.5-32B, held-out per-source calibrated equal-weight fusion
(revision_analyses.load_calibrated_primary: participant-grouped 5 folds, seed 0, beta 1), for SWLDA with
the 8 online channels (swlda8, headline) and the logistic decoder. Collections are the decoder-validity
strata (authorship.validity.collection_stratum): all selections, static collection and online Bayesian
dynamic stopping. The online-bigram selections are the Study F DynBigram condition (348 selections).

For every decoder, event and collection the digest gives the number of events and how the archived
online decision fell: wrong with the same symbol as the reconstructed neural choice, wrong with another
symbol, or correct, with the number of events in the online-bigram condition. Derived, each with 2,000
participant-cluster bootstrap replicates (run_stats.cluster_bootstrap, seed 20260726, participants
relabelled per draw; all statistics of one block read the same draws):

- corroborated phantom agreement per 100 selections (phantom agreement with the archived decision also
  wrong), participant-weighted over every selection of the collection;
- enrichment: P(archived wrong | phantom event) and P(archived wrong | neural error of the same decoder),
  each averaged over the participants with at least one such selection (a participant without one has no
  rate; it is left out, never counted as 0), and their difference on the same draws. Two within-participant
  contrasts over the participants who have both kinds of selection: phantom events against the neural
  errors the prior did not rescue, and against those of them on which the target ranked second in the
  neural posterior (near misses, the errors a prior can reverse); each as the mean of participant
  differences and as a Mantel-Haenszel risk difference across participants. For the logistic decoder the
  comparison with SWLDA's neural errors is added (a measure of decoder mismatch);
- observed minus permuted phantom agreement in percentage points, on the permutable selections of Table
  S39's context-permutation control: per selection, phantom agreement with the correct context minus its
  mean over the 200 stored stratified permuted-context draws (seeds 0 to 199), with temperatures fitted
  once on the real permutable subset and applied to every draw; participant-weighted.

The run refuses to write the digest unless it reproduces decoder_ladder_digest exactly: the fold
temperatures, participant-weighted phantom agreement and prior capture with their intervals (all
selections and static collection), and the permutation control's real and permuted means.

Usage (project root, pinned environment, BLAS threads 1):
    python scripts/phantom_audit.py [--replicates 2000] [--output output/phantom_audit_digest.json]
writes the digest to output/ and copies it to results/digests/ (default output only).
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "scripts"))

from authorship.attribution import attribution_row, fuse  # noqa: E402
from authorship.grid import symbol_index  # noqa: E402
from authorship.provenance import (  # noqa: E402
    OVERRIDE_FLAG,
    code_provenance,
    environment,
    require_pinned_environment,
    sha256_file,
)
from authorship.validity import bootstrap_statistics, collection_stratum  # noqa: E402
from decoder_validity import BIGRAM_CELL, selections_path  # noqa: E402
from revision_analyses import load_calibrated_primary  # noqa: E402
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
    participant_mean,
    permutable_selections,
    stratified_permutation_frames,
)

DIGEST = OUTPUT / "phantom_audit_digest.json"
RESULTS_DIGEST = PROJECT / "results" / "digests" / "phantom_audit_digest.json"
LADDER_DIGEST = PROJECT / "results" / "digests" / "decoder_ladder_digest.json"
VALIDITY_DIGEST = PROJECT / "results" / "digests" / "decoder_validity_digest.json"
PERMUTATIONS = INTERMEDIATE / "permuted_context_selections_stratified.parquet"
ATTRIBUTION = INTERMEDIATE / "attribution.parquet"

DECODERS = ("swlda8", "logistic")
REFERENCE_DECODER = "swlda8"
EVENTS = ("phantom_agreement", "prior_capture")
COLLECTIONS = ("all", "static", "dynamic")
LADDER_STRATUM = {"all": "full", "static": "static"}
KEY_COLUMNS = ["relative_path", "trial_number"]
N_BIGRAM_SELECTIONS = 348
COUNT_COLUMNS = ("archived_wrong_same_symbol", "archived_wrong_other_symbol", "archived_correct")

DEFINITIONS = {
    "phantom_agreement": "fused choice equals the target character while the decoder's own (neural-only) "
                         "choice does not (authorship.attribution.attribution_row)",
    "prior_capture": "the decoder's neural-only choice equals the target character while the fused choice "
                     "does not",
    "archived_wrong_same_symbol": "the archived online decision is wrong and equals the decoder's neural-only "
                                  "choice (for prior capture the neural-only choice is the target character, "
                                  "so this is 0 by construction)",
    "archived_wrong_other_symbol": "the archived online decision is wrong and differs from the decoder's "
                                   "neural-only choice",
    "archived_correct": "the archived online decision equals the target character",
    "archived_wrong_fused_symbol": "the archived online decision is wrong and equals the fused choice (0 by "
                                   "construction for phantom agreement)",
    "online_bigram": "events in the Study F DynBigram condition, where the online speller used a bigram prior "
                     "(so its archived decision is not neural-only); online_bigram_by_archive splits them by how "
                     "the archived decision fell",
    "nonrescued_neural_error": "a neural error of the decoder that is not a phantom-agreement event (the fused "
                               "choice is wrong too)",
    "near_miss_error": "a non-rescued neural error on which the target character ranked second in the decoder's "
                       "own posterior (selections p_neural, before calibration): exactly one symbol strictly above "
                       "it. The calibrated frame's neural_rank_of_target is not used, because calibration floors "
                       "probabilities at 1e-12 and so ties a target far down the posterior with the other small "
                       "values",
    "collection": "authorship.validity.collection_stratum: static = StudyB CB, StudyF Static, StudyL "
                  "CB/CBCol/RC; dynamic = StudyF Dyn/DynBigram, StudyN Dry/Wet; all = both",
    "corroborated_phantom": "phantom agreement with the archived online decision also wrong (either symbol), "
                            "per 100 selections, participant-weighted over every selection of the collection",
    "enrichment": "P(archived online decision wrong | phantom event) and P(archived wrong | neural error of "
                  "the same decoder), each the mean over participants with at least one such selection of "
                  "their own proportion (participants without one have no rate and are left out), and their "
                  "difference on the same bootstrap draws; proportions (0 to 1). The separate-set rates "
                  "average over different participants and are not a like-for-like contrast. "
                  "within_participant_nonrescued and within_participant_near_miss compare, over the participants "
                  "with at least one phantom event and at least one comparator error, each participant's own "
                  "P(archived wrong | phantom) with its own P(archived wrong | comparator): the mean of "
                  "participant differences (difference) and the Mantel-Haenszel risk difference with weights "
                  "n_phantom*n_comparator/(n_phantom+n_comparator) (mantel_haenszel_difference); a participant "
                  "drawn twice in a replicate counts twice, and a replicate with no eligible participant is "
                  "dropped (bootstrap_replicates). For the logistic decoder the comparison against SWLDA's "
                  "(swlda8) neural errors is added; it measures decoder mismatch, since the logistic decoder is "
                  "not a reconstruction of the online classifier",
    "observed_minus_permuted_phantom": "per permutable selection, phantom agreement with the correct context "
                                       "minus its mean over the stored stratified permuted-context draws, "
                                       "participant-weighted, in percentage points; temperatures fitted once on "
                                       "the real permutable subset (as Table S39) and applied to every draw. "
                                       "The permutable selections are every selection with a non-empty context "
                                       "except one alone in its permutation stratum; first characters, whose "
                                       "context is empty, are left out, so the observed rate on these rows "
                                       "(permutation_detail.*.observed_pp) is not the all-selection rate",
    "rates": "participant-weighted phantom agreement and prior capture (proportions), as "
             "decoder_ladder_digest.by_decoder.<decoder>.strata.<stratum>.reference_prior",
}


def _log(message: str) -> None:
    print(f"[phantom_audit] {message}", file=sys.stderr, flush=True)


def _indicator(values, name: str) -> np.ndarray:
    """A 0/1 integer array; a missing value stops the run (missing is not zero)."""
    series = pd.Series(values)
    if series.isna().any():
        raise ValueError(f"{name} has missing values; missing is not zero")
    as_float = series.astype(float).to_numpy()
    if not np.isin(as_float, (0.0, 1.0)).all():
        raise ValueError(f"{name} must hold only 0/1 or booleans")
    return as_float.astype(int)


# ---------------------------------------------------------------- the audit frame


def audit_frame(calibrated: pd.DataFrame, selections: pd.DataFrame) -> pd.DataFrame:
    """One row per selection: participant, collection, online-bigram flag, the target, neural-only, fused and
    archived symbols (grid indices), and the event indicators. Row order is that of `selections`."""
    if len(calibrated) != len(selections):
        raise ValueError("the calibrated frame and the selections differ in length")
    if not np.array_equal(calibrated[CLUSTER].to_numpy(), selections[CLUSTER].to_numpy()):
        raise ValueError("the calibrated frame is not row-aligned with the selections")
    for column in ("archive_selected_symbol", "target_symbol", "study", "condition"):
        if selections[column].isna().any():
            raise ValueError(f"{column} has missing values; missing is not zero")
    target = selections["target_symbol"].map(symbol_index).to_numpy()
    archive = selections["archive_selected_symbol"].map(symbol_index).to_numpy()
    archive_correct = _indicator(selections["archive_correct"], "archive_correct")
    if not np.array_equal((archive == target).astype(int), archive_correct):
        raise ValueError("archive_correct disagrees with archive_selected_symbol")
    neural = calibrated["neural_only_symbol"].map(symbol_index).to_numpy()
    fused = calibrated["emitted_symbol"].map(symbol_index).to_numpy()
    neural_correct = _indicator(calibrated["neural_correct"], "neural_correct")
    fused_correct = _indicator(calibrated["fused_correct"], "fused_correct")
    phantom = _indicator(calibrated["phantom_agreement"], "phantom_agreement")
    capture = _indicator(calibrated["prior_capture"], "prior_capture")
    # The target's rank in the decoder's own posterior (selections.p_neural, before calibration): the number
    # of symbols strictly above it. The calibrated frame's neural_rank_of_target is not read: calibration
    # floors probabilities at 1e-12, which ties a target far down the posterior with the other small values.
    posterior = np.stack(selections["p_neural"].map(lambda value: np.asarray(value, dtype=float)).to_numpy())
    if not np.isfinite(posterior).all():
        raise ValueError("p_neural has missing values; missing is not zero")
    rank = (posterior > posterior[np.arange(len(target)), target][:, None]).sum(axis=1)
    if not np.array_equal(posterior.argmax(axis=1), neural):
        raise ValueError("the decoder's posterior argmax differs from the neural-only choice")
    if ((neural_correct == 1) & (rank != 0)).any():
        raise ValueError("the target's rank disagrees with neural_correct")
    if not (np.array_equal(neural_correct, (neural == target).astype(int))
            and np.array_equal(fused_correct, (fused == target).astype(int))):
        raise ValueError("the correctness indicators disagree with the symbols")
    if not (np.array_equal(phantom, fused_correct * (1 - neural_correct))
            and np.array_equal(capture, neural_correct * (1 - fused_correct))):
        raise ValueError("the event indicators disagree with their definitions")
    cells = list(zip(selections["study"], selections["condition"]))
    return pd.DataFrame({
        CLUSTER: selections[CLUSTER].to_numpy(),
        "collection": [collection_stratum(study, condition) for study, condition in cells],
        "online_bigram": np.array([cell == BIGRAM_CELL for cell in cells], dtype=int),
        "target": target,
        "neural_choice": neural,
        "fused_choice": fused,
        "archive": archive,
        "archive_wrong": 1 - archive_correct,
        "neural_error": 1 - neural_correct,
        "phantom_agreement": phantom,
        "prior_capture": capture,
        "target_rank": rank,
        "nonrescued_error": (1 - neural_correct) * (1 - phantom),
        "near_miss_error": ((1 - neural_correct) * (1 - phantom) * (rank == 1)).astype(int),
    })


def collection_frames(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """The three collections as row subsets, each in selection order."""
    return {
        "all": frame,
        "static": frame[frame["collection"] == "static"],
        "dynamic": frame[frame["collection"] == "dynamic"],
    }


def event_counts(frame: pd.DataFrame, event: str) -> dict[str, int]:
    """How the archived online decision fell on one kind of event."""
    events = frame[_indicator(frame[event], event) == 1]
    wrong = events["archive_wrong"].to_numpy() == 1
    same = events["archive"].to_numpy() == events["neural_choice"].to_numpy()
    fused = events["archive"].to_numpy() == events["fused_choice"].to_numpy()
    bigram = events["online_bigram"].to_numpy() == 1
    return {
        "n": int(len(events)),
        "n_participants": int(events[CLUSTER].nunique()),
        "archived_wrong_same_symbol": int((wrong & same).sum()),
        "archived_wrong_other_symbol": int((wrong & ~same).sum()),
        "archived_correct": int((~wrong).sum()),
        "archived_wrong_fused_symbol": int((wrong & fused).sum()),
        "online_bigram": int(events["online_bigram"].sum()),
        "online_bigram_by_archive": {
            "archived_wrong_same_symbol": int((bigram & wrong & same).sum()),
            "archived_wrong_other_symbol": int((bigram & wrong & ~same).sum()),
            "archived_correct": int((bigram & ~wrong).sum()),
        },
    }


# ---------------------------------------------------------------- rates


def _clean_block(block: dict) -> dict:
    """NaN (no participant with a selection in the denominator) becomes None: no rate, never 0."""
    return {key: (None if isinstance(value, float) and not math.isfinite(value) else value)
            for key, value in block.items()}


def _rate_among(data: pd.DataFrame, condition: str, outcome: str = "archive_wrong") -> float:
    subset = data[data[condition] == 1]
    if subset.empty:
        return float("nan")
    return float(subset.groupby(CLUSTER)[outcome].mean().mean())


def _archive_wrong_by_participant(data: pd.DataFrame, condition: str) -> pd.DataFrame:
    """Per participant (cluster label), the number of selections meeting `condition` that the archived online
    decision got wrong, and their number."""
    return data[data[condition] == 1].groupby(CLUSTER)["archive_wrong"].agg(["sum", "size"])


def _paired(phantom: pd.DataFrame, comparator: pd.DataFrame) -> dict:
    common = phantom.index.intersection(comparator.index)
    if len(common) == 0:
        nan = float("nan")
        return {"p_phantom": nan, "p_comparator": nan, "difference": nan, "mantel_haenszel_difference": nan,
                "n_participants": 0, "n_phantom_events": 0, "n_comparator_events": 0}
    first, second = phantom.loc[common], comparator.loc[common]
    p_first = first["sum"] / first["size"]
    p_second = second["sum"] / second["size"]
    weight = first["size"] * second["size"] / (first["size"] + second["size"])
    return {
        "p_phantom": float(p_first.mean()),
        "p_comparator": float(p_second.mean()),
        "difference": float((p_first - p_second).mean()),
        "mantel_haenszel_difference": float((weight * (p_first - p_second)).sum() / weight.sum()),
        "n_participants": int(len(common)),
        "n_phantom_events": int(first["size"].sum()),
        "n_comparator_events": int(second["size"].sum()),
    }


def within_participant_rates(data: pd.DataFrame, comparator: str) -> dict:
    """Over the participants (cluster labels) with at least one phantom event and at least one `comparator`
    selection: the mean of their own P(archived wrong | phantom), of their own P(archived wrong | comparator),
    of the difference, and the Mantel-Haenszel risk difference across them; NaN when no participant has both.
    A participant drawn twice in a bootstrap replicate carries two labels and counts twice."""
    return _paired(_archive_wrong_by_participant(data, "phantom_agreement"),
                   _archive_wrong_by_participant(data, comparator))


WITHIN_COMPARATORS = {"nonrescued": "nonrescued_error", "near_miss": "near_miss_error"}


def rate_block(frame: pd.DataFrame, n_replicates: int = N_BOOTSTRAP, seed: int = SEED,
               reference_column: str | None = None) -> dict[str, dict]:
    """Participant-weighted rates of one collection from one participant-cluster bootstrap (every statistic
    reads the same draws): phantom agreement and prior capture (proportions), corroborated phantom agreement
    per 100 selections, P(archived wrong | phantom event), P(archived wrong | neural error) and their
    difference; with `reference_column` (another decoder's neural-error indicator on the same rows), also
    P(archived wrong | that error) and the difference from it."""
    columns = ["phantom_agreement", "prior_capture", "neural_error", "archive_wrong"]
    if reference_column is not None:
        columns.append(reference_column)
    slim = pd.DataFrame({CLUSTER: frame[CLUSTER].to_numpy()})
    for column in columns:
        slim[column] = _indicator(frame[column].to_numpy(), column)
    slim["corroborated_phantom"] = slim["phantom_agreement"] * slim["archive_wrong"]
    slim["nonrescued_error"] = slim["neural_error"] * (1 - slim["phantom_agreement"])
    slim["near_miss_error"] = _indicator(frame["near_miss_error"].to_numpy(), "near_miss_error")
    if (slim["near_miss_error"] > slim["nonrescued_error"]).any():
        raise ValueError("a near-miss error must be a non-rescued neural error")

    def statistic(data: pd.DataFrame) -> dict[str, float]:
        out = {
            "phantom_agreement": participant_mean(data, "phantom_agreement"),
            "prior_capture": participant_mean(data, "prior_capture"),
            "corroborated_phantom": 100.0 * participant_mean(data, "corroborated_phantom"),
            "p_archived_wrong_given_phantom": _rate_among(data, "phantom_agreement"),
            "p_archived_wrong_given_neural_error": _rate_among(data, "neural_error"),
        }
        out["difference"] = out["p_archived_wrong_given_phantom"] - out["p_archived_wrong_given_neural_error"]
        out["p_archived_wrong_given_nonrescued_neural_error"] = _rate_among(data, "nonrescued_error")
        out["p_archived_wrong_given_near_miss_error"] = _rate_among(data, "near_miss_error")
        phantom = _archive_wrong_by_participant(data, "phantom_agreement")
        for name, column in WITHIN_COMPARATORS.items():
            paired = _paired(phantom, _archive_wrong_by_participant(data, column))
            for key in ("p_phantom", "p_comparator", "difference", "mantel_haenszel_difference"):
                out[f"within_{name}_{key}"] = paired[key]
        if reference_column is not None:
            out["p_archived_wrong_given_reference_neural_error"] = _rate_among(data, reference_column)
            out["difference_vs_reference_neural_error"] = (
                out["p_archived_wrong_given_phantom"] - out["p_archived_wrong_given_reference_neural_error"])
        return out

    boot = bootstrap_statistics(slim, statistic, cluster_bootstrap=cluster_bootstrap,
                                n_replicates=n_replicates, seed=seed)
    return {name: _clean_block(block) for name, block in boot.items()}


def enrichment_counts(frame: pd.DataFrame, condition: str) -> dict[str, int]:
    rows = frame[_indicator(frame[condition], condition) == 1]
    return {"n": int(len(rows)), "archived_wrong": int(rows["archive_wrong"].sum()),
            "n_participants": int(rows[CLUSTER].nunique())}


def observed_minus_permuted(frame: pd.DataFrame, n_replicates: int = N_BOOTSTRAP, seed: int = SEED) -> dict:
    """Participant-weighted phantom agreement with the correct context, its permuted-context mean and their
    difference, in percentage points, from one participant-cluster bootstrap. `frame` has one row per
    permutable selection: CLUSTER, observed_phantom (0/1) and permuted_phantom_mean (mean over the draws)."""
    permuted = frame["permuted_phantom_mean"].astype(float).to_numpy()
    if not np.isfinite(permuted).all():
        raise ValueError("permuted_phantom_mean has missing values; missing is not zero")
    slim = pd.DataFrame({
        CLUSTER: frame[CLUSTER].to_numpy(),
        "observed": _indicator(frame["observed_phantom"].to_numpy(), "observed_phantom").astype(float),
        "permuted": permuted,
    })
    slim["difference"] = slim["observed"] - slim["permuted"]

    def statistic(data: pd.DataFrame) -> dict[str, float]:
        return {name: 100.0 * participant_mean(data, name) for name in ("observed", "permuted", "difference")}

    boot = bootstrap_statistics(slim, statistic, cluster_bootstrap=cluster_bootstrap,
                                n_replicates=n_replicates, seed=seed)
    return {name: _clean_block(block) for name, block in boot.items()}


# ---------------------------------------------------------------- real data


def load_selections(decoder: str, baseline: pd.DataFrame | None = None) -> pd.DataFrame:
    """One decoder's selections, row-aligned with the logistic table and with the same archive record."""
    table = pd.read_parquet(selections_path(decoder))
    if baseline is None or decoder == "logistic":
        return table
    shared = KEY_COLUMNS + [CLUSTER, "study", "condition", "target_symbol", "archive_selected_symbol",
                            "archive_correct", "context_prefix"]
    if len(table) != len(baseline) or not table[shared].reset_index(drop=True).equals(
            baseline[shared].reset_index(drop=True)):
        raise ValueError(f"selections for {decoder} are not row-aligned with the logistic table")
    return table


def calibrated_audit_frame(decoder: str, priors: pd.DataFrame | None = None,
                           selections: pd.DataFrame | None = None) -> pd.DataFrame:
    """The audit frame of one decoder under the reference prior, calibrated as decoder_ladder does."""
    if priors is None:
        priors = pd.read_parquet(INTERMEDIATE / "priors.parquet")
    if selections is None:
        baseline = pd.read_parquet(selections_path("logistic"))
        selections = load_selections(decoder, baseline)
    calibrated = load_calibrated_primary(selections, priors, PRIMARY_PRIOR)
    if not calibrated[KEY_COLUMNS].reset_index(drop=True).equals(selections[KEY_COLUMNS].reset_index(drop=True)):
        raise ValueError(f"{decoder}: the calibrated frame is not in selection order")
    frame = audit_frame(calibrated, selections)
    frame.attrs["fold_temperatures"] = calibrated.attrs.get("fold_temperatures")
    return frame


def permutation_rows(selections: pd.DataFrame, priors: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Per permutable selection: phantom agreement with the correct context and its mean over the stored
    stratified permuted-context draws, built exactly as decoder_ladder.permutation_task (Table S39)."""
    permutable_with_id = permutable_selections(selections, keep_row_id=True)
    raw = full_prior_frame(permutable_with_id, priors, PRIMARY_PRIOR, extra_columns=("selection_row_id",))
    calibrated = calibrated_attribution_frame(raw, group_column=CLUSTER, n_folds=5, seed=0)
    lookup = calibrated[["selection_row_id", "t_neural_used", "t_lm_used"]]
    frames = stratified_permutation_frames(selections, priors, PRIMARY_PRIOR)
    calibrated_frames = calibrated_stratified_permutation_frames(frames, lookup)
    ids = calibrated["selection_row_id"].to_numpy()
    position = pd.Series(np.arange(len(ids)), index=ids)
    hits = np.empty((len(frames), len(ids)))
    for draw, (frame, calibrated_frame) in enumerate(zip(frames, calibrated_frames)):
        if len(frame) != len(calibrated_frame) or len(frame) != len(ids):
            raise ValueError("a permuted draw does not cover exactly the permutable selections")
        order = frame["selection_row_id"].map(position)
        if order.isna().any() or order.nunique() != len(ids):
            raise ValueError("a permuted draw does not cover exactly the permutable selections")
        values = [
            attribution_row(np.asarray(neural), np.asarray(prior),
                            fuse(np.asarray(neural), np.asarray(prior)), int(target))["phantom_agreement"]
            for neural, prior, target in zip(calibrated_frame["p_neural"], calibrated_frame["p_lm"],
                                             calibrated_frame["target_index"])
        ]
        row = np.empty(len(ids))
        row[order.to_numpy(dtype=int)] = np.asarray(values, dtype=float)
        hits[draw] = row
    rows = pd.DataFrame({
        "selection_row_id": ids,
        CLUSTER: calibrated[CLUSTER].to_numpy(),
        "observed_phantom": _indicator(calibrated["phantom_agreement"].to_numpy(), "phantom_agreement"),
        "permuted_phantom_mean": hits.mean(axis=0),
    })
    return rows, {"hits": hits, "fold_temperatures": calibrated.attrs.get("fold_temperatures"),
                  "n_draws": len(frames),
                  "nonempty_context": (selections["context_prefix"] != "").to_numpy()}


def attribution_check(selections: pd.DataFrame, frame: pd.DataFrame) -> dict:
    """The logistic decoder's raw-fusion attribution rows (reference prior, beta 1) carry the same archived
    symbol and the same neural-only choice as the calibrated audit frame."""
    stored = pd.read_parquet(ATTRIBUTION, columns=["prior_model", "beta"] + KEY_COLUMNS
                             + ["archive_selected_symbol", "neural_only_symbol"])
    stored = stored[(stored["prior_model"] == PRIMARY_PRIOR) & (stored["beta"] == 1.0)]
    merged = selections[KEY_COLUMNS].reset_index(drop=True).merge(stored, on=KEY_COLUMNS, how="left",
                                                                  validate="one_to_one")
    if merged["archive_selected_symbol"].isna().any():
        raise ValueError("attribution.parquet lacks a selection of the reference prior at beta 1")
    archive_same = int((merged["archive_selected_symbol"].map(symbol_index).to_numpy()
                        == frame["archive"].to_numpy()).sum())
    if archive_same != len(frame):
        raise ValueError("attribution.parquet and selections.parquet disagree on the archived symbol")
    neural_same = int((merged["neural_only_symbol"].map(symbol_index).to_numpy()
                       == frame["neural_choice"].to_numpy()).sum())
    return {"n_rows": int(len(merged)), "archive_symbol_equal": archive_same,
            "raw_neural_choice_equal_calibrated": neural_same}


# ---------------------------------------------------------------- reproduction


def _json_safe(value):
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        value = float(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _require_equal(mine, stored, label: str, mismatches: list) -> None:
    if mine != stored:
        mismatches.append(f"{label}: {mine!r} != {stored!r}")


def reproduction_check(decoder: str, rates: dict, permutation: dict, fold_temperatures, permutation_folds,
                       ladder: dict, intervals: bool) -> dict:
    """Exact equality with decoder_ladder_digest, or a RuntimeError."""
    stored = ladder["by_decoder"][decoder]
    mismatches: list[str] = []
    compared = 0
    _require_equal(json.loads(json.dumps(_json_safe(fold_temperatures))),
                   stored["priors"][PRIMARY_PRIOR]["fold_temperatures"], "fold_temperatures", mismatches)
    _require_equal(json.loads(json.dumps(_json_safe(permutation_folds))),
                   stored["permutation_control"]["fold_temperatures"], "permutation fold_temperatures", mismatches)
    compared += 2
    for collection, stratum in LADDER_STRATUM.items():
        reference = stored["strata"][stratum]["reference_prior"]
        for measure in ("phantom_agreement", "prior_capture"):
            mine, theirs = rates[collection][measure], reference[measure]
            keys = ("estimate", "ci_low", "ci_high", "bootstrap_replicates") if intervals else ("estimate",)
            for key in keys:
                _require_equal(mine[key], theirs[key], f"{collection}.{measure}.{key}", mismatches)
                compared += 1
        control = stored["permutation_control"]["strata"][stratum]
        detail = permutation[collection]
        for mine, theirs, label in (
                (detail["n_selections_permutable"], control["n_selections_permutable"], "n_selections_permutable"),
                (detail["n_participants"], control["n_participants"], "n_participants"),
                (detail["real_phantom_agreement_unweighted"], control["real_context"]["phantom_agreement_mean"],
                 "real phantom agreement"),
                (detail["permuted_phantom_agreement_unweighted"],
                 control["permuted_context_null"]["phantom_agreement_null_mean"], "permuted phantom agreement"),
                (detail["n_draws"], control["permuted_context_null"]["n_permutations"], "n_draws")):
            _require_equal(mine, theirs, f"{collection}.permutation.{label}", mismatches)
            compared += 1
    if mismatches:
        raise RuntimeError(f"{decoder}: differs from decoder_ladder_digest in {len(mismatches)} values: "
                           f"{mismatches[:10]}")
    return {"n_values_compared": compared, "n_mismatches": 0, "intervals_compared": bool(intervals),
            "compared_with": LADDER_DIGEST.name}


# ---------------------------------------------------------------- one decoder


def decoder_audit(decoder: str, frame: pd.DataFrame, permutation: pd.DataFrame, extras: dict,
                  n_replicates: int, reference: pd.DataFrame | None) -> dict:
    frames = collection_frames(frame)
    out: dict = {"audit": {event: {} for event in EVENTS}, "corroborated_phantom": {}, "enrichment": {},
                 "observed_minus_permuted_phantom": {}, "permutation_detail": {}, "rates": {}}
    for event in EVENTS:
        for collection, subset in frames.items():
            out["audit"][event][collection] = event_counts(subset, event)
    if reference is not None:
        frame = frame.assign(reference_neural_error=reference["neural_error"].to_numpy())
        frames = collection_frames(frame)
    by_row_collection = frame["collection"].to_numpy()
    hits = extras["hits"]
    for collection, subset in frames.items():
        started = time.time()
        block = rate_block(subset, n_replicates=n_replicates, seed=SEED,
                           reference_column="reference_neural_error" if reference is not None else None)
        out["rates"][collection] = {
            "phantom_agreement": block["phantom_agreement"],
            "prior_capture": block["prior_capture"],
            "n_selections": int(len(subset)),
            "n_participants": int(subset[CLUSTER].nunique()),
        }
        out["corroborated_phantom"][collection] = block["corroborated_phantom"]
        enrichment = {
            "p_archived_wrong_given_phantom": block["p_archived_wrong_given_phantom"],
            "p_archived_wrong_given_neural_error": block["p_archived_wrong_given_neural_error"],
            "difference": block["difference"],
            "comparator": f"neural errors of {decoder}",
            "counts": {"phantom_agreement": enrichment_counts(subset, "phantom_agreement"),
                       "neural_error": enrichment_counts(subset, "neural_error"),
                       "nonrescued_neural_error": enrichment_counts(subset, "nonrescued_error"),
                       "near_miss_error": enrichment_counts(subset, "near_miss_error")},
            "p_archived_wrong_given_nonrescued_neural_error": block["p_archived_wrong_given_nonrescued_neural_error"],
            "p_archived_wrong_given_near_miss_error": block["p_archived_wrong_given_near_miss_error"],
        }
        for name, column in WITHIN_COMPARATORS.items():
            sizes = within_participant_rates(subset, column)
            enrichment[f"within_participant_{name}"] = {
                "comparator": column,
                "p_archived_wrong_given_phantom": block[f"within_{name}_p_phantom"],
                "p_archived_wrong_given_comparator": block[f"within_{name}_p_comparator"],
                "difference": block[f"within_{name}_difference"],
                "mantel_haenszel_difference": block[f"within_{name}_mantel_haenszel_difference"],
                "n_participants": sizes["n_participants"],
                "n_phantom_events": sizes["n_phantom_events"],
                "n_comparator_events": sizes["n_comparator_events"],
            }
        if reference is not None:
            enrichment[f"p_archived_wrong_given_{REFERENCE_DECODER}_neural_error"] = \
                block["p_archived_wrong_given_reference_neural_error"]
            enrichment[f"difference_vs_{REFERENCE_DECODER}_neural_error"] = \
                block["difference_vs_reference_neural_error"]
            enrichment["counts"][f"{REFERENCE_DECODER}_neural_error"] = enrichment_counts(
                subset, "reference_neural_error")
        out["enrichment"][collection] = enrichment

        if collection == "all":
            keep = np.ones(len(permutation), dtype=bool)
        else:
            keep = by_row_collection[permutation["selection_row_id"].to_numpy()] == collection
        rows = permutation[keep]
        contrast = observed_minus_permuted(rows, n_replicates=n_replicates, seed=SEED)
        out["observed_minus_permuted_phantom"][collection] = contrast["difference"]
        in_collection = np.ones(len(frame), dtype=bool) if collection == "all" else by_row_collection == collection
        nonempty = extras["nonempty_context"][in_collection]
        out["permutation_detail"][collection] = {
            "rows": (f"the {len(rows)} selections of this collection that Table S39 permutes: every selection "
                     f"with a non-empty context ({int(nonempty.sum())}) except {int(nonempty.sum()) - len(rows)} "
                     f"alone in its permutation stratum; the {int((~nonempty).sum())} first characters, whose "
                     f"context is empty, are left out"),
            "n_selections": int(in_collection.sum()),
            "n_selections_nonempty_context": int(nonempty.sum()),
            "n_selections_permutable": int(len(rows)),
            "n_participants": int(rows[CLUSTER].nunique()),
            "n_draws": int(extras["n_draws"]),
            "real_phantom_agreement_unweighted": float(np.mean(rows["observed_phantom"].astype(bool))),
            "permuted_phantom_agreement_unweighted": float(np.mean(
                [float(np.mean(draw[keep].astype(bool))) for draw in hits])),
            "observed_pp": contrast["observed"],
            "permuted_pp": contrast["permuted"],
        }
        _log(f"{decoder} {collection}: rates and permutation contrast ({time.time() - started:.0f} s)")
    return out


# ---------------------------------------------------------------- main


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--replicates", type=int, default=N_BOOTSTRAP)
    parser.add_argument("--output", type=Path, default=DIGEST)
    parser.add_argument(OVERRIDE_FLAG, dest="allow_unpinned", action="store_true",
                        help="record a run made outside the pinned environment instead of stopping")
    args = parser.parse_args(argv)
    started = time.time()
    pinned = require_pinned_environment(allow=args.allow_unpinned)
    # Provenance is read before the analysis, so it describes the code and inputs that ran.
    inputs = ["selections.parquet", "selections_swlda8.parquet", "priors.parquet",
              PERMUTATIONS.name, ATTRIBUTION.name]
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

    frames, permutations, extras_by_decoder, selections_by_decoder = {}, {}, {}, {}
    for decoder in DECODERS:
        step = time.time()
        selections = load_selections(decoder, baseline)
        selections_by_decoder[decoder] = selections
        frames[decoder] = calibrated_audit_frame(decoder, priors, selections)
        permutations[decoder], extras_by_decoder[decoder] = permutation_rows(selections, priors)
        _log(f"{decoder}: calibrated frame and {extras_by_decoder[decoder]['n_draws']} permuted draws "
             f"({time.time() - step:.0f} s)")

    n_bigram = int(frames[REFERENCE_DECODER]["online_bigram"].sum())
    stored_bigram = validity["online_dyn_vs_bigram"]["n_selections"]["DynBigram"]
    if not n_bigram == stored_bigram == N_BIGRAM_SELECTIONS:
        raise RuntimeError(f"online-bigram selections: {n_bigram}, decoder_validity_digest {stored_bigram}")
    static_mask = frames[REFERENCE_DECODER]["collection"].to_numpy() == "static"
    if int(static_mask.sum()) != ladder["by_decoder"][REFERENCE_DECODER]["strata"]["static"]["reference_prior"][
            "n_selections"]:
        raise RuntimeError("static collection differs in size from decoder_ladder_digest's static stratum")

    results, checks = {}, {"reproduces_decoder_ladder_digest": {}}
    for decoder in DECODERS:
        reference = frames[REFERENCE_DECODER] if decoder != REFERENCE_DECODER else None
        results[decoder] = decoder_audit(decoder, frames[decoder], permutations[decoder],
                                         extras_by_decoder[decoder], args.replicates, reference)
        checks["reproduces_decoder_ladder_digest"][decoder] = reproduction_check(
            decoder, results[decoder]["rates"], results[decoder]["permutation_detail"],
            frames[decoder].attrs["fold_temperatures"], extras_by_decoder[decoder]["fold_temperatures"],
            ladder, intervals=args.replicates == N_BOOTSTRAP)
        _log(f"{decoder}: reproduces decoder_ladder_digest")
    checks["logistic_attribution_parquet"] = attribution_check(selections_by_decoder["logistic"], frames["logistic"])
    checks["online_bigram_selections"] = {"n": n_bigram, "decoder_validity_digest": stored_bigram}

    digest = {
        "description": "Event-level audit of phantom agreement and prior capture against the archived online "
                       "decisions, by decoder and collection, with corroborated phantom agreement, its "
                       "enrichment among archived-wrong selections and observed-minus-permuted phantom agreement",
        **provenance,
        "basis": f"reference prior {PRIMARY_PRIOR}, held-out per-source calibrated equal-weight fusion "
                 "(participant-grouped 5 folds, seed 0, beta 1)",
        "bootstrap": {"replicates": args.replicates, "seed": SEED, "cluster": CLUSTER,
                      "draws": "run_stats.cluster_bootstrap (participants relabelled per draw); every statistic "
                               "of one block reads the same draws (authorship.validity.bootstrap_statistics)",
                      "weighting": "participant-weighted (mean of participant means)"},
        "decoders": list(DECODERS),
        "events": list(EVENTS),
        "collections": list(COLLECTIONS),
        "online_bigram_cell": list(BIGRAM_CELL),
        "units": {"audit": "counts of events", "corroborated_phantom": "per 100 selections",
                  "enrichment": "proportions (0 to 1)", "observed_minus_permuted_phantom": "percentage points",
                  "rates": "proportions (0 to 1)"},
        "definitions": DEFINITIONS,
        "audit": {decoder: results[decoder]["audit"] for decoder in DECODERS},
        "corroborated_phantom": {decoder: results[decoder]["corroborated_phantom"] for decoder in DECODERS},
        "enrichment": {decoder: results[decoder]["enrichment"] for decoder in DECODERS},
        "observed_minus_permuted_phantom": {
            decoder: results[decoder]["observed_minus_permuted_phantom"] for decoder in DECODERS},
        "permutation_detail": {decoder: results[decoder]["permutation_detail"] for decoder in DECODERS},
        "rates": {decoder: results[decoder]["rates"] for decoder in DECODERS},
        "checks": checks,
    }
    digest["seconds"] = round(time.time() - started, 1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(_json_safe(digest), indent=2, allow_nan=False) + "\n")
    _log(f"wrote {args.output} in {digest['seconds']} s")
    if args.output.resolve() == DIGEST.resolve() and args.replicates == N_BOOTSTRAP:
        RESULTS_DIGEST.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(args.output, RESULTS_DIGEST)
        _log(f"copied to {RESULTS_DIGEST}")


if __name__ == "__main__":
    main()
