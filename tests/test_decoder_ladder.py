"""Tests for scripts/decoder_ladder.py: attribution under every decoder."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "scripts"))
import run_stats  # noqa: E402
from build_permuted_context_prior import _generate_stratified_permutations  # noqa: E402
from decoder_ladder import (  # noqa: E402
    anchors_within_tolerance,
    conditional_rates,
    ladder_summary,
    neural_language_models,
    paired_conditional_rate,
    prior_task,
    stratum_masks,
    verify_permutation_draws,
)
from revision_analyses import _rate_among  # noqa: E402
from run_stats import CLUSTER, INTERMEDIATE, PRIMARY_PRIOR  # noqa: E402

REVISION_DIGEST = PROJECT / "results" / "digests" / "revision_digest.json"


def _conditional_frame() -> pd.DataFrame:
    # Participant A: two neural errors (one rescued), two neural-correct (one captured).
    # Participant B: one neural error (rescued), three neural-correct (none captured).
    # Participant C: no neural error, so it has no rescue rate (missing, not zero).
    rows = []
    for participant, neural, phantom, capture in (
        ("A", [0, 0, 1, 1], [1, 0, 0, 0], [0, 0, 1, 0]),
        ("B", [0, 1, 1, 1], [1, 0, 0, 0], [0, 0, 0, 0]),
        ("C", [1, 1], [0, 0], [0, 1]),
    ):
        for n, p, c in zip(neural, phantom, capture):
            rows.append({CLUSTER: participant, "neural_correct": n, "phantom_agreement": p, "prior_capture": c})
    return pd.DataFrame(rows)


def test_conditional_rates_definitions():
    rates = conditional_rates(_conditional_frame())
    rescue, capture = rates["rescue_rate"], rates["capture_rate"]
    # Rescue = phantom agreement among neural errors: A 1/2, B 1/1, C none.
    assert rescue["numerator"] == 2 and rescue["denominator"] == 3
    assert rescue["selection_weighted"] == pytest.approx(2 / 3)
    assert rescue["participant_weighted"] == pytest.approx((0.5 + 1.0) / 2)
    assert rescue["n_participants"] == 2
    # Capture rate = prior capture among neural-correct selections: A 1/2, B 0/3, C 1/2.
    assert capture["numerator"] == 2 and capture["denominator"] == 7
    assert capture["selection_weighted"] == pytest.approx(2 / 7)
    assert capture["participant_weighted"] == pytest.approx((0.5 + 0.0 + 0.5) / 3)
    assert capture["n_participants"] == 3


def test_conditional_rates_refuse_missing_outcomes():
    frame = _conditional_frame().astype({"neural_correct": float})
    frame.loc[0, "neural_correct"] = np.nan
    with pytest.raises(ValueError):
        conditional_rates(frame)


def test_conditional_rates_without_neural_errors_is_missing_not_zero():
    frame = _conditional_frame()
    frame = frame[frame[CLUSTER] == "C"]
    rates = conditional_rates(frame)
    assert rates["rescue_rate"]["denominator"] == 0
    assert rates["rescue_rate"]["participant_weighted"] is None
    assert rates["rescue_rate"]["selection_weighted"] is None


def test_ladder_summary_excludes_uniform_and_ngrams():
    per_prior = {
        "uniform": {"prior_share": 0.0, "phantom_agreement": 0.0},
        "ngram5": {"prior_share": 0.9, "phantom_agreement": 0.9},
        "ngram5_kn": {"prior_share": 0.8, "phantom_agreement": 0.8},
        "ngram5_wiki_kn": {"prior_share": 0.7, "phantom_agreement": 0.7},
        "gpt2": {"prior_share": {"estimate": 0.10}, "phantom_agreement": {"estimate": 0.03},
                 "ncf": {"estimate": 0.90}, "prior_capture": {"estimate": 0.02}},
        "Qwen/Qwen2.5-32B": {"prior_share": {"estimate": 0.08}, "phantom_agreement": {"estimate": 0.05},
                             "ncf": {"estimate": 0.92}, "prior_capture": {"estimate": 0.03}},
        "google/gemma-2-9b": {"prior_share": {"estimate": 0.02}, "phantom_agreement": {"estimate": 0.04},
                              "ncf": {"estimate": 0.98}, "prior_capture": {"estimate": 0.01}},
    }
    summary = ladder_summary(per_prior)
    assert summary["n_models"] == 3
    assert summary["models"] == sorted(["gpt2", "Qwen/Qwen2.5-32B", "google/gemma-2-9b"])
    assert summary["prior_share"] == {
        "median": pytest.approx(0.08), "min": pytest.approx(0.02), "max": pytest.approx(0.10),
        "min_model": "google/gemma-2-9b", "max_model": "gpt2",
    }
    assert summary["phantom_agreement"]["median"] == pytest.approx(0.04)
    assert summary["phantom_agreement"]["min"] == pytest.approx(0.03)
    assert summary["phantom_agreement"]["max"] == pytest.approx(0.05)
    assert summary["ncf"]["median"] == pytest.approx(0.92)
    assert summary["prior_capture"]["max_model"] == "Qwen/Qwen2.5-32B"


def test_ladder_summary_raises_when_a_measure_is_missing_for_a_model():
    per_prior = {
        "gpt2": {"prior_share": 0.10, "phantom_agreement": 0.03, "ncf": 0.90, "prior_capture": 0.02},
        "gpt2-large": {"prior_share": 0.08, "phantom_agreement": 0.05, "ncf": 0.92},
        "ngram5": {"prior_share": 0.5},
    }
    with pytest.raises(KeyError, match="prior_capture"):
        ladder_summary(per_prior)
    # The n-grams and uniform are outside the summary, so a measure they lack does not matter.
    per_prior["gpt2-large"]["prior_capture"] = 0.03
    assert ladder_summary(per_prior)["n_models"] == 2


def _paired_frames():
    """Two decoders on the same selections. A: errors under both. B: an error only under the
    logistic decoder (not eligible for the rescue rate). C: errors under both."""
    rows = []
    for participant, base_neural, base_phantom, other_neural, other_phantom in (
        ("A", [0, 0, 1, 1], [1, 0, 0, 0], [0, 1, 1, 1], [1, 0, 0, 0]),
        ("B", [0, 1], [1, 0], [1, 1], [0, 0]),
        ("C", [0, 1, 1], [1, 0, 0], [0, 0, 1], [0, 0, 0]),
    ):
        for index, values in enumerate(zip(base_neural, base_phantom, other_neural, other_phantom)):
            rows.append((participant, f"{participant}.edf", index) + values)
    table = pd.DataFrame(rows, columns=[CLUSTER, "relative_path", "trial_number", "bn", "bp", "on", "op"])
    keys = table[[CLUSTER, "relative_path", "trial_number"]]
    base = keys.assign(neural_correct=table["bn"], phantom_agreement=table["bp"], prior_capture=0)
    other = keys.assign(neural_correct=table["on"], phantom_agreement=table["op"], prior_capture=0)
    return base, other


def test_paired_conditional_rate_point_difference_and_common_participants():
    base, other = _paired_frames()
    result = paired_conditional_rate(base, other, "phantom_agreement", 0, n_replicates=200)
    # Eligible: A and C (B has no neural error under the other decoder, so it enters neither arm).
    assert result["n_participants"] == 2 and result["n_participants_excluded"] == 1
    assert result["n_selections"] == 7
    # Base: A 1/2, C 1/1 -> 0.75. Other: A 1/1, C 0/2 -> 0.5. Difference -0.25.
    assert result["base"]["rate"]["estimate"] == pytest.approx(0.75)
    assert result["other"]["rate"]["estimate"] == pytest.approx(0.5)
    assert result["difference"]["estimate"] == pytest.approx(-0.25)
    assert result["base"]["n_participants"] == result["other"]["n_participants"] == 2
    assert result["base"]["n_selections_in_denominator"] == 3 and result["base"]["n_events"] == 2
    assert result["other"]["n_selections_in_denominator"] == 3 and result["other"]["n_events"] == 1
    assert result["difference"]["bootstrap_replicates"] == 200
    assert result["difference"]["ci_low"] <= -0.25 <= result["difference"]["ci_high"]
    # Dropping the ineligible participant changes nothing: it was in neither arm.
    keep = base[CLUSTER] != "B"
    trimmed = paired_conditional_rate(base[keep].reset_index(drop=True), other[keep].reset_index(drop=True),
                                      "phantom_agreement", 0, n_replicates=200)
    assert trimmed["difference"] == result["difference"]


def test_paired_conditional_rate_replicates_share_one_participant_resample():
    base, other = _paired_frames()
    seen = []

    def recording_bootstrap(frame, statistic, n_replicates, seed):
        def wrapped(resampled):
            base_ids = set(resampled.loc[resampled["base_in"] == 1, CLUSTER])
            other_ids = set(resampled.loc[resampled["other_in"] == 1, CLUSTER])
            seen.append(base_ids == other_ids and len(base_ids) == resampled[CLUSTER].nunique())
            return statistic(resampled)
        return run_stats.cluster_bootstrap(frame, wrapped, n_replicates=n_replicates, seed=seed)

    import decoder_ladder

    original = decoder_ladder.cluster_bootstrap
    decoder_ladder.cluster_bootstrap = recording_bootstrap
    try:
        paired_conditional_rate(base, other, "phantom_agreement", 0, n_replicates=50)
    finally:
        decoder_ladder.cluster_bootstrap = original
    assert len(seen) == 51 and all(seen)


def test_paired_conditional_rate_point_matches_rate_among_per_arm():
    base, other = _paired_frames()
    result = paired_conditional_rate(base, other, "phantom_agreement", 0, n_replicates=20)
    eligible = base[CLUSTER].isin(["A", "C"])
    expected_base = _rate_among(base[eligible], "phantom_agreement", "neural_correct", 0)
    expected_other = _rate_among(other[eligible], "phantom_agreement", "neural_correct", 0)
    assert result["base"]["rate"]["estimate"] == pytest.approx(expected_base, abs=1e-15)
    assert result["other"]["rate"]["estimate"] == pytest.approx(expected_other, abs=1e-15)


def test_paired_conditional_rate_rejects_misaligned_frames():
    base, other = _paired_frames()
    with pytest.raises(ValueError):
        paired_conditional_rate(base, other.iloc[::-1].reset_index(drop=True), "phantom_agreement", 0,
                                n_replicates=10)


def test_anchors_within_tolerance_is_false_when_empty():
    assert anchors_within_tolerance({}) is False
    assert anchors_within_tolerance({"a": {"within_tolerance": True}}) is True
    assert anchors_within_tolerance({"a": {"within_tolerance": True}, "b": {"within_tolerance": False}}) is False


def test_verify_permutation_draws_stops_on_a_mismatched_draw():
    baseline = pd.DataFrame({
        "position_in_phrase": [1, 1, 1, 1],
        "study": ["StudyB"] * 4,
        "context_prefix": ["a", "b", "c", "d"],
    })
    combined = _generate_stratified_permutations(baseline, 3, 0)
    assert verify_permutation_draws(baseline, combined)["n_draws_regenerated_identically"] == 3
    tampered = combined.copy()
    row = tampered.index[tampered["permutation_index"] == 1][0]
    tampered.loc[row, "permuted_context_prefix"] = "z"
    with pytest.raises(SystemExit):
        verify_permutation_draws(baseline, tampered)


def test_neural_language_models_drops_uniform_and_every_ngram():
    names = ["uniform", "ngram5", "ngram5_kn", "ngram5_wiki_kn", "gpt2", "Qwen/Qwen2.5-32B"]
    assert neural_language_models(names) == ["Qwen/Qwen2.5-32B", "gpt2"]


def test_stratum_masks():
    selections = pd.DataFrame({
        CLUSTER: ["p1", "p1", "p2", "p2", "p3", "p3"],
        "study": ["StudyB", "StudyB", "StudyF", "StudyF", "StudyN", "StudyN"],
        "condition": ["CB", "CB", "Static", "Dyn", "Dry", "Wet"],
        "archive_correct": [True, True, True, False, True, False],
    })
    masks = stratum_masks(selections)
    assert list(masks) == ["full", "static", "online_ge_70"]
    assert masks["full"].tolist() == [True] * 6
    assert masks["static"].tolist() == [True, True, True, False, False, False]
    # Online accuracy: p1 1.0, p2 0.5, p3 0.5; the floor is inclusive at 0.70.
    assert masks["online_ge_70"].tolist() == [True, True, False, False, False, False]


def test_stratum_masks_floor_is_inclusive():
    selections = pd.DataFrame({
        CLUSTER: ["p"] * 10,
        "study": ["StudyB"] * 10,
        "condition": ["CB"] * 10,
        "archive_correct": [True] * 7 + [False] * 3,
    })
    assert stratum_masks(selections)["online_ge_70"].all()


@pytest.mark.skipif(
    not (INTERMEDIATE / "selections.parquet").exists() or not REVISION_DIGEST.exists(),
    reason="real intermediates not present in this checkout",
)
def test_logistic_full_cohort_reproduces_revision_digest(monkeypatch):
    """main()'s own path (prior_task -> decoder_outcomes on the slim frame) reproduces every stored point
    estimate and count; 20 replicates keep the test fast, and point estimates do not depend on them."""
    monkeypatch.setattr(run_stats.cluster_bootstrap, "__defaults__", (20, run_stats.SEED))
    decoder, prior, result, pairs, _ = prior_task("logistic", PRIMARY_PRIOR)
    assert (decoder, prior) == ("logistic", PRIMARY_PRIOR) and pairs is not None
    full = result["strata"]["full"]
    stored = json.loads(REVISION_DIGEST.read_text())["full_cohort_outcomes"]
    for measure, block in stored.items():
        if isinstance(block, dict):
            assert full[measure]["estimate"] == pytest.approx(block["estimate"], abs=1e-12), measure
            assert full[measure]["bootstrap_replicates"] == 20
        else:
            assert full[measure] == block, measure
