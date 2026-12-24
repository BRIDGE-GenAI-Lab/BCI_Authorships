"""Tests for the calibration sensitivity of source attribution and the corrected headline tests."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import authorship.calibration as calibration  # noqa: E402
from authorship import measures  # noqa: E402
from authorship.calibration import apply_temperature, calibrated_fusion_frame  # noqa: E402
import ncf_headlines as nh  # noqa: E402
from run_stats import (  # noqa: E402
    CLUSTER,
    INTERMEDIATE,
    PRIMARY_PRIOR,
    calibrated_attribution_frame,
)

DIGESTS = Path(__file__).resolve().parents[1] / "results" / "digests"
LADDER_DIGEST = DIGESTS / "decoder_ladder_digest.json"
MEASURE_DIGEST = DIGESTS / "measure_comparison_digest.json"
INTERVENTION_DIGEST = DIGESTS / "ncf_intervention_digest.json"
STOPPING_DIGEST = DIGESTS / "stopping_arms_digest.json"
HEADLINES_DIGEST = DIGESTS / "ncf_headlines_digest.json"

REAL_DATA = pytest.mark.skipif(
    not (INTERMEDIATE / "selections_swlda8.parquet").exists()
    or not LADDER_DIGEST.exists() or not MEASURE_DIGEST.exists(),
    reason="real intermediates and stored digests not present in this checkout",
)


# ---------------------------------------------------------------- Holm


def test_holm_hand_case():
    assert nh.holm_adjust([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06], abs=1e-15)


def test_holm_keeps_input_order_is_monotone_and_capped_at_one():
    adjusted = nh.holm_adjust([0.001, 0.02, 0.5])
    assert adjusted == pytest.approx([0.003, 0.04, 0.5], abs=1e-15)
    assert nh.holm_adjust([0.44, 0.99, 0.693]) == [1.0, 1.0, 1.0]
    rng = np.random.default_rng(0)
    for _ in range(50):
        raw = rng.random(5)
        adjusted = np.asarray(nh.holm_adjust(raw))
        assert (adjusted >= raw - 1e-15).all() and (adjusted <= 1.0).all()
        order = np.argsort(raw, kind="stable")
        assert (np.diff(adjusted[order]) >= -1e-15).all()


def test_holm_matches_statsmodels():
    multipletests = pytest.importorskip("statsmodels.stats.multitest").multipletests
    rng = np.random.default_rng(1)
    for _ in range(50):
        raw = np.round(rng.random(3), 3)
        expected = multipletests(raw, method="holm")[1]
        assert nh.holm_adjust(raw) == pytest.approx(expected.tolist(), abs=1e-12)


def test_holm_refuses_a_missing_p_value():
    for bad in (float("nan"), None, -0.1, 1.2):
        with pytest.raises(ValueError):
            nh.holm_adjust([0.01, bad, 0.03])


def _stub_digests(q1_p=0.2, q2_p=0.5, q3_p=0.7):
    interval = {"estimate": 0.1, "ci_low": -0.1, "ci_high": 0.3, "bootstrap_replicates": 2000}
    refit = {"estimate": 0.1, "ci_low": -0.2, "ci_high": 0.4, "bootstrap_replicates": 200}
    intervention = {"by_decoder": {"swlda8": {"q1": {
        "statistic": "partial Spearman", "n_selections": 10, "n_participants": 3,
        "oriented_rho_interval": interval, "two_sided_p": 0.9876,
        "refit_check": {"refit_two_sided_p": q1_p, "refit_percentile_interval": refit, "n_replicates": 200}}}}}

    def arm(p, refit_p=None):
        block = {"contrast": "A-B", "prior": "pr", "decoder": "swlda8", "scope": "s", "metric": "accuracy",
                 "estimate": -0.2, "ci_low": -0.5, "ci_high": 0.1, "p_two_sided": 0.001,
                 "holm_input": {"p_two_sided": p, "source": "stub"}}
        if refit_p is not None:
            block["refit_check"] = {"estimate": -0.2, "ci_low": -0.6, "ci_high": 0.2, "n_replicates": 200,
                                    "p_two_sided": refit_p}
        return block

    stopping = {"headlines": {"Q2": arm(q2_p, refit_p=q2_p), "Q3": arm(q3_p)}}
    return intervention, stopping


def test_holm_inputs_are_read_from_the_digests_not_typed():
    intervention, stopping = _stub_digests(0.01, 0.2, 0.04)
    block = nh.holm_block(intervention, stopping)
    raw = [block["tests"][q]["raw_two_sided_p"] for q in ("Q1", "Q2", "Q3")]
    assert raw == [0.01, 0.2, 0.04]
    assert [block["tests"][q]["holm_adjusted_p"] for q in ("Q1", "Q2", "Q3")] == pytest.approx(
        [0.03, 0.2, 0.08], abs=1e-15)
    changed = nh.holm_block(*_stub_digests(0.3, 0.2, 0.1))
    assert [changed["tests"][q]["raw_two_sided_p"] for q in ("Q1", "Q2", "Q3")] == [0.3, 0.2, 0.1]
    # The Q1 p entering the family is the refit check's, not the fixed-model bootstrap p beside it.
    assert block["tests"]["Q1"]["raw_two_sided_p"] != intervention["by_decoder"]["swlda8"]["q1"]["two_sided_p"]
    assert block["family_size"] == 3


def test_holm_block_records_estimate_and_interval_beside_each_p():
    intervention, stopping = _stub_digests()
    tests = nh.holm_block(intervention, stopping)["tests"]
    assert (tests["Q1"]["estimate"], tests["Q1"]["ci_low"], tests["Q1"]["ci_high"]) == (0.1, -0.2, 0.4)
    assert tests["Q1"]["fixed_model_interval"] == {"estimate": 0.1, "ci_low": -0.1, "ci_high": 0.3,
                                                   "bootstrap_replicates": 2000}
    assert (tests["Q2"]["estimate"], tests["Q2"]["ci_low"], tests["Q2"]["ci_high"]) == (-0.2, -0.6, 0.2)
    assert (tests["Q3"]["estimate"], tests["Q3"]["ci_low"], tests["Q3"]["ci_high"]) == (-0.2, -0.5, 0.1)
    for q in ("Q1", "Q2", "Q3"):
        assert tests[q]["source"]["p"].startswith(("ncf_intervention_digest.", "stopping_arms_digest."))


def test_holm_block_stops_when_a_source_path_is_missing():
    intervention, stopping = _stub_digests()
    del intervention["by_decoder"]["swlda8"]["q1"]["refit_check"]["refit_two_sided_p"]
    with pytest.raises(KeyError):
        nh.holm_block(intervention, stopping)
    intervention, stopping = _stub_digests()
    stopping["headlines"]["Q3"]["holm_input"]["p_two_sided"] = None
    with pytest.raises(ValueError):
        nh.holm_block(intervention, stopping)


@pytest.mark.skipif(not INTERVENTION_DIGEST.exists() or not STOPPING_DIGEST.exists(),
                    reason="stored digests not present")
def test_holm_block_on_the_stored_digests():
    intervention = json.loads(INTERVENTION_DIGEST.read_text())
    stopping = json.loads(STOPPING_DIGEST.read_text())
    block = nh.holm_block(intervention, stopping)
    tests = block["tests"]
    assert tests["Q1"]["raw_two_sided_p"] == intervention["by_decoder"]["swlda8"]["q1"]["refit_check"][
        "refit_two_sided_p"]
    assert tests["Q2"]["raw_two_sided_p"] == stopping["headlines"]["Q2"]["holm_input"]["p_two_sided"]
    assert tests["Q3"]["raw_two_sided_p"] == stopping["headlines"]["Q3"]["holm_input"]["p_two_sided"]
    adjusted = nh.holm_adjust([tests[q]["raw_two_sided_p"] for q in ("Q1", "Q2", "Q3")])
    assert [tests[q]["holm_adjusted_p"] for q in ("Q1", "Q2", "Q3")] == adjusted
    for q in ("Q1", "Q2", "Q3"):
        assert tests[q]["ci_low"] <= tests[q]["estimate"] <= tests[q]["ci_high"]


# ---------------------------------------------------------------- temperature scaling


def _synthetic_selections(n_groups: int = 10, per: int = 20, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = n_groups * per
    targets = rng.integers(0, 36, size=n)
    neural = rng.dirichlet(np.full(36, 0.3), size=n)
    prior = rng.dirichlet(np.full(36, 0.3), size=n)
    # Give the target some mass, so that the temperatures fitted on training folds are informative.
    neural[np.arange(n), targets] += 0.4
    prior[np.arange(n), targets] += 0.2
    neural /= neural.sum(axis=1, keepdims=True)
    prior /= prior.sum(axis=1, keepdims=True)
    return pd.DataFrame({
        CLUSTER: np.repeat([f"p{i:02d}" for i in range(n_groups)], per),
        "p_neural": list(neural), "p_lm": list(prior), "target_index": targets,
        "relative_path": [f"rec{i // 4:03d}.mat" for i in range(n)], "trial_number": np.arange(n) % 4,
    })


def _stack(column) -> np.ndarray:
    return np.stack(np.asarray(column.map(np.asarray).tolist()))


def test_rescale_by_one_is_a_bitwise_identity():
    frame = _synthetic_selections()
    base = calibrated_fusion_frame(frame, group_column=CLUSTER, n_folds=5, seed=0)
    same = nh.rescale_calibrated(base, 1.0, 1.0)
    assert np.array_equal(_stack(same["p_neural_calibrated"]), _stack(base["p_neural_calibrated"]))
    assert np.array_equal(_stack(same["p_lm_calibrated"]), _stack(base["p_lm_calibrated"]))
    assert np.array_equal(same["t_neural_used"].to_numpy(), base["t_neural_used"].to_numpy())
    assert same.attrs["fold_temperatures"] == base.attrs["fold_temperatures"]


def test_rescale_multiplies_each_sources_own_temperature_independently():
    frame = _synthetic_selections()
    base = calibrated_fusion_frame(frame, group_column=CLUSTER, n_folds=5, seed=0)
    scaled = nh.rescale_calibrated(base, 0.8, 1.25)
    raw_neural, raw_prior = _stack(base["p_neural"]), _stack(base["p_lm"])
    t_neural, t_prior = base["t_neural_used"].to_numpy(), base["t_lm_used"].to_numpy()
    for row in (0, 57, 199):
        assert np.array_equal(scaled["p_neural_calibrated"].iloc[row],
                              apply_temperature(raw_neural[row], 0.8 * t_neural[row]))
        assert np.array_equal(scaled["p_lm_calibrated"].iloc[row],
                              apply_temperature(raw_prior[row], 1.25 * t_prior[row]))
    assert np.allclose(scaled["t_neural_used"], 0.8 * t_neural, rtol=0, atol=1e-15)
    assert np.allclose(scaled["t_lm_used"], 1.25 * t_prior, rtol=0, atol=1e-15)
    for scaled_fold, base_fold in zip(scaled.attrs["fold_temperatures"], base.attrs["fold_temperatures"]):
        assert scaled_fold["t_neural"] == 0.8 * base_fold["t_neural"]
        assert scaled_fold["t_lm"] == 1.25 * base_fold["t_lm"]
        assert scaled_fold["n_held_out"] == base_fold["n_held_out"]
    # Scaling one source leaves the other source's calibrated posterior as it was.
    neural_only = nh.rescale_calibrated(base, 0.8, 1.0)
    assert np.array_equal(_stack(neural_only["p_lm_calibrated"]), _stack(base["p_lm_calibrated"]))
    assert not np.array_equal(_stack(neural_only["p_neural_calibrated"]), _stack(base["p_neural_calibrated"]))
    # A sharper temperature (0.8) raises the top probability, a flatter one (1.25) lowers it.
    assert _stack(scaled["p_neural_calibrated"]).max(axis=1).mean() > _stack(base["p_neural_calibrated"]).max(
        axis=1).mean()
    assert _stack(scaled["p_lm_calibrated"]).max(axis=1).mean() < _stack(base["p_lm_calibrated"]).max(axis=1).mean()


def test_scaled_temperatures_reach_the_attribution_frame_and_are_restored():
    frame = _synthetic_selections()
    original = calibration.calibrated_fusion_frame
    plain = calibrated_attribution_frame(frame, group_column=CLUSTER, n_folds=5, seed=0)
    with nh.scaled_temperatures(1.25, 0.8):
        assert calibration.calibrated_fusion_frame is not original
        inside = calibrated_attribution_frame(frame, group_column=CLUSTER, n_folds=5, seed=0)
    assert calibration.calibrated_fusion_frame is original
    raw = _stack(frame["p_neural"])
    for row in (0, 101, 199):
        expected = apply_temperature(raw[row], 1.25 * plain["t_neural_used"].iloc[row])
        assert np.array_equal(inside["p_neural_calibrated"].iloc[row], expected)
    assert not np.array_equal(inside["ncf"].to_numpy(), plain["ncf"].to_numpy(), equal_nan=True)


def test_scaled_temperatures_restore_the_function_after_an_error():
    original = calibration.calibrated_fusion_frame
    with pytest.raises(RuntimeError):
        with nh.scaled_temperatures(0.8, 0.8):
            raise RuntimeError("stop")
    assert calibration.calibrated_fusion_frame is original


def test_unit_scales_leave_the_pipeline_untouched():
    original = calibration.calibrated_fusion_frame
    with nh.scaled_temperatures(1.0, 1.0):
        assert calibration.calibrated_fusion_frame is original
    frame = _synthetic_selections()
    plain = calibrated_attribution_frame(frame, group_column=CLUSTER, n_folds=5, seed=0)
    with nh.scaled_temperatures(1.0, 1.0):
        inside = calibrated_attribution_frame(frame, group_column=CLUSTER, n_folds=5, seed=0)
    assert np.array_equal(inside["ncf"].to_numpy(), plain["ncf"].to_numpy(), equal_nan=True)


def test_the_four_combinations_cross_the_two_scales_for_each_source():
    assert nh.SCALES == (0.8, 1.25)
    assert nh.COMBINATIONS == ((0.8, 0.8), (0.8, 1.25), (1.25, 0.8), (1.25, 1.25))
    assert nh.combination_key(0.8, 1.25) == "neural_0.8_prior_1.25"


def _scaled_pair(neural_scale: float, prior_scale: float, split_scales=None):
    """(frames, primary) as build_frames returns them, from synthetic selections: the primary at scale 1 and a frame
    whose calibrated posteriors, and whose split-flash fold temperatures, carry the given scales."""
    selections = _synthetic_selections()
    base = calibrated_fusion_frame(selections, group_column=CLUSTER, n_folds=5, seed=0)
    folds = copy.deepcopy(base.attrs["fold_temperatures"])
    primary = {"calibrated": base, "neural_scale": 1.0, "prior_scale": 1.0,
               "split_description": {"odd_half_fold_temperatures": folds}}
    split_neural, split_prior = (neural_scale, prior_scale) if split_scales is None else split_scales
    frames = {
        "calibrated": nh.rescale_calibrated(base, neural_scale, prior_scale),
        "neural_scale": neural_scale, "prior_scale": prior_scale,
        "split_description": {"odd_half_fold_temperatures": [
            {"t_neural": f["t_neural"] * split_neural, "t_lm": f["t_lm"] * split_prior, "n_held_out": f["n_held_out"]}
            for f in folds]},
    }
    return frames, primary


@pytest.mark.parametrize("neural_scale,prior_scale", nh.COMBINATIONS)
def test_scaling_check_accepts_each_combination_and_reports_both_frames(neural_scale, prior_scale):
    frames, primary = _scaled_pair(neural_scale, prior_scale)
    check = nh.scaling_check(frames, primary)
    assert check["neural_temperature_ratio_min_max"] == pytest.approx([neural_scale, neural_scale], abs=1e-12)
    assert check["prior_temperature_ratio_min_max"] == pytest.approx([prior_scale, prior_scale], abs=1e-12)
    assert check["split_flash_neural_temperature_ratio_min_max"] == pytest.approx(
        [neural_scale, neural_scale], abs=1e-12)
    assert check["split_flash_prior_temperature_ratio_min_max"] == pytest.approx([prior_scale, prior_scale], abs=1e-12)
    assert check["raw_posteriors_unchanged"] is True
    assert check["calibrated_rows_rebuilt_from_scaled_temperatures"] is True
    assert check["rows_aligned_with_primary"] is True
    assert check["split_flash_folds_match_primary_split"] is True


def test_scaling_check_stops_when_the_scale_was_bypassed():
    frames, primary = _scaled_pair(0.8, 1.25)  # the split-flash frame is scaled correctly
    frames["calibrated"] = primary["calibrated"]  # the unscaled main frame, labelled as scaled
    with pytest.raises(RuntimeError, match="does not match scales"):
        nh.scaling_check(frames, primary)


def test_scaling_check_stops_when_the_two_scales_are_swapped():
    frames, primary = _scaled_pair(1.25, 0.8, split_scales=(0.8, 1.25))  # main frame scaled the other way round
    frames["neural_scale"], frames["prior_scale"] = 0.8, 1.25  # as labelled
    with pytest.raises(RuntimeError, match="does not match scales"):
        nh.scaling_check(frames, primary)


@pytest.mark.parametrize("applied", [(0.8, 1.0), (1.0, 1.25), (1.0, 1.0)])
def test_scaling_check_stops_when_only_one_source_of_the_main_frame_was_scaled(applied):
    """The split-flash frame carries both scales (0.8, 1.25), so only the main frame's own check can refuse these."""
    frames, primary = _scaled_pair(*applied, split_scales=(0.8, 1.25))
    frames["neural_scale"], frames["prior_scale"] = 0.8, 1.25  # as labelled
    with pytest.raises(RuntimeError, match="does not match scales"):
        nh.scaling_check(frames, primary)


def test_scaling_check_stops_when_temperatures_are_scaled_but_the_posteriors_are_not_rebuilt():
    frames, primary = _scaled_pair(0.8, 1.25)
    stale = frames["calibrated"].copy()
    stale["p_neural_calibrated"] = list(primary["calibrated"]["p_neural_calibrated"])
    frames["calibrated"] = stale
    with pytest.raises(RuntimeError, match="does not match scales"):
        nh.scaling_check(frames, primary)


def test_scaling_check_stops_when_the_raw_posteriors_changed_even_if_the_calibrated_rows_follow_them():
    """A different raw prior for one selection, with its calibrated posterior rebuilt from it at the scaled
    temperature, passes the rebuild check; only the check that the raw posteriors are the primary's refuses it."""
    frames, primary = _scaled_pair(0.8, 1.25)
    changed = frames["calibrated"].copy()
    raw = [np.array(row, dtype=float) for row in changed["p_lm"]]
    raw[0][[0, 1]] = raw[0][[1, 0]]
    changed["p_lm"] = raw
    calibrated = list(changed["p_lm_calibrated"])
    calibrated[0] = apply_temperature(raw[0], changed["t_lm_used"].iloc[0])
    changed["p_lm_calibrated"] = calibrated
    frames["calibrated"] = changed
    with pytest.raises(RuntimeError, match="does not match scales"):
        nh.scaling_check(frames, primary)


@pytest.mark.parametrize("split_scales", [(1.0, 1.0), (0.8, 1.0), (1.0, 1.25), (1.25, 0.8)])
def test_scaling_check_stops_when_the_split_flash_frame_is_not_scaled_too(split_scales):
    """The main frame carries scales (0.8, 1.25); a split-flash frame left at scale 1, scaled for one source only or
    scaled the other way round is refused."""
    frames, primary = _scaled_pair(0.8, 1.25, split_scales=split_scales)
    with pytest.raises(RuntimeError, match="does not match scales"):
        nh.scaling_check(frames, primary)


def test_scaling_check_stops_when_the_split_flash_folds_are_not_the_primarys():
    frames, primary = _scaled_pair(0.8, 1.25)
    frames["split_description"]["odd_half_fold_temperatures"].pop()
    with pytest.raises(RuntimeError, match="does not match scales"):
        nh.scaling_check(frames, primary)


def test_scaling_check_stops_when_the_rows_are_not_the_primarys_rows():
    frames, primary = _scaled_pair(0.8, 1.25)
    changed = frames["calibrated"].copy()
    changed["trial_number"] = changed["trial_number"] + 1  # temperatures and posteriors are right, the rows are not
    frames["calibrated"] = changed
    with pytest.raises(RuntimeError, match="does not match scales"):
        nh.scaling_check(frames, primary)


def test_build_frames_scales_the_split_flash_frame_inside_the_same_context(monkeypatch):
    """build_frames builds the split-flash frame with the scaled temperatures: its odd-half fold temperatures are the
    primary's multiplied by the scales, so scaling_check passes. The stub stands in for the flash-file reader and
    reaches the calibration through the same patched function the real split_flash_frame uses."""
    selections = _synthetic_selections()

    def split_stub(decoder, chosen, priors):
        calibrated = calibrated_attribution_frame(selections, group_column=CLUSTER, n_folds=5, seed=0)
        return calibrated[[CLUSTER]].copy(), {"odd_half_fold_temperatures": calibrated.attrs["fold_temperatures"]}

    monkeypatch.setattr(nh, "_load_selections", lambda decoder: selections)
    monkeypatch.setattr(nh, "full_prior_frame", lambda chosen, priors, prior_model, extra_columns=(): chosen.copy())
    monkeypatch.setattr(nh, "_calibrated_signal_frame", lambda calibrated: calibrated[[CLUSTER]].copy())
    monkeypatch.setattr(nh, "split_flash_frame", split_stub)
    primary = nh.build_frames("swlda8", None, 1.0, 1.0)
    scaled = nh.build_frames("swlda8", None, 0.8, 1.25)
    for a, b in zip(scaled["split_description"]["odd_half_fold_temperatures"],
                    primary["split_description"]["odd_half_fold_temperatures"]):
        assert a["t_neural"] == b["t_neural"] * 0.8 and a["t_lm"] == b["t_lm"] * 1.25
    check = nh.scaling_check(scaled, primary)
    assert check["split_flash_folds_match_primary_split"] is True
    # Were the split-flash frame built outside the scaling context, the check would refuse the frames.
    unscaled_split = dict(scaled, split_description=primary["split_description"])
    with pytest.raises(RuntimeError, match="does not match scales"):
        nh.scaling_check(unscaled_split, primary)


# ---------------------------------------------------------------- missing is not zero


def test_ncf_spearman_with_primary_uses_defined_pairs_and_counts_the_rest():
    rng = np.random.default_rng(3)
    primary = rng.random(120)
    scaled = primary + 0.3 * rng.normal(size=120)
    primary[[3, 40]] = np.nan
    scaled[[40, 77, 90]] = np.nan
    clusters = np.repeat(["a", "b", "c", "d", "e", "f"], 20)
    result = nh.ncf_spearman(scaled, primary, clusters, n_replicates=30)
    both = np.isfinite(primary) & np.isfinite(scaled)
    assert result["estimate"] == spearmanr(scaled[both], primary[both]).correlation
    assert result["n_pairs"] == int(both.sum()) == 116
    assert result["n_missing_in_scaled"] == 3 and result["n_missing_in_primary"] == 2
    assert result["n_missing_in_either"] == 4
    # Filling the missing values with zero would give a different correlation.
    filled = spearmanr(np.nan_to_num(scaled), np.nan_to_num(primary)).correlation
    assert result["estimate"] != filled
    assert np.isfinite([result["ci_low"], result["ci_high"]]).all() and result["bootstrap_replicates"] > 0


def test_ncf_spearman_refuses_arrays_that_are_not_row_aligned():
    """The scaled and primary NCF are paired by position; unequal lengths cannot be the same selections."""
    rng = np.random.default_rng(6)
    primary, scaled = rng.random(60), rng.random(60)
    clusters = np.repeat(["a", "b", "c"], 20)
    for bad in (dict(ncf=scaled[:59], primary_ncf=primary, clusters=clusters),
                dict(ncf=scaled, primary_ncf=primary[:59], clusters=clusters),
                dict(ncf=scaled, primary_ncf=primary, clusters=clusters[:59])):
        with pytest.raises(ValueError, match="row-aligned"):
            nh.ncf_spearman(bad["ncf"], bad["primary_ncf"], bad["clusters"], n_replicates=5)
    assert "row-aligned" in nh.ncf_spearman.__doc__ and "by position" in nh.ncf_spearman.__doc__


def test_ncf_spearman_pairs_by_position_so_a_permuted_primary_changes_the_correlation():
    rng = np.random.default_rng(8)
    primary = rng.random(90)
    scaled = primary + 0.05 * rng.normal(size=90)
    clusters = np.repeat(["a", "b", "c"], 30)
    aligned = nh.ncf_spearman(scaled, primary, clusters, n_replicates=10)["estimate"]
    shuffled = nh.ncf_spearman(scaled, primary[rng.permutation(90)], clusters, n_replicates=10)["estimate"]
    assert aligned > 0.95 > abs(shuffled)


def _signal_frame(n_groups: int = 12, per: int = 40, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = n_groups * per
    latent = rng.normal(size=n)
    frame = pd.DataFrame({
        CLUSTER: np.repeat([f"p{i:02d}" for i in range(n_groups)], per),
        "neural_top_p": rng.random(n), "neural_entropy_bits": rng.random(n) * 5,
        "disagreement": (rng.random(n) < 0.2).astype(int), "prior_share": rng.random(n),
    })
    for name in ("fused_error", "prior_capture", "phantom_agreement"):
        frame[name] = (latent + rng.normal(size=n) > 1.0).astype(int)
    return frame


def test_auroc_contrasts_drop_undefined_prior_share_and_count_it():
    frame = _signal_frame()
    frame.loc[[5, 99, 250], "prior_share"] = np.nan
    block = nh.auroc_contrasts(frame, ("fused_error",), n_replicates=20)["fused_error"]
    usable = frame[frame["prior_share"].notna()]
    assert block["n"] == len(usable) == len(frame) - 3
    assert block["n_dropped_missing_prior_share"] == 3
    point = roc_auc_score(usable["fused_error"], usable["prior_share"])
    assert block["single_signal"]["prior_share"]["auroc"]["estimate"] == point
    other = roc_auc_score(usable["fused_error"], usable["disagreement"])
    assert block["single_signal"]["disagreement"]["auroc"]["estimate"] == other
    assert block["single_signal"]["disagreement"]["auroc_minus_prior_share"]["estimate"] == other - point
    assert "auroc_minus_prior_share" not in block["single_signal"]["prior_share"]


def test_auroc_contrasts_use_the_signed_signals_and_the_measure_comparison_draws():
    frame = _signal_frame()
    signs = {"neural_top_p": -1, "neural_entropy_bits": 1, "disagreement": 1, "prior_share": 1}
    assert nh.SIGNAL_SIGN == signs
    reference = measures.bootstrap_cv_auroc(
        frame, base_features=["neural_top_p", "disagreement"], added_feature="prior_share",
        outcomes=["fused_error"], single_signals=signs, n_replicates=9, seed=4)
    block = nh.auroc_contrasts(frame, ("fused_error",), n_replicates=9, seed=4)["fused_error"]["single_signal"]
    for name in signs:
        draws = reference["fused_error"][f"single:{name}"]
        assert block[name]["auroc"]["ci_low"] == float(np.percentile(draws[np.isfinite(draws)], 2.5))
        assert block[name]["auroc"]["ci_high"] == float(np.percentile(draws[np.isfinite(draws)], 97.5))
    # neural confidence enters with its sign fixed by CONCERN_SIGN (-1), the same for every outcome.
    y = frame["fused_error"].to_numpy()
    assert block["neural_top_p"]["auroc"]["estimate"] == roc_auc_score(y, -frame["neural_top_p"].to_numpy())


def test_co_primary_block_reports_prior_share_as_one_minus_ncf_without_filling_missing():
    rng = np.random.default_rng(4)
    n = 240
    calibrated = pd.DataFrame({
        CLUSTER: np.repeat([f"p{i}" for i in range(8)], 30),
        "ncf": rng.random(n), "phantom_agreement": (rng.random(n) < 0.1).astype(int),
    })
    calibrated.loc[[2, 3, 150], "ncf"] = np.nan
    block = nh.co_primary_block(calibrated, n_replicates=20)
    data = pd.DataFrame({CLUSTER: calibrated[CLUSTER], "v": 1.0 - calibrated["ncf"]})
    expected = float(data.groupby(CLUSTER)["v"].mean().mean())
    assert block["prior_share"]["estimate"] == expected
    assert block["n_ncf_missing"] == 3
    zero_filled = float(data.fillna(0.0).groupby(CLUSTER)["v"].mean().mean())
    assert block["prior_share"]["estimate"] != zero_filled


def _interval_block(estimate: float, low: float, high: float) -> dict:
    return {"estimate": estimate, "ci_low": low, "ci_high": high, "bootstrap_replicates": 2000}


def _scenario(prior_share: float, phantom: float, spearman: float, missing: int, contrast=None) -> dict:
    """A calibration-sensitivity scenario block with every contrast the summary reads; ``contrast`` maps
    (outcome, signal) to (estimate, ci_low, ci_high), default +0.05 with an interval that excludes 0."""
    contrast = contrast or {}
    auroc = {outcome: {"single_signal": {
        signal: {"auroc_minus_prior_share": _interval_block(*contrast.get((outcome, signal), (0.05, 0.01, 0.09)))}
        for signal in nh.CONTRAST_SIGNALS}} for outcome in nh.ALL_OUTCOMES}
    return {"co_primary": {"prior_share": _interval_block(prior_share, 0, 1),
                           "phantom_agreement": _interval_block(phantom, 0, 1), "n_ncf_missing": missing},
            "spearman_ncf_with_unscaled": _interval_block(spearman, 0, 1), "auroc": auroc}


def test_sensitivity_summary_counts_sign_and_interval_changes_and_ranges():
    cells = nh.ALL_OUTCOMES, nh.CONTRAST_SIGNALS
    first, second = (cells[0][0], cells[1][0]), (cells[0][1], cells[1][1])
    sign_only = {first: (-0.05, -0.09, -0.01), second: (-0.04, -0.08, -0.01)}  # flips sign, still excludes 0
    spans_zero = {(o, "disagreement"): (0.05, -0.01, 0.10) for o in nh.ALL_OUTCOMES[:3]}  # same sign, now spans 0
    both = {(nh.SPLIT_OUTCOME, "neural_entropy_bits"): (-0.02, -0.07, 0.03)}  # flips sign and spans 0
    by_decoder = {"swlda8": {
        "unscaled": _scenario(0.078, 0.30, 1.0, 0),
        "combinations": {
            "neural_0.8_prior_0.8": _scenario(0.060, 0.28, 0.99, 0, sign_only),
            "neural_0.8_prior_1.25": _scenario(0.044, 0.35, 0.991, 2, spans_zero),
            "neural_1.25_prior_0.8": _scenario(0.136, 0.31, 0.989, 1, both),
            # Larger estimates with the same sign and an interval that still excludes 0: no change counted.
            "neural_1.25_prior_1.25": _scenario(0.090, 0.29, 0.995, 0, {
                (outcome, "neural_top_p"): (0.08, 0.03, 0.13) for outcome in nh.ALL_OUTCOMES}),
        }}}
    summary = nh.sensitivity_summary(by_decoder)["swlda8"]
    assert summary["n_combinations"] == 4
    assert summary["prior_share_estimate_min_max"] == [0.044, 0.136]
    assert summary["phantom_agreement_estimate_min_max"] == [0.28, 0.35]
    assert summary["unscaled_prior_share_estimate"] == 0.078 and summary["unscaled_phantom_agreement_estimate"] == 0.30
    assert summary["spearman_ncf_with_unscaled_min_max"] == [0.989, 0.995]
    assert summary["n_ncf_missing_max"] == 2
    contrasts = summary["auroc_contrasts"]
    assert contrasts["n_contrasts"] == 4 * len(nh.ALL_OUTCOMES) * len(nh.CONTRAST_SIGNALS) == 48
    assert contrasts["n_sign_differs_from_unscaled"] == 2 + 0 + 1 + 0
    assert contrasts["n_interval_excludes_zero_differs_from_unscaled"] == 0 + 3 + 1 + 0


def test_sensitivity_summary_is_per_decoder_and_reads_the_unscaled_block_as_the_baseline():
    same = {"unscaled": _scenario(0.1, 0.2, 1.0, 0),
            "combinations": {"a": _scenario(0.1, 0.2, 0.99, 0), "b": _scenario(0.1, 0.2, 0.98, 0)}}
    flipped = {"unscaled": _scenario(0.1, 0.2, 1.0, 0, {(o, s): (-0.05, -0.09, -0.01) for o in nh.ALL_OUTCOMES
                                                        for s in nh.CONTRAST_SIGNALS}),
               "combinations": same["combinations"]}  # the default +0.05 combinations against a negative baseline
    summary = nh.sensitivity_summary({"swlda8": same, "logistic": flipped})
    assert summary["swlda8"]["auroc_contrasts"]["n_sign_differs_from_unscaled"] == 0
    assert summary["swlda8"]["auroc_contrasts"]["n_contrasts"] == 24
    assert summary["logistic"]["auroc_contrasts"]["n_sign_differs_from_unscaled"] == 24
    assert summary["logistic"]["auroc_contrasts"]["n_interval_excludes_zero_differs_from_unscaled"] == 0
    assert summary["swlda8"]["spearman_ncf_with_unscaled_min_max"] == [0.98, 0.99]


# ---------------------------------------------------------------- reproduction of the stored digests


def _stored_block(decoder: str, ladder: dict, measure: dict) -> dict:
    """The part of a scenario block that the two stored digests hold, read from them."""
    reference = ladder["by_decoder"][decoder]["strata"]["full"]["reference_prior"]
    source = measure if decoder == "logistic" else measure["headline_block"]
    keep = nh.SIGNAL_SIGN
    auroc = {}
    for outcome in nh.OUTCOMES + (nh.SPLIT_OUTCOME,):
        entry = source["discrimination"][outcome]
        auroc[outcome] = {
            "n": entry["n"], "n_positive": entry["n_positive"],
            "n_dropped_missing_prior_share": entry["n_dropped_missing_prior_share"],
            "single_signal": {name: {key: value for key, value in entry["single_signal"][name].items()
                                     if key in ("auroc", "auprc", "auroc_minus_prior_share")} for name in keep},
        }
    return {
        "fold_temperatures": copy.deepcopy(ladder["by_decoder"][decoder]["priors"][PRIMARY_PRIOR]["fold_temperatures"]),
        "split_flash": {key: copy.deepcopy(value) for key, value in source["split_flash"].items()
                        if key != "spearman_matrix_odd_half"},
        "co_primary": {"prior_share": copy.deepcopy(reference["prior_share"]),
                       "phantom_agreement": copy.deepcopy(reference["phantom_agreement"]),
                       "n_selections": reference["n_selections"], "n_participants": reference["n_participants"],
                       "n_ncf_missing": source["n_prior_share_missing"]},
        "auroc": auroc,
    }


@pytest.mark.skipif(not LADDER_DIGEST.exists() or not MEASURE_DIGEST.exists(), reason="stored digests not present")
def test_reproduction_check_accepts_the_stored_values_and_stops_on_any_difference():
    ladder = json.loads(LADDER_DIGEST.read_text())
    measure = json.loads(MEASURE_DIGEST.read_text())
    for decoder in ("swlda8", "logistic"):
        block = _stored_block(decoder, ladder, measure)
        report = nh.reproduction_check(decoder, block, ladder, measure)
        assert report["n_mismatches"] == 0 and report["n_values_compared"] > 100
        for mutate in (
            lambda b: b["co_primary"]["prior_share"].__setitem__(
                "ci_low", b["co_primary"]["prior_share"]["ci_low"] + 1e-15),
            lambda b: b["co_primary"]["phantom_agreement"].__setitem__("estimate", 0.0),
            lambda b: b["auroc"]["fused_error"]["single_signal"]["disagreement"]["auroc"].__setitem__("ci_high", 0.9),
            lambda b: b["auroc"]["phantom_agreement"]["single_signal"]["neural_top_p"].__setitem__("auprc", 0.0),
            lambda b: b["auroc"][nh.SPLIT_OUTCOME]["single_signal"]["neural_entropy_bits"][
                "auroc_minus_prior_share"].__setitem__("estimate", 0.123),
            lambda b: b["auroc"]["prior_capture"].__setitem__("n_positive", 0),
            lambda b: b["fold_temperatures"][0].__setitem__("t_lm", 1.0),
            lambda b: b["split_flash"].__setitem__("n_selections_used", 1),
            lambda b: b["co_primary"].__setitem__("n_ncf_missing", 1),
        ):
            broken = copy.deepcopy(block)
            mutate(broken)
            with pytest.raises(RuntimeError):
                nh.reproduction_check(decoder, broken, ladder, measure)


@pytest.fixture(scope="module")
def unscaled_inputs():
    priors = pd.read_parquet(INTERMEDIATE / "priors.parquet")
    return priors, json.loads(LADDER_DIGEST.read_text()), json.loads(MEASURE_DIGEST.read_text())


@REAL_DATA
@pytest.mark.parametrize("decoder", ["swlda8", "logistic"])
def test_unscaled_point_estimates_reproduce_the_stored_digests(decoder, unscaled_inputs):
    priors, ladder, measure = unscaled_inputs
    frames = nh.build_frames(decoder, priors, 1.0, 1.0)
    stored = _stored_block(decoder, ladder, measure)
    calibrated = frames["calibrated"]
    data = calibrated[[CLUSTER]].assign(prior_share=1.0 - calibrated["ncf"].to_numpy(),
                                        phantom_agreement=calibrated["phantom_agreement"].to_numpy())
    for name in ("prior_share", "phantom_agreement"):
        point = float(data.groupby(CLUSTER)[name].mean().mean())
        assert point == stored["co_primary"][name]["estimate"], name
    assert int(calibrated["ncf"].isna().sum()) == stored["co_primary"]["n_ncf_missing"]
    for outcome, frame in ((o, frames["signals"]) for o in nh.OUTCOMES):
        y = frame[outcome].to_numpy(dtype=int)
        for name, sign in nh.SIGNAL_SIGN.items():
            point = float(roc_auc_score(y, sign * frame[name].to_numpy(dtype=float)))
            assert point == stored["auroc"][outcome]["single_signal"][name]["auroc"]["estimate"], (outcome, name)
    y = frames["split"][nh.SPLIT_OUTCOME].to_numpy(dtype=int)
    for name, sign in nh.SIGNAL_SIGN.items():
        point = float(roc_auc_score(y, sign * frames["split"][name].to_numpy(dtype=float)))
        assert point == stored["auroc"][nh.SPLIT_OUTCOME]["single_signal"][name]["auroc"]["estimate"], name


@REAL_DATA
@pytest.mark.parametrize("decoder", ["swlda8", "logistic"])
def test_unscaled_reproduces_primary(decoder, unscaled_inputs):
    """Scale 1.0 gives decoder_ladder_digest's co-primary estimates and measure_comparison_digest's single-signal
    AUROCs and contrasts exactly, intervals included (2,000 replicates)."""
    priors, ladder, measure = unscaled_inputs
    frames = nh.build_frames(decoder, priors, 1.0, 1.0)
    block = nh.scenario_block(frames, primary_ncf=None, n_replicates=2000)
    report = nh.reproduction_check(decoder, block, ladder, measure)
    assert report["n_mismatches"] == 0
    assert report["n_values_compared"] >= 190


# ---------------------------------------------------------------- the stored digest


@pytest.mark.skipif(not HEADLINES_DIGEST.exists(), reason="digest not yet written")
def test_stored_digest_blocks():
    digest = json.loads(HEADLINES_DIGEST.read_text())
    assert {"holm", "calibration_sensitivity", "code_sha", "environment", "inputs_sha256",
            "stored_digests_sha256"} <= set(digest)
    tests = digest["holm"]["tests"]
    adjusted = nh.holm_adjust([tests[q]["raw_two_sided_p"] for q in ("Q1", "Q2", "Q3")])
    assert [tests[q]["holm_adjusted_p"] for q in ("Q1", "Q2", "Q3")] == adjusted
    intervention = json.loads(INTERVENTION_DIGEST.read_text())
    stopping = json.loads(STOPPING_DIGEST.read_text())
    assert tests["Q1"]["raw_two_sided_p"] == intervention["by_decoder"]["swlda8"]["q1"]["refit_check"][
        "refit_two_sided_p"]
    assert tests["Q2"]["raw_two_sided_p"] == stopping["headlines"]["Q2"]["holm_input"]["p_two_sided"]
    assert tests["Q3"]["raw_two_sided_p"] == stopping["headlines"]["Q3"]["holm_input"]["p_two_sided"]
    sensitivity = digest["calibration_sensitivity"]
    assert sensitivity["checks"]["unscaled_reproduces_stored_digests"]["n_mismatches"] == 0
    for decoder in ("swlda8", "logistic"):
        block = sensitivity["by_decoder"][decoder]
        assert set(block["combinations"]) == {nh.combination_key(n, p) for n, p in nh.COMBINATIONS}
        for combination in block["combinations"].values():
            assert {"co_primary", "auroc", "spearman_ncf_with_unscaled"} <= set(combination)
            assert "n_ncf_missing" in combination["co_primary"]
            assert set(combination["auroc"]) == set(nh.OUTCOMES + (nh.SPLIT_OUTCOME,))


@pytest.mark.skipif(not HEADLINES_DIGEST.exists(), reason="digest not yet written")
def test_stored_digest_scaling_checks_cover_the_main_and_split_flash_frames():
    digest = json.loads(HEADLINES_DIGEST.read_text())
    sensitivity = digest["calibration_sensitivity"]
    for decoder in ("swlda8", "logistic"):
        applied = sensitivity["by_decoder"][decoder]["checks"]["scaling_applied"]
        assert set(applied) == {nh.combination_key(n, p) for n, p in nh.COMBINATIONS}
        for neural_scale, prior_scale in nh.COMBINATIONS:
            check = applied[nh.combination_key(neural_scale, prior_scale)]
            for key, scale in (("neural_temperature_ratio_min_max", neural_scale),
                               ("prior_temperature_ratio_min_max", prior_scale),
                               ("split_flash_neural_temperature_ratio_min_max", neural_scale),
                               ("split_flash_prior_temperature_ratio_min_max", prior_scale)):
                assert check[key] == pytest.approx([scale, scale], abs=1e-12), (decoder, key)
            assert check["rows_aligned_with_primary"] is True
            assert check["split_flash_folds_match_primary_split"] is True
            assert check["raw_posteriors_unchanged"] is True
            assert check["calibrated_rows_rebuilt_from_scaled_temperatures"] is True
    intervention = json.loads(INTERVENTION_DIGEST.read_text())
    q1 = intervention["by_decoder"]["swlda8"]["q1"]
    assert digest["holm"]["tests"]["Q1"]["raw_two_sided_p"] == q1["holm_input"]["p_two_sided"]
    assert digest["stored_digests_sha256"]["ncf_intervention_digest.json"] == nh.sha256_file(INTERVENTION_DIGEST)
