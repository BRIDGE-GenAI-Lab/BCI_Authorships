"""Tests for the measurement properties of the prior share: completeness, reliability, sensitivity."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from authorship import measures  # noqa: E402
from authorship.attribution import fuse  # noqa: E402
import ncf_measurement as nm  # noqa: E402
from run_stats import CLUSTER, cluster_bootstrap, participant_mean  # noqa: E402

N = 36


# ---------------------------------------------------------------- (A) fused-posterior signals


def test_fused_entropy_and_margin():
    fused = np.full(N, 0.4 / (N - 2))
    fused[3], fused[9] = 0.35, 0.25
    table = nm.fused_signals(np.stack([fused, np.full(N, 1.0 / N)]))
    assert list(table.columns) == ["fused_entropy_bits", "fused_margin"]
    expected = -np.sum(fused * np.log2(fused))
    assert table["fused_entropy_bits"].iloc[0] == pytest.approx(expected, rel=1e-12)
    assert table["fused_margin"].iloc[0] == pytest.approx(0.10, abs=1e-12)
    assert table["fused_entropy_bits"].iloc[1] == pytest.approx(np.log2(N), rel=1e-12)
    assert table["fused_margin"].iloc[1] == pytest.approx(0.0, abs=1e-15)
    assert nm.NEW_SIGNAL_SIGN == {"fused_entropy_bits": 1, "fused_margin": -1}


def _synthetic_selections(n_participants: int = 12, per: int = 30, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n_participants * per)
    return pd.DataFrame({
        CLUSTER: np.repeat([f"p{i:02d}" for i in range(n_participants)], per),
        "x1": x1, "x2": 0.5 * x1 + rng.normal(size=len(x1)), "x3": rng.normal(size=len(x1)),
        "outcome": (rng.random(len(x1)) < 1 / (1 + np.exp(-x1))).astype(int),
    })


def test_single_signal_draws_equal_the_existing_bootstrap():
    frame = _synthetic_selections()
    signs = {"x1": 1, "x2": -1, "x3": 1}
    reference = measures.bootstrap_cv_auroc(frame, base_features=["x1", "x2"], added_feature="x3",
                                            outcomes=["outcome"], single_signals=signs, n_replicates=9, seed=4)
    draws = nm.single_signal_draws(frame, signs, ["outcome"], n_replicates=9, seed=4)
    for name in signs:
        np.testing.assert_array_equal(draws["outcome"][name], reference["outcome"][f"single:{name}"])


# ---------------------------------------------------------------- (B) reliability


def _ordered_frame() -> pd.DataFrame:
    return pd.DataFrame({
        CLUSTER: ["a"] * 5 + ["b"] * 4 + ["c"] * 1,
        "session_id": ["S2", "S1", "S1", "S1", "S2", "S1", "S1", "S1", "S1", "S1"],
        "relative_path": ["r1", "r2", "r1", "r1", "r1", "r1", "r1", "r2", "r2", "r1"],
        "trial_number": [1, 1, 2, 1, 2, 1, 2, 1, 2, 1],
    })


def test_recorded_order_halves_alternate_within_participant():
    frame = _ordered_frame()
    halves, excluded = nm.recorded_order_halves(frame)
    # Participant a in recorded order: (S1,r1,1)=3, (S1,r1,2)=2, (S1,r2,1)=1, (S2,r1,1)=0, (S2,r1,2)=4.
    assert halves[[3, 2, 1, 0, 4]].tolist() == [0, 1, 0, 1, 0]
    assert halves[[5, 6, 7, 8]].tolist() == [0, 1, 0, 1]
    # A participant with a single selection cannot be split and is excluded, not given one half.
    assert halves[9] == -1 and excluded == ["c"]


def test_spearman_brown_and_split_half_reliability():
    assert nm.spearman_brown(0.5) == pytest.approx(2 / 3)
    assert nm.spearman_brown(1.0) == 1.0
    a = np.array([[1.0, 0.0], [2.0, 1.0], [3.0, 0.0], [4.0, 1.0]])
    b = np.array([[1.1, 1.0], [2.2, 0.0], [2.9, 1.0], [4.2, 0.0]])
    rel = nm.split_half_reliability(a, b)
    r0 = np.corrcoef(a[:, 0], b[:, 0])[0, 1]
    assert rel[0] == pytest.approx(2 * r0 / (1 + r0), rel=1e-12)
    assert rel[1] == pytest.approx(nm.spearman_brown(-1.0))


def test_half_means_follow_participant_order():
    values = pd.DataFrame({"m": [1.0, 3.0, 5.0, 7.0, 10.0, 20.0]})
    clusters = np.array(["x", "x", "x", "x", "y", "y"])
    halves = np.array([0, 1, 0, 1, 0, 1])
    order, mean_a, mean_b = nm.half_means(values, clusters, halves, order=np.array(["y", "x"]))
    assert order.tolist() == ["y", "x"]
    np.testing.assert_allclose(mean_a[:, 0], [10.0, 3.0])
    np.testing.assert_allclose(mean_b[:, 0], [20.0, 5.0])


def test_reliability_bootstrap_matches_cluster_bootstrap_and_pairs_differences():
    rng = np.random.default_rng(1)
    frame = _synthetic_selections(n_participants=15, per=10, seed=2)
    frame = frame.assign(session_id="S1", relative_path="r1", trial_number=np.tile(np.arange(10), 15))
    frame["m1"] = rng.normal(size=len(frame)) + np.repeat(rng.normal(size=15), 10)
    frame["m2"] = rng.normal(size=len(frame)) + 0.5 * np.repeat(rng.normal(size=15), 10)
    halves, _ = nm.recorded_order_halves(frame)
    clusters, draws = measures.replicate_draws(frame[CLUSTER].to_numpy(), 25, 7)
    order, mean_a, mean_b = nm.half_means(frame[["m1", "m2"]], frame[CLUSTER].to_numpy(), halves, order=clusters)
    boot = nm.reliability_draws(mean_a, mean_b, draws)
    assert boot.shape == (25, 2)

    data = frame.assign(half=halves)

    def statistic(sample):
        means = sample.groupby([CLUSTER, "half"])["m1"].mean().unstack("half")
        return nm.spearman_brown(float(np.corrcoef(means[0], means[1])[0, 1]))

    reference = cluster_bootstrap(data[[CLUSTER, "half", "m1"]], statistic, n_replicates=25, seed=7)
    np.testing.assert_allclose(boot[:, 0], reference["_draws"], rtol=0, atol=1e-12)
    paired = nm.paired_reliability_differences(boot, reference_column=0)
    np.testing.assert_allclose(paired[:, 1], boot[:, 0] - boot[:, 1])


def test_random_splits_are_deterministic_and_balanced():
    frame = _synthetic_selections(n_participants=6, per=7, seed=3)
    values = frame[["x1", "x2"]]
    first = nm.random_split_reliability(values, frame[CLUSTER].to_numpy(), n_splits=5, seed=11)
    second = nm.random_split_reliability(values, frame[CLUSTER].to_numpy(), n_splits=5, seed=11)
    np.testing.assert_array_equal(first, second)
    assert first.shape == (5, 2)
    sizes = nm.random_half_sizes(np.array(["p"] * 7), np.random.default_rng(0))
    assert sorted(sizes) == [3, 4]


# ---------------------------------------------------------------- (C) sensitivity


def test_paired_effect_and_participants_for_power():
    diffs = np.array([0.1, 0.3, 0.2, 0.4])
    d = nm.paired_effect(diffs)
    assert d == pytest.approx(diffs.mean() / diffs.std(ddof=1))
    assert nm.participants_for_power(d) == pytest.approx(((1.96 + 0.8416) / abs(d)) ** 2)
    assert nm.participants_for_power(0.0) == float("inf")


def test_participant_mean_difference_draws_match_cluster_bootstrap():
    frame = _synthetic_selections(n_participants=10, per=8, seed=5)
    clusters, draws = measures.replicate_draws(frame[CLUSTER].to_numpy(), 30, 9)
    per_participant = nm.participant_means(frame["x1"].to_numpy(), frame[CLUSTER].to_numpy(), clusters)
    fast = nm.mean_difference_draws(per_participant, draws)
    reference = cluster_bootstrap(frame[[CLUSTER, "x1"]], lambda data: participant_mean(data, "x1"),
                                  n_replicates=30, seed=9)
    np.testing.assert_allclose(fast, reference["_draws"], rtol=0, atol=1e-12)
    assert per_participant.mean() == pytest.approx(participant_mean(frame, "x1"), rel=1e-12)


def test_system_selection_measures_match_their_definitions():
    rng = np.random.default_rng(6)
    neural = rng.dirichlet(np.full(N, 0.3), size=20)
    prior = rng.dirichlet(np.full(N, 0.5), size=20)
    targets = rng.integers(0, N, size=20)
    for beta in (0.5, 1.0, 2.0):
        table = nm.system_selection_measures(neural, prior, targets, beta)
        for row in range(20):
            fused = fuse(neural[row], prior[row], beta=beta)
            n_arg, f_arg = int(neural[row].argmax()), int(fused.argmax())
            assert table["reversal"].iloc[row] == float(n_arg != f_arg)
            assert table["fused_minus_neural_top_p"].iloc[row] == pytest.approx(fused.max() - neural[row].max())
            assert table["phantom"].iloc[row] == float(f_arg == targets[row] and n_arg != targets[row])
            assert table["capture"].iloc[row] == float(n_arg == targets[row] and f_arg != targets[row])
        np.testing.assert_allclose(
            table["prior_share"], measures.prior_share_variants(measures.fuse_rows(neural, prior, beta),
                                                                 neural, prior, "kl"), rtol=0, atol=0)


# ---------------------------------------------------------------- fused entropy, prior entropy and the tempered reference


def test_tempered_prior_share_equals_prior_share_at_beta_one_and_is_zero_for_a_uniform_prior():
    rng = np.random.default_rng(8)
    neural = rng.dirichlet(np.full(N, 0.3), size=25)
    prior = rng.dirichlet(np.full(N, 0.5), size=25)
    fused = measures.fuse_rows(neural, prior, 1.0)
    np.testing.assert_array_equal(nm.prior_share_tempered(fused, neural, prior, 1.0),
                                  measures.prior_share_variants(fused, neural, prior, "kl"))
    uniform = np.full((25, N), 1.0 / N)
    for beta in (0.25, 0.5, 1.0, 2.0, 4.0):
        fused_uniform = measures.fuse_rows(neural, uniform, beta)
        tempered = nm.prior_share_tempered(fused_uniform, neural, uniform, beta)
        assert np.nanmax(np.abs(tempered)) <= 1e-12
        untempered = measures.prior_share_variants(fused_uniform, neural, uniform, "kl")
        if beta != 1.0:
            assert np.nanmean(untempered) > 0.01
    reference = nm.tempered_reference(neural, 2.0)
    expected = neural ** 2 / (neural ** 2).sum(axis=1, keepdims=True)
    np.testing.assert_allclose(reference, expected, rtol=1e-12, atol=1e-15)
    assert nm.tempered_reference(neural, 1.0) is neural


def test_system_measures_add_fused_entropy_prior_entropy_and_tempered_share():
    rng = np.random.default_rng(9)
    neural = rng.dirichlet(np.full(N, 0.3), size=10)
    other_neural = rng.dirichlet(np.full(N, 0.3), size=10)
    prior = rng.dirichlet(np.full(N, 0.5), size=10)
    targets = rng.integers(0, N, size=10)
    table = nm.system_selection_measures(neural, prior, targets, 2.0)
    fused = measures.fuse_rows(neural, prior, 2.0)
    np.testing.assert_allclose(table["fused_entropy_bits"], nm.fused_signals(fused)["fused_entropy_bits"], rtol=0, atol=0)
    floored = np.maximum(prior, 1e-12)
    np.testing.assert_allclose(table["prior_entropy_bits"], -np.sum(floored * np.log2(floored), axis=1), rtol=0, atol=0)
    np.testing.assert_array_equal(table["prior_share_tempered"], nm.prior_share_tempered(fused, neural, prior, 2.0))
    # The prior entropy never reads the neural posterior.
    other = nm.system_selection_measures(other_neural, prior, targets, 0.5)
    np.testing.assert_array_equal(other["prior_entropy_bits"], table["prior_entropy_bits"])


def test_contiguous_halves_split_first_and_second_half_in_recorded_order():
    frame = _ordered_frame()
    halves, excluded = nm.contiguous_halves(frame)
    # Participant a (5 selections) in recorded order: rows 3, 2, 1 then 0, 4.
    assert halves[[3, 2, 1, 0, 4]].tolist() == [0, 0, 0, 1, 1]
    assert halves[[5, 6, 7, 8]].tolist() == [0, 0, 1, 1]
    assert halves[9] == -1 and excluded == ["c"]


def test_participants_needed_from_the_paired_t_test():
    from statsmodels.stats.power import TTestPower

    for d in (0.3, 0.9, 2.0, -0.5):
        exact = TTestPower().solve_power(effect_size=abs(d), alpha=0.05, power=0.8, alternative="two-sided")
        assert nm.participants_needed_paired_t(d) == int(np.ceil(exact - 1e-9))
    assert nm.participants_needed_paired_t(8.0) >= 2
    assert nm.participants_needed_paired_t(0.0) == float("inf")
    assert nm.participants_needed_paired_t(0.05) > nm.participants_for_power(0.05) - 1


def test_abs_d_sign_test():
    result = nm.abs_d_sign_test(np.array([0.9, -0.8, 0.1, 0.5, 0.3]), np.array([0.5, 0.2, -0.4, 0.5, 0.1]))
    assert (result["n_prior_share_larger"], result["n_other_larger"], result["n_ties"]) == (3, 1, 1)
    from scipy.stats import binomtest

    assert result["p_two_sided"] == pytest.approx(binomtest(3, 4, 0.5).pvalue)


def test_exponent_summary_has_counts_but_no_medians():
    comparisons = {
        "prior:a": {"prior_share": {"d": 0.5, "detected": True, "participants_needed_80_power_paired_t": 34,
                                    "participants_needed_80_power_normal_approx": 31.4}},
        "beta:0.5": {"prior_share": {"d": 4.0, "detected": True, "participants_needed_80_power_paired_t": 3,
                                     "participants_needed_80_power_normal_approx": 0.5}},
        "beta:2.0": {"prior_share": {"d": 0.01, "detected": False, "participants_needed_80_power_paired_t": 78000,
                                     "participants_needed_80_power_normal_approx": 78400.0}},
    }
    summary = nm.sensitivity_summary(comparisons, measures={"prior_share": "prior_share"}, constant={})
    assert summary["prior_share"]["exponents"] == {"n_comparisons": 2, "n_detected": 1}
    assert summary["prior_share"]["priors"]["median_participants_needed_paired_t"] == 34
    assert summary["prior_share"]["priors"]["median_participants_needed_normal_approx"] == 31.4


def test_compare_with_previous_allows_only_listed_changes():
    old = {"a": {"x": 1.0, "n": 31.4, "m": 2}, "seconds": 3.0, "lst": [1, 2]}
    new = {"a": {"x": 1.0, "n_normal_approx": 31.4, "m": 2, "extra": 5}, "seconds": 9.0, "lst": [1, 2]}
    summary = nm.compare_with_previous(old, new, renamed={"n": "n_normal_approx"}, dropped=(r"(^|/)seconds$",))
    assert summary["n_unchanged"] == 4 and summary["n_renamed"] == 1 and summary["n_dropped"] == 1
    with pytest.raises(RuntimeError):
        nm.compare_with_previous(old, {**new, "lst": [1, 3]}, renamed={"n": "n_normal_approx"},
                                 dropped=(r"(^|/)seconds$",))
    with pytest.raises(RuntimeError):
        nm.compare_with_previous(old, {**new, "a": {"x": 1.0, "m": 2}}, renamed={"n": "n_normal_approx"},
                                 dropped=(r"(^|/)seconds$",))


# ---------------------------------------------------------------- system level


def _system_table(n_models: int = 7, seed: int = 0) -> pd.DataFrame:
    import dynamic_stopping as ds

    rng = np.random.default_rng(seed)
    rows = []
    for model in range(n_models):
        strength = rng.normal()
        for beta in (0.25, 0.5, 1.0, 2.0, 4.0):
            share = 0.5 * strength / beta + rng.normal(scale=0.1)
            rows.append({"prior_model": f"m{model}", "beta": beta,
                         "mean_prior_share": share, "reversal_rate": 0.3 * share + rng.normal(scale=0.1),
                         "mean_fused_minus_neural_top_p": -share + rng.normal(scale=0.1),
                         "mean_prior_share_tempered": share / (1 + beta) + rng.normal(scale=0.05),
                         "mean_fused_entropy_bits": share + rng.normal(scale=0.2),
                         **{name: share + rng.normal(scale=0.3) for name in ds.SYSTEM_FOOTPRINTS}})
    return pd.DataFrame(rows).sort_values(["prior_model", "beta"]).reset_index(drop=True)


def test_system_level_correlations_mirror_dynamic_stopping():
    import dynamic_stopping as ds

    table = _system_table()
    reference = ds.system_correlations(table, n_replicates=40, seed=3)
    mine = nm.system_level_correlations(table, predictors=nm.D_PREDICTOR_NAMES, n_replicates=40, seed=3)
    for footprint in ds.SYSTEM_FOOTPRINTS:
        for predictor in ds.SYSTEM_PREDICTORS:
            assert mine["spearman"][footprint][predictor] == reference[footprint][predictor]
        assert (mine["spearman"][footprint]["mean_prior_share_minus_reversal_rate"]
                == reference[footprint]["mean_prior_share_minus_reversal_rate"])
    assert mine["resampling"] == reference["resampling"] and mine["n_priors"] == 7


def test_system_level_differences_use_the_same_resample():
    table = _system_table(seed=1)
    mine = nm.system_level_correlations(table, predictors=nm.D_PREDICTOR_NAMES, n_replicates=30, seed=5,
                                        keep_draws=True)
    draws = mine["_draws"]
    for footprint in nm.SYSTEM_FOOTPRINTS:
        for other in nm.D_PREDICTOR_NAMES:
            if other == "mean_prior_share_tempered":
                continue
            key = f"mean_prior_share_tempered_minus_{other}"
            np.testing.assert_array_equal(
                draws[(footprint, key)],
                np.asarray(draws[(footprint, "mean_prior_share_tempered")]) - np.asarray(draws[(footprint, other)]))
            point = mine["spearman"][footprint]
            assert point[key]["estimate"] == pytest.approx(
                point["mean_prior_share_tempered"]["estimate"] - point[other]["estimate"], abs=1e-15)


def test_earlier_comparison_record_is_replaced_not_compared():
    old = {"x": 1.0, "checks": {"earlier_digest_values_unchanged": {"n_unchanged": 5, "renamed_keys": {"a": "b"}}}}
    new = {"x": 1.0, "checks": {"earlier_digest_values_unchanged": {"n_unchanged": 7}}}
    summary = nm.compare_with_previous(old, new, renamed=nm.RENAMED_KEYS, dropped=nm.CHANGED_BY_DESIGN)
    assert summary["n_unchanged"] == 1 and summary["n_dropped"] == 2


# ---------------------------------------------------------------- within one exponent, prior alone, other rules


def _scoped_table(seed: int = 4) -> pd.DataFrame:
    table = _system_table(n_models=9, seed=seed)
    rng = np.random.default_rng(seed + 1)
    table["prior_kl_from_uniform_bits"] = np.repeat(rng.random(9) * 3, 5) + rng.normal(scale=0.05, size=len(table))
    table["prior_peakedness"] = table["prior_kl_from_uniform_bits"] / table["beta"]
    return table


def test_sign_aware_differences_compare_absolute_correlations():
    table = _system_table(seed=2)
    out = nm.system_level_correlations(table, predictors=nm.D_PREDICTOR_NAMES, n_replicates=20, seed=1,
                                       keep_draws=True)
    draws = out["_draws"]
    for footprint in nm.SYSTEM_FOOTPRINTS:
        for other in nm.D_PREDICTOR_NAMES:
            if other == nm.D_REFERENCE:
                continue
            key = f"{nm.D_REFERENCE}_abs_minus_abs_{other}"
            np.testing.assert_array_equal(
                draws[(footprint, key)],
                np.abs(draws[(footprint, nm.D_REFERENCE)]) - np.abs(draws[(footprint, other)]))
        assert set(out["sign"][footprint]) == set(nm.D_PREDICTOR_NAMES)


def test_within_exponent_statistics():
    from scipy.stats import rankdata, spearmanr

    table = _scoped_table()
    stats = nm.within_exponent_statistics(table, predictors=("mean_prior_share_tempered", "reversal_rate",
                                                             "prior_peakedness"))
    footprint = nm.SYSTEM_FOOTPRINTS[1]
    expected = np.mean([spearmanr(g["reversal_rate"], g[footprint]).correlation for _, g in table.groupby("beta")])
    assert stats[("mean_within", footprint, "reversal_rate")] == pytest.approx(expected, rel=1e-12)
    ranks_x, ranks_y = rankdata(table["reversal_rate"]), rankdata(table[footprint])
    dummies = pd.get_dummies(table["beta"]).to_numpy(dtype=float)
    resid = lambda v: v - dummies @ np.linalg.lstsq(dummies, v, rcond=None)[0]
    a, b = resid(ranks_x), resid(ranks_y)
    assert stats[("partial_on_beta", footprint, "reversal_rate")] == pytest.approx(
        float(a @ b / np.sqrt((a @ a) * (b @ b))), rel=1e-10)
    assert stats[("mean_within_abs_difference", footprint, "reversal_rate")] == pytest.approx(
        abs(stats[("mean_within", footprint, "mean_prior_share_tempered")])
        - abs(stats[("mean_within", footprint, "reversal_rate")]), abs=1e-15)


def test_within_exponent_rank_correlation_and_partial():
    table = _scoped_table(seed=6)
    footprint = nm.SYSTEM_FOOTPRINTS[0]
    centred = {c: (table.groupby("beta")[c].rank() - table.groupby("beta")[c].rank().groupby(table["beta"])
                   .transform("mean")).to_numpy()
               for c in ("mean_prior_share_tempered", "prior_kl_from_uniform_bits", footprint)}
    t, k, y = centred["mean_prior_share_tempered"], centred["prior_kl_from_uniform_bits"], centred[footprint]
    expected_r = float(t @ k / np.sqrt((t @ t) * (k @ k)))
    assert nm.within_exponent_rank_correlation(table, "mean_prior_share_tempered", "prior_kl_from_uniform_bits") \
        == pytest.approx(expected_r, rel=1e-12)
    design = np.column_stack([np.ones(len(t)), k])
    rt = t - design @ np.linalg.lstsq(design, t, rcond=None)[0]
    ry = y - design @ np.linalg.lstsq(design, y, rcond=None)[0]
    assert nm.within_exponent_partial(table, "mean_prior_share_tempered", footprint, "prior_kl_from_uniform_bits") \
        == pytest.approx(float(rt @ ry / np.sqrt((rt @ rt) * (ry @ ry))), rel=1e-10)


def test_prior_bootstrap_draws_follow_system_correlations():
    import dynamic_stopping as ds
    from scipy.stats import spearmanr

    table = _system_table(seed=3)
    reference = ds.system_correlations(table, n_replicates=25, seed=9)
    footprint = ds.SYSTEM_FOOTPRINTS[2]
    out = nm.prior_bootstrap(
        table, lambda frame: {"r": float(spearmanr(frame["reversal_rate"], frame[footprint]).correlation)},
        n_replicates=25, seed=9)
    assert out["r"] == reference[footprint]["reversal_rate"]


def test_prior_kl_from_uniform_bits():
    rows = np.array([np.full(N, 1.0 / N), np.r_[0.5, np.full(N - 1, 0.5 / (N - 1))]])
    kl = nm.prior_kl_from_uniform_bits(rows)
    assert kl[0] == pytest.approx(0.0, abs=1e-12)
    expected = float(np.sum(rows[1] * np.log2(rows[1] * N)))
    assert kl[1] == pytest.approx(expected, rel=1e-12)
