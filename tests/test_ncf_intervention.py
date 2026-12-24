"""Tests for the dual-source intervention (EEG replaced by another selection's, context replaced by a permuted one)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from authorship.calibration import apply_temperature  # noqa: E402
from authorship.flashes import posterior_path  # noqa: E402
from authorship.measures import fuse_rows, prior_share_variants  # noqa: E402
from authorship.source_shares import source_shares  # noqa: E402
import ncf_counterfactual as nc  # noqa: E402
import ncf_intervention as ni  # noqa: E402
from run_stats import CLUSTER  # noqa: E402


def _peaked(index: int, top: float, k: int = 4) -> np.ndarray:
    row = np.full(k, (1.0 - top) / (k - 1))
    row[index] = top
    return row


def _selections(cells: list[tuple[str, str, str]]) -> pd.DataFrame:
    """One selection per (participant, study, condition) entry, in order."""
    return pd.DataFrame({CLUSTER: [c[0] for c in cells], "study": [c[1] for c in cells],
                         "condition": [c[2] for c in cells]})


# ---------------------------------------------------------------- exclusions and pools


def test_nonpermutable_and_unreplaceable_excluded():
    selections = _selections([
        ("StudyB:B_01", "StudyB", "CB"),  # 0: no permuted context
        ("StudyB:B_01", "StudyB", "CB"),  # 1: eligible
        ("StudyB:B_01", "StudyB", "CB"),  # 2: eligible
        ("StudyB:B_02", "StudyB", "CB"),  # 3: alone in its pool
        ("StudyL:L_01", "StudyL", "RC"),  # 4: alone in its pool and no permuted context
    ])
    positions, candidates, counts = ni.eligible_selections(selections, permutable_row_ids=[1, 2, 3])
    np.testing.assert_array_equal(positions, [1, 2])
    assert [sorted(c.tolist()) for c in candidates] == [[0, 2], [0, 1]]
    assert counts["n_static"] == 5
    assert counts["n_nonpermutable_excluded"] == 2
    assert counts["n_unreplaceable_excluded"] == 2
    assert counts["n_excluded_both_reasons"] == 1
    assert counts["n_excluded"] == 3
    assert counts["n_eligible"] == 2

    # The same two kinds are dropped and counted by intervention_rates itself.
    neural = np.stack([_peaked(i % 4, 0.7) for i in range(4)])
    prior = np.full((4, 4), 0.25)
    permuted = [np.empty((0, 4)), np.stack([_peaked(1, 0.6)] * 3), np.stack([_peaked(2, 0.6)] * 3),
                np.stack([_peaked(3, 0.6)] * 3)]
    pools = [neural[[1, 2]], neural[[0, 2]], neural[[0, 1]], np.empty((0, 4))]
    rates = ni.intervention_rates(neural, prior, permuted, pools, rng=np.random.default_rng(0))
    assert rates["position"].tolist() == [1, 2]
    exclusions = rates.attrs["exclusions"]
    assert exclusions["n_nonpermutable_excluded"] == 1
    assert exclusions["n_unreplaceable_excluded"] == 1
    assert exclusions["n_eligible"] == 2
    assert set(rates.columns) >= {"r_prior", "r_neural", "delta", "n_prior_draws", "n_neural_draws"}


def test_replacement_never_self():
    cells = [("StudyB:B_01", "StudyB", "CB")] * 3 + [("StudyL:L_01", "StudyL", "CB")] * 2 + \
            [("StudyL:L_01", "StudyL", "RC")] * 4
    selections = _selections(cells)
    pools = ni.replacement_pool(selections)
    candidates = ni.replacement_candidates(selections, pools)
    for position, row_candidates in enumerate(candidates):
        assert position not in row_candidates.tolist()
        key = (selections[CLUSTER].iat[position], selections["condition"].iat[position])
        assert sorted(row_candidates.tolist()) == sorted(set(pools[key].tolist()) - {position})

    # End to end: three EEG rows that each point to a different symbol, with a flat prior. Every
    # replacement by another row changes the emission; a draw of the row itself never would.
    neural = np.stack([_peaked(0, 0.97), _peaked(1, 0.97), _peaked(2, 0.97)])
    prior = np.full((3, 4), 0.25)
    toy = _selections([("StudyB:B_01", "StudyB", "CB")] * 3)
    toy_candidates = ni.replacement_candidates(toy, ni.replacement_pool(toy))
    permuted = [np.stack([_peaked(3, 0.5)] * 5)] * 3
    for seed in range(20):
        rates = ni.intervention_rates(neural, prior, permuted, [neural[c] for c in toy_candidates],
                                      rng=np.random.default_rng(seed))
        np.testing.assert_array_equal(rates["r_neural"].to_numpy(), [1.0, 1.0, 1.0])


def test_intervention_rates_hand_case():
    # Row 0: strong EEG for symbol 0 and a mild prior; every replacement EEG points elsewhere, every
    # permuted prior is too weak to move the strong EEG.
    # Row 1: flat EEG and a strong prior for symbol 1; every permuted prior points elsewhere, every
    # replacement EEG is flat too.
    neural = np.stack([_peaked(0, 0.97), np.full(4, 0.25)])
    prior = np.stack([np.array([0.4, 0.2, 0.2, 0.2]), _peaked(1, 0.97)])
    permuted = [np.stack([_peaked(1, 0.7), _peaked(2, 0.7), _peaked(3, 0.7)]),
                np.stack([_peaked(0, 0.9), _peaked(2, 0.9), _peaked(3, 0.9), _peaked(0, 0.8)])]
    pools = [np.stack([_peaked(1, 0.97), _peaked(2, 0.97), _peaked(3, 0.97)]),
             np.stack([np.full(4, 0.25), np.full(4, 0.25)])]
    rates = ni.intervention_rates(neural, prior, permuted, pools, rng=np.random.default_rng(1), n_neural_draws=50)
    assert rates["emitted"].tolist() == [0, 1]
    assert rates["r_neural"].tolist() == [1.0, 0.0]
    assert rates["r_prior"].tolist() == [0.0, 1.0]
    assert rates["delta"].tolist() == [-1.0, 1.0]
    assert rates["n_prior_draws"].tolist() == [3, 4]
    assert rates["n_neural_draws"].tolist() == [50, 50]


def test_prior_rates_reproduce_the_counterfactual_flips():
    rng = np.random.default_rng(5)
    neural = rng.dirichlet(np.full(36, 0.3), size=25)
    prior_matrix = rng.dirichlet(np.full(36, 0.4), size=15)
    t_lm = rng.choice([0.8, 2.3, 2.4], size=25)
    prior = np.stack([apply_temperature(prior_matrix[i % 15], t) for i, t in enumerate(t_lm)])
    emitted = fuse_rows(neural, prior, 1.0).argmax(axis=1)
    index = rng.integers(0, 15, size=(25, 9))
    permuted = ni.tempered_permuted_priors(prior_matrix, index, t_lm)
    pools = [neural[[j for j in range(25) if j != i]] for i in range(25)]
    rates = ni.intervention_rates(neural, prior, list(permuted), pools, rng=np.random.default_rng(0))
    expected = nc.flip_share(nc.counterfactual_flips(neural, emitted, t_lm, prior_matrix, index))
    np.testing.assert_array_equal(rates["r_prior"].to_numpy(), expected)
    np.testing.assert_array_equal(rates["emitted"].to_numpy(), emitted)


def test_static_only():
    selections = _selections([
        ("StudyF:F_03", "StudyF", "Static"),
        ("StudyF:F_03", "StudyF", "Static"),
        ("StudyF:F_03", "StudyF", "Dyn"),
        ("StudyF:F_03", "StudyF", "Dyn"),
        ("StudyF:F_03", "StudyF", "DynBigram"),
        ("StudyN:N_01", "StudyN", "Wet"),
        ("StudyN:N_01", "StudyN", "Wet"),
        ("StudyN:N_01", "StudyN", "Dry"),
    ])
    pools = ni.replacement_pool(selections)
    assert set(pools) == {("StudyF:F_03", "Static")}
    assert sorted(np.concatenate(list(pools.values())).tolist()) == [0, 1]
    candidates = ni.replacement_candidates(selections, pools)
    assert all(len(candidates[i]) == 0 for i in range(2, 8))
    positions, _, counts = ni.eligible_selections(selections, permutable_row_ids=range(8))
    np.testing.assert_array_equal(positions, [0, 1])
    assert counts["n_dynamic_excluded"] == 6
    assert counts["n_static"] == 2
    with pytest.raises(ValueError):
        ni.replacement_pool(_selections([("X:1", "StudyX", "Odd")]))


# ---------------------------------------------------------------- partial Spearman and orientation


def test_partial_spearman_orientation():
    rng = np.random.default_rng(11)
    n, groups = 600, np.repeat(np.arange(30), 20)
    covariate = rng.normal(size=(n, 1))
    y = rng.normal(size=n)
    rising = y + 2.0 * rng.normal(size=n)
    falling = -y + 0.3 * rng.normal(size=n)
    rho_rising = ni.cross_fitted_partial_spearman(rising, y, covariate, groups)
    rho_falling = ni.cross_fitted_partial_spearman(falling, y, covariate, groups)
    assert rho_rising > 0.1
    assert rho_falling < -0.5

    block = ni.orientation_comparison({"rising": rho_rising, "falling": rho_falling}, reference="rising",
                                      signs={"rising": 1, "falling": -1})
    assert block["falling"]["raw_rho"] == rho_falling
    assert block["falling"]["observed_sign"] == -1
    assert block["falling"]["oriented_rho"] == pytest.approx(-rho_falling)
    assert block["falling"]["abs_rho"] == pytest.approx(abs(rho_falling))
    # |rho| is compared, so the falling predictor counts as the stronger one despite its sign.
    assert block["falling"]["abs_rho_reference_minus_abs_rho"] < 0
    assert block["rising"]["observed_sign"] == 1


def test_partial_spearman_removes_covariate_signal():
    rng = np.random.default_rng(3)
    n = 2000
    groups = np.repeat(np.arange(40), n // 40)
    covariate = rng.uniform(0.0, 3.0, size=n)
    y = np.sin(2.0 * covariate) + covariate ** 2 + rng.normal(size=n)
    x = covariate.copy()
    assert spearmanr(x, y).correlation > 0.8
    rho = ni.cross_fitted_partial_spearman(x, y, covariate[:, None], groups)
    assert abs(rho) < 0.05


def test_cross_fitted_residuals_use_grouped_folds(monkeypatch):
    from sklearn.model_selection import GroupKFold

    seen = []
    original_split = GroupKFold.split

    def spy(self, X, y=None, groups=None):
        for train, test in original_split(self, X, y, groups):
            seen.append((set(np.asarray(groups)[train]), set(np.asarray(groups)[test]), len(test)))
            yield train, test

    monkeypatch.setattr(GroupKFold, "split", spy)
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(10), 15)
    residuals = ni.cross_fitted_residuals(rng.normal(size=150), rng.normal(size=(150, 2)), groups)
    assert len(seen) == 5 and sum(size for _, _, size in seen) == 150
    assert all(not (train & test) for train, test, _ in seen)
    assert np.isfinite(residuals).all()
    with pytest.raises(ValueError):
        ni.cross_fitted_residuals(np.array([np.nan] + [0.0] * 149), rng.normal(size=(150, 2)), groups)


def test_rank_statistics_match_scipy_and_sklearn():
    rng = np.random.default_rng(4)
    a = rng.integers(0, 6, size=300).astype(float)
    b = a + rng.normal(size=300)
    b[:5] = np.nan
    finite = np.isfinite(b)
    assert ni.spearman(a, b) == pytest.approx(spearmanr(a[finite], b[finite]).correlation, abs=1e-12)
    positive = rng.random(300) < 0.4
    score = np.round(rng.normal(size=300) + positive, 1)
    assert ni.auroc(positive, score) == pytest.approx(roc_auc_score(positive, score), abs=1e-12)
    assert np.isnan(ni.auroc(np.zeros(10, dtype=bool), np.arange(10.0)))


def test_two_sided_bootstrap_p_counts_replicates_on_both_sides_of_zero():
    draws = np.array([-0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    assert ni.bootstrap_p(draws) == pytest.approx(0.2)
    assert ni.bootstrap_p(np.full(10, 0.5)) == pytest.approx(1.0 / 11)


def test_shapley_identity():
    rng = np.random.default_rng(2)
    for _ in range(50):
        r_prior, r_neural, v_none = rng.random(3)
        phi_prior, phi_neural = ni.two_player_shapley(v_none=v_none, v_prior_kept=1.0 - r_neural,
                                                      v_neural_kept=1.0 - r_prior, v_both=1.0)
        assert phi_prior - phi_neural == pytest.approx(r_prior - r_neural, abs=1e-12)


# ---------------------------------------------------------------- share variants


def test_share_variants():
    rng = np.random.default_rng(8)
    neural = rng.dirichlet(np.full(36, 0.5), size=40)
    prior = rng.dirichlet(np.full(36, 0.5), size=40)
    neural[0] = prior[0] = np.full(36, 1.0 / 36)
    fused = fuse_rows(neural, prior, 1.0)
    shares = ni.share_variants(neural, prior, fused)
    assert set(shares) == set(ni.SHARE_VARIANTS)
    np.testing.assert_array_equal(shares["prior_share"], source_shares(neural, prior, 1.0)["prior_share"])
    for name, kind in (("prior_share_js", "js"), ("prior_share_hellinger", "hellinger"),
                       ("prior_share_logodds", "logodds")):
        expected = prior_share_variants(fused, neural, prior, kind)
        np.testing.assert_allclose(shares[name][1:], expected[1:], rtol=0, atol=1e-15)
    for name in ni.SHARE_VARIANTS:
        assert np.isnan(shares[name][0]), name  # both sources flat: missing, never 0
    swapped = ni.share_variants(prior, neural, fused)
    np.testing.assert_allclose(shares["prior_share_reverse_kl"][1:] + swapped["prior_share_reverse_kl"][1:], 1.0,
                               atol=1e-12)
    assert ((shares["prior_share_reverse_kl"][1:] >= 0) & (shares["prior_share_reverse_kl"][1:] <= 1)).all()


# ---------------------------------------------------------------- flash-sequence bootstrap


def test_sequence_evidence_rebuilds_the_posterior_path():
    rng = np.random.default_rng(6)
    n_flashes = 40
    membership = (rng.random((n_flashes, 36)) < 1 / 6).astype(float)
    scores = rng.normal(size=n_flashes)
    use = rng.random(n_flashes) < 0.9
    sequence_index = np.repeat(np.arange(4), 10)
    evidence, counts = ni.sequence_evidence(scores, membership, use, sequence_index)
    assert evidence.shape == (4, 36) and counts.tolist() == [10, 10, 10, 10]
    rebuilt = ni.posterior_from_evidence(evidence.sum(axis=0)[None, :])[0]
    np.testing.assert_allclose(rebuilt, posterior_path(scores, membership, use)[-1], rtol=0, atol=1e-12)


def test_bin_temperature_uses_the_last_bin_beyond_the_fitted_range():
    by_bin = [1.0, 2.0, 3.0]
    assert ni.bin_temperature(by_bin, 18, 18) == 1.0
    assert ni.bin_temperature(by_bin, 19, 18) == 2.0
    assert ni.bin_temperature(by_bin, 54, 18) == 3.0
    assert ni.bin_temperature(by_bin, 500, 18) == 3.0


def test_sequence_bootstrap_rate_hand_cases():
    prior = np.full(36, 1.0 / 36)
    # Every sequence favours symbol 4: no resample can change the emission.
    evidence = np.zeros((3, 36))
    evidence[:, 4] = 5.0
    rate, identity = ni.sequence_bootstrap_rate(evidence, np.array([12, 12, 12]), prior, 4, [1.0, 1.5, 2.0],
                                                rng=np.random.default_rng(0), n_draws=100)
    assert rate == 0.0 and identity == 4
    # One sequence for symbol 4 (strong) and two for symbol 9 (weaker): the emission is 4, and only
    # resamples without the first sequence change it.
    evidence = np.zeros((3, 36))
    evidence[0, 4] = 10.0
    evidence[1:, 9] = 4.0
    rate, identity = ni.sequence_bootstrap_rate(evidence, np.array([12, 12, 12]), prior, 4, [1.0],
                                                rng=np.random.default_rng(0), n_draws=4000)
    assert identity == 4
    assert rate == pytest.approx((2.0 / 3.0) ** 3, abs=0.03)


# ---------------------------------------------------------------- refit check, Holm input and definitions


def _refit_inputs(n_participants: int = 12, per: int = 20, seed: int = 11):
    rng = np.random.default_rng(seed)
    n = n_participants * per
    groups = np.repeat([f"p{i}" for i in range(n_participants)], per)
    covariates = rng.normal(size=(n, 3))
    x = covariates[:, 0] + 0.5 * rng.normal(size=n)
    y = covariates[:, 1] - 0.3 * x + 0.5 * rng.normal(size=n)
    blocks = [np.flatnonzero(groups == name) for name in dict.fromkeys(groups)]
    return x, y, covariates, groups, blocks


def test_refit_check_keeps_copies_of_a_participant_in_one_fold(monkeypatch):
    """A bootstrap draw repeats participants; the refit check groups folds by the original participant, so every
    copy of a participant falls in one fold (train or test, never both), and the spy sees the original labels."""
    x, y, covariates, groups, blocks = _refit_inputs()
    # Participants 1 and 5 are drawn three and two times, 0 and 4 not at all.
    draws = np.array([[1, 1, 1, 2, 3, 5, 5, 6, 7, 7], [0, 2, 2, 3, 3, 4, 6, 6, 7, 1]])
    seen = []
    real = ni.GroupKFold

    class SpyGroupKFold(real):
        def split(self, X, y=None, groups=None):
            labels = np.asarray(groups)
            for train, test in super().split(X, y, groups):
                seen.append((labels, train.copy(), test.copy()))
                yield train, test

    monkeypatch.setattr(ni, "GroupKFold", SpyGroupKFold)
    values = ni._refit_chunk((x, y, covariates, groups, blocks, draws))
    assert len(values) == 2 and np.isfinite(values).all()
    assert len(seen) == 2 * 2 * ni.N_FOLDS  # two draws, residualisation of x and of y, five folds each
    for labels, train, test in seen:
        assert set(labels[train]).isdisjoint(set(labels[test]))  # no participant, copied or not, on both sides
        assert set(labels) <= set(groups)  # the original participant labels, not one label per copy
    # The drawn copies are all there: participant p1 appears three times in the first draw.
    first = seen[0][0]
    assert (first == "p1").sum() == 3 * 20 and (first == "p5").sum() == 2 * 20 and (first == "p0").sum() == 0


def test_relabelling_the_copies_would_split_a_participant_across_folds():
    """The negative control for the grouping test above: with one label per copy, copies of a participant land on both
    sides of a split, which is what the original-participant grouping prevents."""
    from sklearn.model_selection import GroupKFold

    x, y, covariates, groups, blocks = _refit_inputs()
    draw = np.array([1, 1, 1, 2, 3, 5, 5, 6, 7, 7])
    rows = np.concatenate([blocks[c] for c in draw])
    copy_labels = np.concatenate([np.full(len(blocks[c]), f"{groups[blocks[c][0]]}#{k}")
                                  for k, c in enumerate(draw)])
    original = groups[rows]
    leaks = sum(len(set(original[train]) & set(original[test]))
                for train, test in GroupKFold(n_splits=ni.N_FOLDS).split(rows, groups=copy_labels))
    assert leaks > 0  # relabelled copies leak a participant across train and test
    for train, test in GroupKFold(n_splits=ni.N_FOLDS).split(rows, groups=original):
        assert set(original[train]).isdisjoint(set(original[test]))


def test_refit_check_pools_every_replicate_from_every_worker():
    x, y, covariates, groups, blocks = _refit_inputs()
    rng = np.random.default_rng(2)
    permutations = [rng.permutation(len(blocks)) for _ in range(5)]
    draws = np.array([np.concatenate([p[:8], p[:4]]) for p in permutations])  # eight participants, four of them twice
    sequential = np.asarray(ni._refit_chunk((x, y, covariates, groups, blocks, draws)))
    fixed = np.linspace(-0.2, 0.2, 5)
    result = ni.refit_check(x, y, covariates, groups, draws, blocks, fixed, point=0.1, n_replicates=5, workers=2)
    assert result["n_replicates"] == 5
    assert result["refit_mean"] == pytest.approx(sequential.mean(), abs=1e-12)
    assert result["refit_sd"] == pytest.approx(sequential.std(ddof=1), abs=1e-12)
    assert result["refit_two_sided_p"] == ni.bootstrap_p(sequential)
    assert result["fixed_residual_sd_same_replicates"] == pytest.approx(fixed.std(ddof=1), abs=1e-15)


def test_holm_input_points_at_the_refit_p_and_changes_no_value():
    refit = {"n_replicates": 200, "refit_two_sided_p": 0.44, "refit_mean": 0.03}
    marked = ni.holm_input(refit)
    assert marked["p_two_sided"] == 0.44
    assert marked["path"] == "q1.refit_check.refit_two_sided_p"
    assert "not q1.two_sided_p" in marked["source"] and "200 replicates" in marked["source"]
    assert refit == {"n_replicates": 200, "refit_two_sided_p": 0.44, "refit_mean": 0.03}


def test_primary_analysis_marks_the_holm_input_on_q1_only(monkeypatch):
    """q1.holm_input is the refit p, not the fixed-model p beside it, and no other partial carries one."""
    rng = np.random.default_rng(5)
    n_participants, per = 10, 30
    n = n_participants * per
    data = pd.DataFrame({CLUSTER: np.repeat([f"p{i}" for i in range(n_participants)], per)})
    for name in ni.CONVENTIONAL + ni.SHARE_VARIANTS:
        data[name] = rng.normal(size=n)
    data["delta"] = 0.3 * data["fused_top_p"] + rng.normal(size=n)
    data["r_prior"], data["r_neural"] = rng.random(n), rng.random(n)
    real_bootstrap, real_refit = ni.bootstrap_statistics, ni.refit_check
    monkeypatch.setattr(ni, "N_BOOTSTRAP", 40)
    monkeypatch.setattr(ni, "bootstrap_statistics", lambda *a, **k: real_bootstrap(*a, n_replicates=40, **k))
    monkeypatch.setattr(ni, "refit_check", lambda *a, **k: real_refit(*a, n_replicates=4, workers=1, **k))
    blocks, _ = ni.primary_analysis(data)
    q1 = blocks["q1"]
    assert q1["holm_input"] == ni.holm_input(q1["refit_check"])
    assert q1["holm_input"]["p_two_sided"] == q1["refit_check"]["refit_two_sided_p"]
    assert all("holm_input" not in entry for entry in blocks["partial_conventional"].values())
    assert all("holm_input" not in entry for entry in blocks["divergence_variants"].values())


def test_definitions_state_intervention_strength_donor_noise_and_the_holm_input():
    delta = ni.DEFINITIONS["delta"]
    assert "not equally strong" in delta
    assert "about 94% of draws" in delta and "about 9-12%" in delta
    assert "about 97% of selections" in delta
    noise = ni.DEFINITIONS["donor_draw_noise"]
    assert "Monte Carlo" in noise and "0.008" in noise and "200 random donors" in noise
    holm = ni.DEFINITIONS["holm_input"]
    assert "q1.refit_check.refit_two_sided_p" in holm and "not q1.two_sided_p" in holm


# ---------------------------------------------------------------- the stored digest

STORED_DIGEST = Path(__file__).resolve().parents[1] / "results" / "digests" / "ncf_intervention_digest.json"


@pytest.mark.skipif(not STORED_DIGEST.exists(), reason="digest not yet written")
def test_stored_digest_marks_the_holm_input_and_the_strength_caveat_matches_its_rates():
    import json

    digest = json.loads(STORED_DIGEST.read_text())
    for decoder in ("swlda8", "logistic"):
        block = digest["by_decoder"][decoder]
        q1 = block["q1"]
        assert q1["holm_input"] == ni.holm_input(q1["refit_check"])
        assert q1["holm_input"]["p_two_sided"] == q1["refit_check"]["refit_two_sided_p"] != q1["two_sided_p"]
        rates = block["rates"]
        assert 0.935 <= rates["r_neural"]["mean_selection_weighted"] <= 0.945  # "about 94% of draws"
        assert 0.085 <= rates["r_prior"]["mean_selection_weighted"] <= 0.125  # "about 9-12%"
        assert round(block["delta"]["share_negative"], 2) == 0.97  # "about 97% of selections"
    assert digest["definitions"]["delta"] == ni.DEFINITIONS["delta"]
    assert digest["definitions"]["donor_draw_noise"] == ni.DEFINITIONS["donor_draw_noise"]
    assert digest["definitions"]["holm_input"] == ni.DEFINITIONS["holm_input"]
