"""Tests for the tempered source shares: NCF against the tempered neural reference, its properties, the two
absolute terms and the path identity that interprets them."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from authorship import measures  # noqa: E402
from authorship.attribution import attribution_row, fuse  # noqa: E402
from authorship.source_shares import (  # noqa: E402
    CONVENTIONAL_SUMMARIES,
    SHARE_KEYS,
    conventional_summaries,
    path_integral_divergence,
    source_shares,
    tempered_reference,
)

N = 36
BETAS = (0.25, 0.5, 1.0, 2.0, 4.0)
LN2 = np.log(2.0)


def _rows(seed: int, size: int = 20, alpha: float = 0.5) -> np.ndarray:
    return np.random.default_rng(seed).dirichlet(np.full(N, alpha), size=size)


def _normalized(weights) -> np.ndarray:
    array = np.asarray(weights, dtype=float)
    return array / array.sum()


def test_keys_are_the_documented_interface():
    shares = source_shares(_rows(0), _rows(1))
    assert SHARE_KEYS == ("fused", "reference", "ncf", "prior_share", "d_fused_prior_bits",
                          "d_fused_reference_bits")
    assert set(shares) == set(SHARE_KEYS)
    for key in ("ncf", "prior_share", "d_fused_prior_bits", "d_fused_reference_bits"):
        assert shares[key].shape == (20,)
    assert shares["fused"].shape == shares["reference"].shape == (20, N)


def test_matches_attribution_row_at_beta_one():
    neural, prior = _rows(0), _rows(1)
    shares = source_shares(neural, prior)
    for row in range(len(neural)):
        expected = attribution_row(neural[row], prior[row], fuse(neural[row], prior[row]), 0)
        assert abs(shares["ncf"][row] - expected["ncf"]) <= 1e-12
        assert abs(shares["d_fused_prior_bits"][row] - expected["neural_displacement_bits"]) <= 1e-12
        assert abs(shares["d_fused_reference_bits"][row] - expected["prior_displacement_bits"]) <= 1e-12
    # Bit-identical to the vectorized primitives every earlier digest used.
    np.testing.assert_array_equal(shares["fused"], measures.fuse_rows(neural, prior, 1.0))
    np.testing.assert_array_equal(shares["prior_share"],
                                  measures.prior_share_variants(shares["fused"], neural, prior, "kl"))
    np.testing.assert_array_equal(shares["prior_share"], 1.0 - shares["ncf"])


def test_tempered_share_equals_the_measurement_primitive():
    import ncf_measurement as nm

    neural, prior = _rows(2), _rows(3)
    for beta in BETAS:
        shares = source_shares(neural, prior, beta)
        np.testing.assert_array_equal(shares["fused"], measures.fuse_rows(neural, prior, beta))
        np.testing.assert_array_equal(shares["prior_share"],
                                      nm.prior_share_tempered(shares["fused"], neural, prior, beta))


def test_tempered_reference():
    neural = _rows(4)
    assert tempered_reference(neural, 1.0) is neural
    expected = neural ** 2 / (neural ** 2).sum(axis=1, keepdims=True)
    np.testing.assert_allclose(tempered_reference(neural, 2.0), expected, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(tempered_reference(neural, 0.5).sum(axis=1), 1.0, rtol=0, atol=1e-12)
    shares = source_shares(neural, _rows(5), 2.0)
    np.testing.assert_allclose(shares["reference"], expected, rtol=1e-12, atol=1e-15)


def test_uniform_prior_gives_ncf_one():
    neural = _rows(6)
    uniform = np.full((len(neural), N), 1.0 / N)
    for beta in BETAS:
        shares = source_shares(neural, uniform, beta)
        assert np.isfinite(shares["ncf"]).all()
        assert np.max(np.abs(shares["prior_share"])) <= 1e-12, beta
        assert np.min(shares["ncf"]) >= 1.0 - 1e-12, beta


def test_uniform_prior_residue_comes_from_the_floored_reference_not_being_renormalised():
    """At beta = 1 the reference is the caller's row floored at 1e-12 but not renormalised, while the fused posterior
    is renormalised, so D(f || q) = -log2(sum of the floored row), not 0, and the prior share is that over
    D(f || p) + D(f || q): of order 1e-12 for each entry the floor lifts. A row with no entry below the floor leaves
    rounding noise only, and at beta != 1 the reference is renormalised and the prior share is exactly 0."""
    neural = _rows(21, size=4)
    neural[0, 0] = 1e-14  # the floor binds on this row only, on one entry
    neural[0] /= neural[0].sum()
    uniform = np.full((len(neural), N), 1.0 / N)
    shares = source_shares(neural, uniform, 1.0)
    floored = np.maximum(neural, 1e-12)
    expected = -np.log2(floored.sum(axis=1))
    np.testing.assert_allclose(shares["d_fused_reference_bits"], expected, rtol=0, atol=1e-15)
    assert expected[0] < 0 and abs(expected[0]) > 1e-13  # the residue is the floor's mass, and it is not zero
    total = shares["d_fused_prior_bits"] + shares["d_fused_reference_bits"]
    np.testing.assert_allclose(shares["prior_share"], expected / total, rtol=1e-9, atol=1e-15)
    assert 1e-13 < abs(shares["prior_share"][0]) < 1e-11  # of order 1e-12 per lifted entry, over D(f || p) in bits
    assert np.max(np.abs(shares["prior_share"][1:])) <= 1e-14  # no entry below the floor: rounding noise only
    for beta in (0.5, 2.0):
        assert np.max(np.abs(source_shares(neural, uniform, beta)["prior_share"])) == 0.0
    # More entries below the floor, more mass lifted, a larger residue (still the same cause).
    lifted = _rows(21, size=1)
    lifted[0, :3] = 1e-14
    lifted[0] /= lifted[0].sum()
    assert abs(source_shares(lifted, uniform[:1], 1.0)["prior_share"][0]) > abs(shares["prior_share"][0])


def test_reference_at_beta_one_is_the_callers_array_not_a_copy():
    """Documented in tempered_reference and source_shares: at beta = 1 the reference shares memory with the input."""
    neural, prior = _rows(22, size=3), _rows(23, size=3)
    assert tempered_reference(neural, 1.0) is neural
    reference = source_shares(neural, prior, 1.0)["reference"]
    assert np.shares_memory(reference, neural)
    np.testing.assert_array_equal(reference, neural)
    # At any other exponent the reference is a new array.
    assert not np.shares_memory(source_shares(neural, prior, 0.5)["reference"], neural)
    assert not np.shares_memory(tempered_reference(neural, 2.0), neural)
    assert "not a copy" in source_shares.__doc__ and "not a copy" in tempered_reference.__doc__


def test_uniform_neural_gives_ncf_zero():
    prior = _rows(7)
    uniform = np.full((len(prior), N), 1.0 / N)
    for beta in BETAS:
        shares = source_shares(uniform, prior, beta)
        assert np.isfinite(shares["ncf"]).all()
        assert np.max(np.abs(shares["ncf"])) <= 1e-12, beta


def test_identical_sources_give_half():
    # Concentration 5 keeps p^(1/beta) above the 1e-12 floor down to beta = 0.25 while staying informative.
    prior = _rows(8, alpha=5.0)
    for beta in BETAS:
        # The neural term whose tempered reference is the prior itself.
        neural = prior ** (1.0 / beta)
        neural /= neural.sum(axis=1, keepdims=True)
        shares = source_shares(neural, prior, beta)
        np.testing.assert_allclose(shares["reference"], prior, rtol=1e-10, atol=1e-15)
        assert (shares["d_fused_prior_bits"] > 1e-3).all()
        assert np.max(np.abs(shares["ncf"] - 0.5)) <= 1e-12, beta


def test_swap_gives_complement():
    neural, prior = _rows(9), _rows(10)
    shares = source_shares(neural, prior, 1.0)
    swapped = source_shares(prior, neural, 1.0)
    assert np.max(np.abs(shares["ncf"] + swapped["ncf"] - 1.0)) <= 1e-12
    np.testing.assert_allclose(shares["d_fused_prior_bits"], swapped["d_fused_reference_bits"], rtol=0, atol=1e-12)
    np.testing.assert_allclose(shares["d_fused_reference_bits"], swapped["d_fused_prior_bits"], rtol=0, atol=1e-12)


def test_ncf_undefined_when_both_terms_flat():
    uniform = np.full((1, N), 1.0 / N)
    for beta in BETAS:
        shares = source_shares(uniform, uniform, beta)
        assert np.isnan(shares["ncf"][0]) and np.isnan(shares["prior_share"][0]), beta
        assert abs(shares["d_fused_prior_bits"][0]) <= 1e-12
        assert abs(shares["d_fused_reference_bits"][0]) <= 1e-12
    # One flat selection among informative ones: only that row is missing, never 0 or 1.
    neural, prior = _rows(11, size=5), _rows(12, size=5)
    neural[2] = prior[2] = 1.0 / N
    shares = source_shares(neural, prior)
    assert np.isnan(shares["ncf"]).tolist() == [False, False, True, False, False]
    assert np.isnan(shares["prior_share"]).tolist() == [False, False, True, False, False]


def test_path_identity():
    rng = np.random.default_rng(13)
    for beta in (0.5, 1.0, 2.0):
        neural = rng.dirichlet(np.full(N, 0.5))
        prior = rng.dirichlet(np.full(N, 0.5))
        shares = source_shares(neural, prior, beta)
        reference = shares["reference"][0]
        # D(f || q) is the t-weighted variance of ln p along f_t ~ q p^t; D(f || p) the same with roles swapped.
        assert abs(path_integral_divergence(reference, prior) - shares["d_fused_reference_bits"][0] * LN2) <= 1e-10
        assert abs(path_integral_divergence(prior, reference) - shares["d_fused_prior_bits"][0] * LN2) <= 1e-10


def test_path_integral_is_zero_for_a_flat_source():
    reference = _normalized([5, 3, 1, 1])
    assert path_integral_divergence(reference, np.full(4, 0.25)) == pytest.approx(0.0, abs=1e-15)


COUNTEREXAMPLE_NEURAL = (32, 1, 4, 8, 16)
COUNTEREXAMPLE_PRIOR_A = (32, 16, 1, 4, 8)
COUNTEREXAMPLE_PRIOR_B = (32, 4, 8, 16, 1)


def test_counterexample_values():
    neural = _normalized(COUNTEREXAMPLE_NEURAL)
    summaries, shares = {}, {}
    for name, weights in (("A", COUNTEREXAMPLE_PRIOR_A), ("B", COUNTEREXAMPLE_PRIOR_B)):
        prior = _normalized(weights)
        shares[name] = source_shares(neural, prior)
        summaries[name] = conventional_summaries(neural, prior, shares[name]["fused"]).iloc[0]
    for name in ("A", "B"):
        row = summaries[name]
        assert row["neural_top_p"] == pytest.approx(0.5246, abs=1e-4)
        assert row["fused_top_p"] == pytest.approx(0.8505, abs=1e-4)
        assert row["fused_entropy_bits"] == pytest.approx(0.792, abs=1e-3)
        assert row["fused_margin"] == pytest.approx(0.744, abs=1e-3)
        assert row["disagreement"] == 0
    # Every conventional summary is the same for A and B.
    for column in CONVENTIONAL_SUMMARIES:
        assert summaries["A"][column] == pytest.approx(summaries["B"][column], abs=1e-12), column
    assert shares["A"]["ncf"][0] == pytest.approx(0.5517, abs=1e-4)
    assert shares["B"]["ncf"][0] == pytest.approx(0.4483, abs=1e-4)


def test_conventional_summaries_match_signal_table():
    import ncf_measurement as nm

    neural, prior = _rows(14), _rows(15)
    fused = measures.fuse_rows(neural, prior, 1.0)
    table = conventional_summaries(neural, prior, fused)
    assert list(table.columns) == list(CONVENTIONAL_SUMMARIES)
    expected = measures.signal_table(neural, prior, fused).join(nm.fused_signals(fused))
    for column in CONVENTIONAL_SUMMARIES:
        np.testing.assert_array_equal(table[column].to_numpy(), expected[column].to_numpy(), err_msg=column)
    assert "prior_share" not in CONVENTIONAL_SUMMARIES


def test_rejects_rows_that_are_not_distributions():
    neural = _rows(16, size=2)
    with pytest.raises(ValueError):
        source_shares(neural, neural[:, :35] / neural[:, :35].sum(axis=1, keepdims=True))
    bad = neural.copy()
    bad[0, 0] += 0.1
    with pytest.raises(ValueError):
        source_shares(bad, neural)
    with pytest.raises(ValueError):
        source_shares(neural, neural, beta=0.0)


def test_a_measure_is_turned_into_the_share_by_a_map_from_the_other_half():
    import information_account as account

    rng = np.random.default_rng(0)

    def half(seed):
        own = np.random.default_rng(seed)
        neural, prior = rng.uniform(1, 3, 40), rng.uniform(0.05, 1, 40)              # 40 spellers, 8 participants
        values = own.uniform(0.2, 1.0, (40, 8, len(account.COLUMNS)))
        for name, level in (("neural_bits", neural), ("neural_true", neural), ("prior_bits", prior), ("prior_true", prior)):
            values[:, :, account.COLUMNS.index(name)] = level[:, None]
        values[:, :, account.COLUMNS.index("changed")] = (prior / (prior + neural))[:, None] ** 2   # orders the spellers as the share does
        return {"values": values, "names": [(f"decoder {i % 2}", i % 4, f"model {i % 5}") for i in range(40)]}

    out = account.turned_into_the_share(half(1), half(2), replicates=20)
    m = out["measures"]
    assert m["read_directly"]["mean_error"] < 1e-12 and "error_minus_direct" not in m["read_directly"]
    assert set(m) == {"read_directly", "measured_in_the_other_half", *account.MEASURES}
    assert m["measured_in_the_other_half"]["error_minus_direct"]["ci_low"] > 0                      # the two halves hold other spellers here
    assert m["disagreement"]["mean_error"] < 0.02 < m["posterior_entropy"]["mean_error"]          # a map can fix the first, not the second
    e = m["posterior_entropy"]["error_minus_direct"]
    assert e["ci_low"] > 0 and e["estimate"] == pytest.approx(m["posterior_entropy"]["mean_error"])
    assert 0 < out["three_named_measures"] < m["posterior_entropy"]["mean_error"]
    assert set(out["together"]) == set(account.TOGETHER) and set(out["variants"]) == set(account.VARIANTS)


def test_one_participant_is_read_from_their_own_letters_and_not_from_the_groups_value():
    """People differ: the share read from each one's letters is exact here, the other half's measured share misses by their spread."""
    import information_account as account

    rng, column = np.random.default_rng(7), account.COLUMNS.index

    def half():
        prior = np.linspace(0.1, 0.9, 6) * np.ones((5, 1))                                           # 5 spellers, 6 participants
        values = rng.uniform(0.2, 1.0, (5, 6, len(account.COLUMNS)))
        for name in ("prior_bits", "prior_true", *(f"first_{n}_prior_bits" for n in account.FEW[1:])):
            values[:, :, column(name)] = prior
        for name in ("neural_bits", "neural_true", *(f"first_{n}_neural_bits" for n in account.FEW[1:])):
            values[:, :, column(name)] = 1 - prior
        values[:, :, column("first_10_prior_bits")], values[:, :, column("first_10_neural_bits")] = prior + 0.1, 0.9 - prior
        drawn = np.stack([np.stack([1 - prior, prior], 1)] * account.NOISE, 1)                       # targets that agree with the reading
        drawn[:, 0] = np.stack([1 - prior - 0.05, prior + 0.05], 1)                                  # and one set that differs by 5 points
        names = [("swlda8", max(account.AMOUNTS), account.PRIMARY_PRIOR), *((f"d{i}", 1, "m") for i in range(4))]
        return {"values": values, "names": names, "drawn": drawn}

    out = account.one_participant(half(), half(), 200)
    m = out["measures"]
    assert out["participants"] == 6 and out["expected_from_chance"] == pytest.approx(0.05 / account.NOISE)
    assert m["read_directly"]["mean_error"]["estimate"] < 1e-12 and m["first_40_letters"]["mean_error"]["estimate"] < 1e-12
    assert m["first_10_letters"]["mean_error"]["estimate"] == pytest.approx(0.1)
    spread = np.abs(np.linspace(0.1, 0.9, 6) - 0.5).mean()
    assert m["measured_in_the_other_half"]["mean_error"]["estimate"] == pytest.approx(spread)
    assert m["measured_in_the_other_half"]["error_minus_direct"]["ci_low"] > 0
    assert set(m) == {"read_directly", "first_10_letters", "first_20_letters", "first_40_letters", "measured_in_the_other_half", *account.NAMED, *account.TOGETHER}
    assert out["main_speller"]["measured_share_range"] == pytest.approx([0.1, 0.9])


def test_the_share_measured_with_the_target_is_an_ablation_in_log_loss():
    """Bits supplied by a source, averaged over selections, are the fall in log loss on the target when that source is
    added to the other, so the reference share is the one that an ablation with known targets gives."""
    from authorship.information_share import bits_supplied, fuse as product, summed_share

    neural, prior = _rows(1, 200, 0.3), _rows(2, 200, 0.6)
    fused = product(neural, prior)
    targets = np.array([np.random.default_rng(i).choice(N, p=row) for i, row in enumerate(fused)])

    def log_loss(rows):
        return -np.log2(rows[np.arange(200), targets]).mean()
    adding_the_eeg, adding_the_model = log_loss(prior) - log_loss(fused), log_loss(neural) - log_loss(fused)
    by_eeg, by_model = (part.mean() for part in bits_supplied(fused, neural, prior, targets))
    assert (by_eeg, by_model) == pytest.approx((adding_the_eeg, adding_the_model))
    assert summed_share(by_model, by_eeg) == pytest.approx(adding_the_model / (adding_the_model + adding_the_eeg))


def test_measures_together_recover_a_relation_that_holds_in_both_halves():
    """Each measure and its square, fitted in one half and read in the other."""
    import information_account as account

    rng = np.random.default_rng(3)
    a, b = rng.uniform(0, 5, (200, 2)), rng.uniform(1, 4, (50, 2))

    def truth(x):
        return 2.0 + 0.5 * x[:, 0] - 0.1 * x[:, 0] ** 2 + 0.3 * x[:, 1] ** 2
    np.testing.assert_allclose(account.squares(a, truth(a), b), truth(b), atol=1e-9)


def test_a_setting_that_was_left_out_is_read_from_the_others_only():
    """One language model follows another relation: only a fit without it leaves the others exact."""
    import information_account as account

    names = [(decoder, amount, model) for decoder in ("d1", "d2") for amount in (1, 2) for model in ("m1", "m2", "m3") for _ in range(10)]
    odd = np.array([n[2] == "m3" for n in names])
    rng = np.random.default_rng(4)
    m = {"neural_top": rng.uniform(0.2, 1.0, len(names)), "fused_entropy": rng.uniform(0.0, 4.0, len(names)), "changed": rng.uniform(0.0, 0.5, len(names))}
    share = 0.3 * m["neural_top"] + 0.1 * m["fused_entropy"] + np.where(odd, 0.2, 0.0)
    left = account.not_fitted_on(m, share, m, share, names, account.NAMED)["language_model"]
    np.testing.assert_allclose(left["largest_mean_error_of_one"], 0.2, atol=1e-9)


def test_correct_prefixes_follow_each_message():
    import information_account as account
    from authorship.grid import symbol_index
    from authorship.message_cells import Cells

    text = "CATON"
    cells = Cells(np.array(["p"] * 5), np.array([symbol_index(c) for c in text]), [np.array([0, 1, 2]), np.array([3, 4])], np.arange(5), np.zeros(5, int))
    assert account.correct_prefixes(cells).tolist() == ["", "C", "CA", "", "O"]


def test_maps_from_one_cohort_are_read_unchanged_in_another():
    """Where the measures relate to the share as they did in the first cohort, the maps read it; NCF needs none."""
    import information_account as account

    rng = np.random.default_rng(5)

    def cohort(spellers, people, columns, shift=0.0):
        x = rng.uniform(0.2, 0.9, spellers)
        m = {"neural_top": x, "fused_entropy": 4 * (1 - x) ** 2, "changed": 0.2 * (1 - x), "neural_true": np.ones(spellers), "neural_bits": np.ones(spellers)}
        share = 0.5 * (1 - x) + shift
        m["prior_true"] = m["prior_bits"] = share / (1 - share)
        m["neural_entropy"], m["prior_entropy"] = m["fused_entropy"] + m["prior_bits"], m["fused_entropy"] + 1.0
        values = np.ones((spellers, people, len(columns)))
        for k, v in m.items():
            values[:, :, columns.index(k)] = v[:, None]
        return {"values": values, "letters": 1}
    read = {h: cohort(60, 6, account.COLUMNS) for h in "AB"}
    read["B"]["values"][:] = read["A"]["values"]
    out = account.carried_to_other_cohorts(read, {"same": cohort(15, 4, account.BASE), "moved": cohort(15, 4, account.BASE, 0.1)}, 20)
    for name, expected in (("same", 0.0), ("moved", 0.1)):
        m = out[name]["measures"]
        assert m["read_directly"]["mean_error"] < 1e-12
        assert m["three_named_measures"]["mean_error"] == pytest.approx(expected, abs=1e-3)
        assert m["neural_confidence"]["mean_error"] == pytest.approx(expected, abs=0.02)
