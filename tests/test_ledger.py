"""The three lines of the information ledger: exact identities, their meaning under calibration, and the running certificate."""
import numpy as np
import pytest

from authorship.information_share import fuse
from authorship.ledger import ablation, entropy_forms, hedged, ledger, letters_to_certify


def rows(rng, n, sharpness=1.0, symbols=36):
    x = np.exp(sharpness * rng.normal(size=(n, symbols)))
    return x / x.sum(1, keepdims=True)


@pytest.fixture
def pair():
    rng = np.random.default_rng(1)
    return rows(rng, 500, 3.0), rows(rng, 500, 1.5)


def test_identity_holds_for_every_letter(pair):
    lines = ledger(*pair)
    f = fuse(*pair)
    assert np.allclose(lines["total"], np.log2(36) + (f * np.log2(f)).sum(1), atol=1e-9)
    assert np.allclose(lines["total"], lines["unique_neural"] + lines["unique_model"] + lines["shared"], atol=1e-9)


def test_each_target_splits_the_same_way(pair):
    q, p = pair
    for target in (0, 17, 35):
        t = np.full(len(q), target)
        lines = ablation(q, p, t)
        gained = np.log2(36 * fuse(q, p)[:, target])
        assert np.allclose(lines["unique_neural"] + lines["unique_model"] + ledger(q, p)["shared"], gained, atol=1e-9)


def test_removing_a_source_costs_its_unique_line(pair):
    q, p = pair
    t = np.arange(len(q)) % 36
    at = np.arange(len(q)), t
    lines = ablation(q, p, t)
    assert np.allclose(lines["unique_neural"], np.log2(fuse(q, p)[at] / p[at]))
    assert np.allclose(lines["unique_model"], np.log2(fuse(q, p)[at] / q[at]))


def test_entropy_forms_add_up_to_the_same_total(pair):
    forms = entropy_forms(*pair)
    assert np.allclose(forms["unique_neural"] + forms["unique_model"] + forms["shared"], ledger(*pair)["total"], atol=1e-9)


def test_divergence_form_is_the_ablation_in_expectation(pair):
    q, p = (np.repeat(x, 400, 0) for x in pair)
    f = fuse(q, p)
    chance = np.random.default_rng(2).random((len(f), 1))
    drawn = (f.cumsum(1) > chance).argmax(1)  # targets drawn from the fused posterior: calibrated by construction
    lines, measured = ledger(q, p), ablation(q, p, drawn)
    for line in ("unique_neural", "unique_model"):
        assert lines[line].mean() == pytest.approx(measured[line].mean(), abs=0.02)


def test_shared_bits_average_at_most_zero_when_the_evidence_ignores_the_context():
    rng = np.random.default_rng(3)
    n = 200_000
    q, p = rows(rng, n, 2.0), rows(rng, n, 1.5)  # every symbol alike in q, drawn apart from p
    shared = ledger(q, p)["shared"]
    ratio = 2.0 ** shared
    assert ratio.mean() == pytest.approx(1.0, abs=4 * ratio.std() / np.sqrt(n))
    assert shared.mean() < 0


def test_letters_to_certify_counts_from_one_and_returns_zero_when_never_reached():
    shared = np.array([[5.0, 0.0, 0.0], [2.0, 2.0, 1.0], [1.0, 1.0, 1.0], [-3.0, 8.0, -9.0]])
    assert letters_to_certify(shared, alpha=0.05).tolist() == [1, 3, 0, 2]  # log2(20) = 4.32


def test_certificate_is_rarely_given_without_information():
    rng = np.random.default_rng(4)
    streams, letters = 3000, 100
    q, p = (rows(rng, streams * letters, s).reshape(streams, letters, 36) for s in (2.0, 1.5))
    given = letters_to_certify(ledger(q, p)["shared"], alpha=0.05) > 0
    assert given.mean() <= 0.05 + 3 * np.sqrt(0.05 * 0.95 / streams)


def test_hedged_bits_are_the_shared_bits_of_a_model_mixed_with_a_flat_one(pair):
    q, p = pair
    assert np.allclose(hedged(ledger(q, p)["shared"], 0.5), ledger(q, 0.5 * p + 0.5 / 36)["shared"])


def test_a_contradiction_costs_at_most_one_bit_when_half_is_staked():
    assert hedged(np.array([-40.0, 0.0]), 0.5) == pytest.approx([-1.0, 0.0])
