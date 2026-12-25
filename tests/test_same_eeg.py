"""The learned readings with the forecast's EEG calibration, and the forecast's weights with the speller's."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT), str(PROJECT / "scripts"), str(PROJECT / "tests")]

import same_eeg as se  # noqa: E402
from authorship.changed_letters import SIX  # noqa: E402
from authorship.free_text import MEASURES  # noqa: E402
from test_audit_typed import K, WEIGHTS, small  # noqa: E402,F401

DIGESTS = PROJECT / "results" / "digests"
FULL, ALL_LETTERS = 1, 3  # the second weight is 1, the fourth set holds every letter


def test_with_the_speller_s_own_eeg_the_measures_are_those_of_the_main_analysis(small):  # noqa: F811
    neural, cells, _, language, found = small
    ours = se.measures(neural, neural, cells, language, {"made_up": 1.4}, WEIGHTS[FULL])
    assert ours.shape == (2, 3, len(SIX))
    for i, k in enumerate(SIX):
        assert np.allclose(ours[..., i], found["rates"][:, FULL, ALL_LETTERS, :, MEASURES.index(k)], atol=1e-9), k


def test_another_eeg_changes_what_is_read_and_not_what_is_typed(small):  # noqa: F811
    neural, cells, _, language, found = small
    flatter = 0.7 * neural + 0.3 / K
    own, other = (se.measures(neural, q, cells, language, {"made_up": 1.4}, 1.0) for q in (neural, flatter))
    of = {k: i for i, k in enumerate(SIX)}
    for k in ("changed", "prior_entropy"):  # the speller acts on its own posteriors
        assert np.array_equal(own[..., of[k]], other[..., of[k]])
    assert np.allclose(other[..., of["neural_top"]], 0.7 * own[..., of["neural_top"]] + 0.3 / K)
    assert (other[..., of["neural_entropy"]] > own[..., of["neural_entropy"]]).all() and (other[..., of["fused_entropy"]] > own[..., of["fused_entropy"]]).all()


def test_measures_of_one_letter_by_hand():
    q, p = np.array([[0.7, 0.2, 0.1]]), np.array([[0.5, 0.25, 0.25]])
    of = se.under(q, np.log2(p))
    f = q * p / (q * p).sum()
    assert of["neural_top"] == pytest.approx(0.7) and of["shared_bits"] == pytest.approx(np.log2(3 * (q * p).sum()))
    assert of["neural_entropy"] == pytest.approx(-(q * np.log2(q)).sum()) and of["fused_entropy"] == pytest.approx(-(f * np.log2(f)).sum())


def test_loss_and_gain_are_read_at_the_weight_that_the_forecast_allows():
    """Two spellers, two participants: letters lost grow with the weight; the forecast of the first says so, that of the second sees no loss."""
    weights = se.WEIGHTS
    rates = np.zeros((2, len(weights), 2, 2, len(MEASURES)))
    grow = np.linspace(0, 1, len(weights))
    for name, x in (("harm", 0.10 * grow), ("correct", 0.5 + 0.05 * grow), ("neural_correct", 0.5 + 0 * grow), ("prior_bits", grow), ("neural_bits", 2 - grow), ("neural_top", 0.5 + 0 * grow),
                    ("changed", 0.2 * grow), ("fused_entropy", 2 - grow), ("letters", 1 + 0 * grow)):
        rates[..., MEASURES.index(name)] = x[None, :, None, None]
    told = np.zeros((2, len(weights), 2))
    told[0, :, 1] = 0.10 * grow
    lost, gained = se.read_at([(rates, told, None, weights, (0, 1), {})])
    assert lost.shape == gained.shape == (2, 3)
    assert np.allclose(lost[0], (0.01, 0.02, 0.03), atol=2e-3) and np.allclose(gained[0], (0.005, 0.01, 0.015), atol=1e-3)
    assert np.allclose(lost[1], 0.10) and np.allclose(gained[1], 0.05)


@pytest.fixture(scope="module")
def digest():
    path = DIGESTS / "same_eeg_digest.json"
    if not path.exists():
        pytest.skip("the digest is not there")
    return json.loads(path.read_text())


def test_with_the_finer_eeg_the_rule_is_that_of_the_weight_analysis(digest):
    stored = json.loads((DIGESTS / "audit_weight_digest.json").read_text())["settings"]
    assert set(digest["settings"]) == {"first_cohort", "unseen_models", *(f"{t}|{how}" for t in ("names", "random", "digits") for how in ("own_letters", "weight_kept"))}
    for s, of in digest["settings"].items():
        for what in ("gain", "loss"):
            for aim in ("1%", "2%", "3%"):
                assert of["finer"][what][aim]["estimate"] == pytest.approx(stored[s]["audit"][what][aim]["estimate"], abs=1e-6), (s, what, aim)
                assert of["speller_eeg"][what][aim]["ci_low"] <= of["speller_eeg"][what][aim]["estimate"] <= of["speller_eeg"][what][aim]["ci_high"]
                assert of["minus_finer"][what][aim]["estimate"] == pytest.approx(of["speller_eeg"][what][aim]["estimate"] - of["finer"][what][aim]["estimate"])
