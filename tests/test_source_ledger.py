"""Agreement of the ledger with ablation, the self-check of calibration, and spellers of equal accuracy."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "scripts"))

from source_ledger import (COLUMNS, NEURAL_ONLY, accuracy_bands, agreement, cut_between, equal_accuracy, lines_of, read_cut, self_check_gaps)  # noqa: E402

RNG = np.random.default_rng(5)


def posteriors(n, sharpness):
    x = np.exp(sharpness * RNG.normal(size=(n, 36)))
    return x / x.sum(1, keepdims=True)


def test_agreement_reports_bias_and_limits():
    found = agreement(np.array([1.1, 2.3]), np.array([1.0, 2.0]))
    assert found["bias"] == pytest.approx(0.2)
    assert found["sd"] == pytest.approx(np.std([0.1, 0.3], ddof=1))
    assert found["limits"] == pytest.approx([0.2 - 1.96 * found["sd"], 0.2 + 1.96 * found["sd"]])
    assert found["largest"] == pytest.approx(0.3)
    assert found["mean_absolute"] == pytest.approx(0.2)


def calibrated(n=60_000):
    """A neural posterior and a prior that state the right chances: targets from the prior, evidence given the target."""
    prior = posteriors(n, 1.5)
    target = (prior.cumsum(1) > RNG.random((n, 1))).argmax(1)
    scores = RNG.normal(size=(n, 36))
    d = 2.5
    scores[np.arange(n), target] += d
    evidence = d * scores
    neural = np.exp(evidence - evidence.max(1, keepdims=True))
    return neural / neural.sum(1, keepdims=True), prior, target, evidence


def gaps_of(neural, prior, target):
    return self_check_gaps(dict(zip(COLUMNS, lines_of(neural, prior, target).mean(1))))


def test_gap_is_near_zero_for_sources_that_state_the_right_chances():
    neural, prior, target, _ = calibrated()
    # a flat start for the symbols makes the neural posterior calibrated only for flat targets: rebuild with flat targets
    flat = np.full_like(prior, 1 / 36)
    t = RNG.integers(0, 36, len(flat))
    scores = RNG.normal(size=flat.shape)
    scores[np.arange(len(t)), t] += 2.5
    e = 2.5 * scores
    q = np.exp(e - e.max(1, keepdims=True))
    q /= q.sum(1, keepdims=True)
    assert abs(gaps_of(q, flat, t)["unique_model"]) < 0.01
    assert abs(gaps_of(neural, prior, target)["unique_neural"]) < 0.05


def test_gap_grows_with_an_overconfident_neural_posterior():
    _, prior, target, evidence = calibrated()

    def at(scale):
        q = np.exp(scale * (evidence - evidence.max(1, keepdims=True)))
        return gaps_of(q / q.sum(1, keepdims=True), prior, target)["unique_model"]
    assert at(3.0) > at(1.5) > at(1.0)


def test_cut_learned_in_one_split_is_read_in_the_other():
    gap, error = np.array([0.0, 0.1, 0.4, 0.5]), np.array([0.01, 0.015, 0.06, 0.09])
    cut = cut_between(gap, error, low=0.02, high=0.05)
    assert 0.1 < cut < 0.4
    found = read_cut(np.array([0.05, 0.45, 0.45, 0.2, 0.3]), np.array([0.0, 0.10, 0.01, 0.06, 0.03]), cut, low=0.02, high=0.05)
    assert found == {"small_errors": 2, "small_errors_below": 1, "large_errors": 2, "large_errors_above": 1}


def test_band_never_mixes_spellers_more_than_one_point_apart():
    accuracy = np.array([0.80, 0.805, 0.8101, 0.90])
    share = np.array([0.1, 0.5, 0.9, 0.3])
    bands = accuracy_bands(accuracy, share, width=0.01)
    assert max(b["accuracy"][1] - b["accuracy"][0] for b in bands) <= 0.01
    assert max(b["range"] for b in bands) == pytest.approx(0.4)  # 0.80 with 0.805 or 0.805 with 0.8101, never 0.80 with 0.8101


def test_equal_accuracy_is_also_read_without_ngram_models():
    """Ten neural and ten n-gram spellers of one accuracy: the n-gram ones differ by 0.6, the neural ones by 0.1."""
    n = 10
    fraction = np.concatenate([np.linspace(0.1, 0.2, n), np.linspace(0.3, 0.9, n)])
    names = [("swlda8", 99, "Qwen/Qwen2.5-32B")] * n + [("swlda8", 99, "ngram5_kn")] * n
    part = {"prior_true": fraction, "neural_true": 1 - fraction, "prior_bits": fraction, "neural_bits": 1 - fraction, "correct": np.full(2 * n, 0.8),
            "neural_correct": np.full(2 * n, 0.7), "overturned": fraction / 10, "fused_entropy": np.ones(2 * n)}
    found = equal_accuracy(part, names)
    assert found["with_target"]["widest_range"] == pytest.approx(0.8) and found["with_target"][NEURAL_ONLY]["widest_range"] == pytest.approx(0.1)
    assert found["with_target"][NEURAL_ONLY]["bands_wider_than_20_points"] == 0


def test_examples_compare_both_contexts_on_the_same_letters():
    digest = PROJECT / "results" / "digests" / "source_ledger_digest.json"
    if not digest.exists():
        pytest.skip("not run yet")
    for e in json.loads(digest.read_text())["examples"].values():
        assert e["same_letters"]["letters"] == e["another_trials_context"]["letters"] < e["recorded_context"]["letters"]
        assert {"unique_neural", "unique_model"} == set(e["recorded_context"]["single_participants"])


def test_base_condition_is_that_of_the_stored_account():
    digests = PROJECT / "results" / "digests"
    if not (digests / "source_ledger_digest.json").exists():
        pytest.skip("not run yet")
    found = json.loads((digests / "source_ledger_digest.json").read_text())
    stored = json.loads((digests / "information_account_digest.json").read_text())
    for half in "AB":
        assert found["self_check"]["conditions"]["held_out"][half]["mean_error"] == pytest.approx(stored["share"][half]["mean_error"]["kl"], abs=1e-6)
        for ours, theirs in (("other_half", "other_half"), ("one_temperature", "one_temperature"), ("none", "none")):
            assert found["self_check"]["conditions"][ours][half]["mean_error"] == pytest.approx(
                stored["share"][half]["variants"][theirs]["mean_error"], abs=1e-6)


def test_flags_of_every_condition_add_up_to_the_totals():
    """The check without targets is read condition by condition, so that a condition it misses can be seen."""
    found = json.loads((PROJECT / "results" / "digests" / "source_ledger_digest.json").read_text())["self_check"]
    for way, half in (("A_to_B", "B"), ("B_to_A", "A")):
        total = found["cut"]["all"]["unique_model"][way]
        for key in ("large_errors", "large_errors_above", "small_errors", "small_errors_below"):
            assert sum(c[half]["flagged"][key] for c in found["conditions"].values()) == total[key]
