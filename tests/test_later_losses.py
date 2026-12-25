"""Which spellers lose the most letters once the language model reads the wrong context, and which measure told so beforehand."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT = Path(__file__).resolve().parents[1]
for entry in (PROJECT, PROJECT / "scripts"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

import later_losses as later  # noqa: E402
from source_ledger import FEWEST, accuracy_bands  # noqa: E402

DIGESTS = PROJECT / "results" / "digests"
DIGEST = DIGESTS / "later_losses_digest.json"
MEASURES = ("ncf", "disagreement", "neural_confidence", "posterior_entropy", "three_measures", "model_bits", "accuracy", "eeg_accuracy")
COUNTS = ("per_letter", "per_correct_choice", "equal_accuracy", "newly_lost", "output_lost")


@pytest.fixture(scope="module")
def digest():
    return json.loads(DIGEST.read_text())


def _stored(name):
    return json.loads((DIGESTS / name).read_text())


def test_a_letter_is_lost_when_the_exchange_takes_its_right_choice_away():
    """The target is the first symbol. Letters: EEG and output right, only the EEG right, only the output right, both wrong. The first
    exchanged context speaks for the other symbol, the second for the target."""
    neural, prior = np.array([[0.6, 0.4], [0.6, 0.4], [0.4, 0.6], [0.4, 0.6]]), np.array([[0.5, 0.5], [0.1, 0.9], [0.9, 0.1], [0.1, 0.9]])
    others = np.stack([np.tile([0.1, 0.9], (4, 1)), np.tile([0.9, 0.1], (4, 1))])
    eeg_right, newly, output_right = later.letters_lost(neural, prior, others, np.zeros(4, int))
    assert eeg_right.tolist() == [0.5, 0.5, 0, 0] and newly.tolist() == [0.5, 0, 0, 0] and output_right.tolist() == [0.5, 0, 0.5, 0]


def test_ranks_inside_bands_equal_the_slow_way():
    rng = np.random.default_rng(3)
    accuracy, lost = np.round(rng.uniform(0.4, 0.6, 180), 3), np.round(rng.uniform(0, 0.2, 180), 2)  # many ties
    values = np.stack([np.round(rng.normal(size=180) + 8 * lost, 1), rng.uniform(size=180)])
    fast = later.band_ranks(accuracy, values, lost)
    for one, found in zip(values, fast):
        slow = [b["rank_with_loss"] for b in accuracy_bands(accuracy, one, lost) if b["spellers"] >= FEWEST]
        assert len(slow) == len(found) > 50
        assert np.allclose(slow, found)


def test_a_measure_that_does_not_vary_ranks_nothing():
    rng = np.random.default_rng(4)
    accuracy, lost = rng.uniform(0.50, 0.52, 40), rng.uniform(0, 0.2, 40)
    assert np.all(later.band_ranks(accuracy, np.stack([np.ones(40)]), lost) == 0)
    assert np.all(later.band_ranks(accuracy, np.stack([lost]), np.zeros(40)) == 0)


def test_the_ranks_are_those_of_the_stored_analyses(digest):
    foretold = _stored("information_account_digest.json")["foretelling"]
    alike = _stored("source_ledger_digest.json")["equal_accuracy"]
    name = {"ncf": "ncf_share", "disagreement": "disagreement", "neural_confidence": "neural_confidence", "posterior_entropy": "posterior_entropy", "model_bits": "model_bits"}
    for split, way in (("A", "B_to_A"), ("B", "A_to_B")):
        groups = digest["read_in"][split]
        for ours, theirs in name.items():
            sign = -1 if ours == "neural_confidence" else 1
            assert groups["all_models"]["per_letter"][ours]["rank"]["estimate"] == pytest.approx(sign * foretold[way]["measures"][theirs]["rank"], abs=1e-9)
        for group, block in (("all_models", alike[split]["without_target"]), ("neural_models", alike[split]["without_target"]["neural_language_models_only"])):
            assert groups[group]["equal_accuracy"]["ncf"]["rank"]["estimate"] == pytest.approx(block["median_rank_with_loss"], abs=1e-9)
            assert groups[group]["equal_accuracy"]["bands"] == block["bands"]


def test_every_difference_is_ncf_minus_the_measure(digest):
    for split in digest["read_in"].values():
        for group in ("all_models", "neural_models"):
            for count in COUNTS:
                of = split[group][count]
                assert set(of) - {"bands"} == set(MEASURES)
                for measure in MEASURES[1:]:
                    assert of[measure]["ncf_minus"]["estimate"] == pytest.approx(of["ncf"]["rank"]["estimate"] - of[measure]["rank"]["estimate"], abs=1e-12)
                    for value in of[measure].values():
                        assert value["ci_low"] <= value["ci_high"] and all(np.isfinite(list(value.values())))
                assert "ncf_minus" not in of["ncf"]


def test_what_the_text_says_about_the_ranking(digest):
    """Over all language models NCF leads every simpler measure however the losses are counted. Among the neural ones its lead over
    disagreement is small when losses are counted per letter and gone when they are counted per correct EEG choice."""
    for split in "AB":
        every, neural = (digest["read_in"][split][g] for g in ("all_models", "neural_models"))
        for count in ("per_letter", "per_correct_choice"):
            assert all(every[count][m]["ncf_minus"]["ci_low"] > 0 for m in ("disagreement", "neural_confidence", "posterior_entropy"))
        assert 0 < neural["per_letter"]["disagreement"]["ncf_minus"]["ci_low"] < neural["per_letter"]["disagreement"]["ncf_minus"]["estimate"] < 0.1
        assert neural["per_correct_choice"]["disagreement"]["ncf_minus"]["ci_low"] < 0 < neural["per_correct_choice"]["disagreement"]["ncf_minus"]["ci_high"]


def test_ncf_leads_the_simpler_measures_when_only_letters_right_before_the_exchange_count(digest):
    """A third of the letters lost were wrong in the output before the exchange already. Without them, and with every letter that the output had
    right, NCF leads disagreement, confidence and entropy in both splits, with neural language models alone too."""
    for split in digest["read_in"].values():
        lost = {k: v["mean"] for k, v in split["lost"].items()}
        assert 0.6 < lost["newly_lost"] / lost["per_letter"] < 0.75 and lost["per_letter"] < lost["output_lost"]
        for group in ("all_models", "neural_models"):
            for count in ("newly_lost", "output_lost"):
                assert all(split[group][count][m]["ncf_minus"]["ci_low"] > 0 for m in ("disagreement", "neural_confidence", "posterior_entropy"))


def test_the_digest_comes_from_committed_code_and_the_usual_draws(digest):
    assert digest["code_dirty"] is False
    assert (digest["replicates"], digest["seed"]) == (2000, 20260726)
    assert digest["spellers"] == 720 and digest["participants"] == {"A": 24, "B": 23}
    assert digest["neural_spellers"] == 630
