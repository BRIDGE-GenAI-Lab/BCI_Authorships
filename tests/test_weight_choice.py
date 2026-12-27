"""Which grid weight the forecast's rule takes, on which side of the accepted loss it ends, and letters typed at exactly that weight."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT), str(PROJECT / "scripts")]

import limit_on_harm as lh  # noqa: E402
import weight_choice as wc  # noqa: E402

DIGESTS, STORED = PROJECT / "results" / "digests", PROJECT / "output" / "intermediate"
AIMS = ("1%", "2%", "3%")


def test_sign_and_size():
    of = wc.sign_and_size(np.array([[0.012, 0.018], [0.009, 0.021]]), aims=(0.01, 0.02))
    assert (of["above"], of["of"]) == (2, 4)
    assert [of[k] for k in ("mean_distance", "mean_excess", "largest_excess", "largest_shortfall")] == pytest.approx([0.0015, 0.00075, 0.002, 0.002])


def test_a_rule_that_never_loses_more_has_no_excess():
    of = wc.sign_and_size(np.array([[0.008], [0.01]]), aims=(0.01,))
    assert of["above"] == 0 and of["mean_excess"] == of["largest_excess"] == 0 and of["largest_shortfall"] == pytest.approx(0.002)


def made_up_curves():
    """Three spellers on four weights: the forecast passes 2% between two weights; is above every accepted loss from the start; never comes to 1%."""
    said = np.array([[0.005, 0.015, 0.025, 0.045], [0.035, 0.04, 0.05, 0.06], [0.001, 0.002, 0.003, 0.004]])
    harm = np.array([[0.004, 0.014, 0.027, 0.05], [0.02, 0.03, 0.04, 0.05], [0.001, 0.001, 0.002, 0.006]])
    return {"typed": [({"dial": {"audit": said, lh.SPELLER_EEG: said * 2}, "harm": harm, "gain": 2 * harm}, None, None)],
            "further": [({"dial": {"audit": said}, "harm": harm, "gain": 2 * harm}, None, None)]}


def test_both_readings_of_the_accepted_loss():
    of = wc.both_readings(made_up_curves())["typed"]["audit"]["2%"]
    assert of["reaching"] == pytest.approx({"lost": np.mean([0.027, 0.02, 0.006]), "gained": 2 * np.mean([0.027, 0.02, 0.006])})
    assert of["within"] == pytest.approx({"lost": np.mean([0.014, 0, 0.006]), "gained": 2 * np.mean([0.014, 0, 0.006])})
    assert (of["spellers"], of["none_within"], of["never_reached"]) == (3, 1, 1) and of["largest_change"] == pytest.approx(0.02)


def test_without_a_weight_within_the_loss_the_eeg_stands_alone():
    curves = made_up_curves()
    curves["typed"][0] = ({k: {r: v[1:2] for r, v in x.items()} if k == "dial" else x[1:2] for k, x in curves["typed"][0][0].items()}, None, None)
    for of in wc.both_readings(curves)["typed"]["audit"].values():
        assert of["none_within"] == 1 and of["within"] == {"lost": 0, "gained": 0} and of["reaching"]["lost"] == pytest.approx(0.02)


def test_a_cohort_with_one_eeg_calibration_is_read_with_that_one():
    of = wc.both_readings(made_up_curves())["further"]
    assert of[lh.SPELLER_EEG] == of["audit"]


def test_typed_at_a_typed_weight_equals_the_stored_letters():
    """SWLDA with 3-grams, five amounts of EEG, calibrated in half A: every amount typed at a weight of its own, 0.03 to 0.3, gives the stored letters."""
    path = STORED / "audit_typed_ngram_A.npz"
    if not path.exists():
        pytest.skip("the typed letters are not there")
    of = wc.speller_parts("ngram", "swlda8", "A", ("everyday",))
    with np.load(path) as f:
        stored = f["apply|everyday|rates"][:5, :, wc.COUNTING]
    at = np.array([[0], [2], [3], [4], [5]])
    found = wc.at_chosen_weight(*of["everyday"], of["language"], 3, of["temperatures"][3], wc.WEIGHTS[at])
    there = stored[np.arange(5), at[:, 0]]
    harm, right, alone = (there[..., wc.MEASURES.index(k)] for k in ("harm", "correct", "neural_correct"))
    assert found.shape == (5, 1, there.shape[1], 2)
    np.testing.assert_allclose(found[:, 0], np.stack([harm, right - alone], -1), atol=1e-12)


@pytest.fixture(scope="module")
def digest():
    path = DIGESTS / "weight_choice_digest.json"
    if not path.exists():
        pytest.skip("the digest is not there")
    return json.loads(path.read_text())


def test_reaching_equals_the_letters_lost_of_the_paper(digest):
    stored = json.loads((DIGESTS / "limit_on_harm_digest.json").read_text())
    assert list(digest["both_readings"]) == sorted(lh.SETTINGS)
    for s in lh.SETTINGS:
        for a in AIMS:
            assert digest["both_readings"][s]["audit"][a]["reaching"]["lost"] == pytest.approx(stored["lost"][s]["audit"][a]["estimate"], abs=1e-12)


def test_the_two_readings_differ_by_one_step_and_most_settings_stay_above(digest):
    """At 2% accepted the last weight within the loss changes the letters lost by 0.05 to 0.09 points; six of seven settings lie above 2% with either."""
    of = [digest["both_readings"][s]["audit"]["2%"] for s in lh.SETTINGS]
    gap = np.array([x["reaching"]["lost"] - x["within"]["lost"] for x in of])
    assert (gap > 0.0004).all() and (gap < 0.0009).all()
    for reading in ("reaching", "within"):
        assert sum(x[reading]["lost"] > 0.02 for x in of) == 6
    assert digest["sign_and_size"]["audit"]["above"] == 17 and digest["sign_and_size"]["audit|within"]["above"] == 16


def test_sign_and_size_of_every_rule_with_an_accepted_loss(digest):
    of = digest["sign_and_size"]
    assert set(of) == {*lh.OF, lh.SPELLER_EEG, "audit|within", f"{lh.SPELLER_EEG}|within"}
    assert all(x["of"] == 21 and x["mean_excess"] <= x["mean_distance"] for x in of.values())
    stored = json.loads((DIGESTS / "limit_on_harm_digest.json").read_text())["versions"]
    assert of["audit"]["mean_distance"] == pytest.approx(stored["all_spellers"]["audit"]["mean_distance"]["all"]["estimate"], abs=1e-12)
    assert of[lh.SPELLER_EEG]["mean_distance"] == pytest.approx(stored["speller_eeg"]["audit"]["mean_distance"]["all"]["estimate"], abs=1e-12)


def test_weights_typed_exactly(digest):
    of = digest["exact_weight"]
    assert set(of) == {"first_cohort", "small_models", *(f"{k}|own_letters" for k in ("names", "random", "digits"))}
    for s, rules in of.items():
        assert set(rules) == set(wc.RETYPED)
        for rule, by_aim in rules.items():
            for a in AIMS:
                assert set(by_aim[a]) == {"typed", "interpolated", "largest_change"}
    for s in ("first_cohort", "names|own_letters", "random|own_letters", "digits|own_letters"):
        for a in AIMS:
            assert of[s]["audit"][a]["interpolated"]["lost"] == pytest.approx(digest["both_readings"][s]["audit"][a]["reaching"]["lost"], abs=1e-12)


def test_no_docstring_describes_another_rule():
    for folder in ("scripts", "authorship"):
        for path in sorted((PROJECT / folder).glob("*.py")):
            if not path.name.startswith("._"):
                assert "largest weight up to which" not in " ".join(path.read_text(encoding="utf-8").split()), path.name
