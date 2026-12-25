"""How far the letters lost lie from the accepted loss, over seven settings."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT), str(PROJECT / "scripts")]

import limit_on_harm as lh  # noqa: E402

DIGESTS = PROJECT / "results" / "digests"
AIMS = ("1%", "2%", "3%")


def test_the_distance_is_the_mean_and_the_largest_gap_whatever_its_sign():
    lost = np.array([[0.012, 0.025], [0.005, 0.010]])  # two settings, 1% and 2% accepted
    of = lh.distances(lost, (0.01, 0.02))
    assert of["mean_distance"] == pytest.approx([0.0035, 0.0075]) and of["largest_distance"] == pytest.approx([0.005, 0.010])


def test_the_ten_spellers_left_out_are_swlda_with_orders_3_and_5_typed_by_split_b():
    """N-gram spellers go decoder by decoder (SWLDA first), order by order (3, 4, 5), amount by amount (five)."""
    from audit_typed import AMOUNTS, GROUPS
    orders, decoders = GROUPS["ngram"][:2]
    assert decoders[0] == "swlda8" and orders == (3, 4, 5) and len(AMOUNTS) == 5
    names = [(d, n, a) for d in decoders for n in orders for a in AMOUNTS]
    assert [names[i] for i in lh.DEVELOPMENT["A"]] == [("swlda8", n, a) for n in (3, 5) for a in AMOUNTS] and list(lh.DEVELOPMENT) == ["A"]


def made_up_letters(shift=0.0):
    """Letters lost per speller in two settings: the forecast and another rule, two accepted losses; the first two spellers of one setting are development spellers."""
    here, there = np.zeros((4, 2)), np.zeros((2, 2))
    return {"one": {"lost": {"audit": here + [0.011, 0.021] + shift, "other": here + [0.02, 0.04], lh.SPELLER_EEG: here + [0.014, 0.024]}, "development": np.array([True, True, False, False])},
            "two": {"lost": {"audit": there + [0.009, 0.019], "other": there + [0.01, 0.01], lh.SPELLER_EEG: there + [0.009, 0.019]}, "development": np.zeros(2, bool)}}


def test_versions_differ_in_the_spellers_or_in_the_calibration_of_the_forecast_only():
    parts = made_up_letters()
    parts["one"]["lost"]["audit"][:2] += 0.01  # the development spellers lose more
    of = lh.by_version(parts)
    assert set(of) == {"all_spellers", "without_development_spellers", "speller_eeg"}
    assert of["all_spellers"]["audit"][0] == pytest.approx([0.016, 0.026]) and of["without_development_spellers"]["audit"][0] == pytest.approx([0.011, 0.021])
    assert of["speller_eeg"]["audit"][0] == pytest.approx([0.014, 0.024]) and of["speller_eeg"]["audit"][1] == pytest.approx([0.009, 0.019])
    for version in of.values():
        assert version["other"] == pytest.approx(np.array([[0.02, 0.04], [0.01, 0.01]])) and lh.SPELLER_EEG not in version


def test_differences_are_taken_within_a_draw():
    """The forecast's distance moves with the draw and the other rule's does not: the interval of the difference is that of the forecast."""
    aims = (0.01, 0.02)
    draws = [lh.by_version(made_up_letters(x)) for x in np.linspace(0, 0.004, 41)]
    of = lh.with_intervals(lh.by_version(made_up_letters()), draws, aims)["all_spellers"]
    assert of["audit"]["mean_distance"]["1%"]["estimate"] == pytest.approx(0.001) and of["other"]["mean_distance"]["1%"]["estimate"] == pytest.approx(0.005)
    d = of["other"]["forecast_minus"]["mean_distance"]["1%"]
    assert d["estimate"] == pytest.approx(-0.004) and d["ci_low"] == pytest.approx(-0.004 + 0.002 * 0.025) and d["ci_high"] == pytest.approx(-0.004 + 0.002 * 0.975)
    every = of["other"]["forecast_minus"]["mean_distance"]["all"]["estimate"]
    assert every == pytest.approx(np.mean([of["other"]["forecast_minus"]["mean_distance"][a]["estimate"] for a in ("1%", "2%")]))
    assert "forecast_minus" not in of["audit"]


def test_the_mean_is_also_taken_over_each_kind_of_setting():
    lost = np.array([[0.012, 0.025], [0.005, 0.010], [0.010, 0.022]])
    of = lh.distances(lost, (0.01, 0.02), {"near": (0, 2), "far": (1,)})
    assert of["mean_distance_near"] == pytest.approx([0.001, 0.0035]) and of["mean_distance_far"] == pytest.approx([0.005, 0.010])
    assert set(lh.distances(lost, (0.01, 0.02))) == {"mean_distance", "largest_distance"}


def test_three_settings_hold_the_text_on_which_the_other_rules_were_learned():
    """Curves and regressions are learned on everyday messages typed with n-grams; the other settings have another text or language models that they never saw."""
    of = {k: [lh.SETTINGS[i] for i in at] for k, at in lh.KIND.items()}
    assert of == {"learned_text": ["first_cohort", "second_cohort", "third_cohort"], "other_text_or_model": ["unseen_models", "names|own_letters", "random|own_letters", "digits|own_letters"]}


def test_the_most_that_one_speller_lost_is_taken_over_all_settings():
    parts = made_up_letters()
    parts["two"]["lost"]["other"][1] = [0.09, 0.03]
    of = lh.most_lost(parts, ("1%", "2%"))
    assert of["other"] == pytest.approx({"1%": 0.09, "2%": 0.04}) and of["audit"] == pytest.approx({"1%": 0.011, "2%": 0.021}) and of[lh.SPELLER_EEG] == pytest.approx({"1%": 0.014, "2%": 0.024})


def test_shared_recordings_are_counted_person_by_person():
    """Person a: both counted letters come from recordings that set the weight. Person b: none does, although a recording of person a has the same number."""
    from types import SimpleNamespace
    cells = SimpleNamespace(rows=np.array([1, 2, 3, 1, 2, 9, 1, 8]), people=np.array(list("aaaaabbb")))
    sets = np.array([[1, 1, 1, 0, 0, 1, 0, 0], [0, 0, 0, 1, 1, 0, 1, 1]], bool)
    assert lh.recordings_shared(cells, sets) == pytest.approx(0.5)
    sets[1] = [0, 0, 1, 1, 0, 0, 1, 1]
    sets[0] = [1, 1, 0, 0, 0, 1, 0, 0]
    assert lh.recordings_shared(cells, sets) == pytest.approx(0.25)


def test_gain_at_an_equal_loss_is_read_where_the_forecast_loses_two_percent():
    """Two spellers, five weights: letters lost and gained grow with the weight; a forecast that expects half of the loss lets more be lost at the same accepted loss, not at an equal loss."""
    harm, gain = np.tile([0.0, 0.01, 0.02, 0.03, 0.04], (2, 1)), np.tile([0.0, 0.02, 0.03, 0.035, 0.036], (2, 1))
    parts = {"typed": [({"harm": harm, "gain": gain, "dial": {"audit": harm, lh.SPELLER_EEG: harm / 2}}, None, None)], "further": [({"harm": harm, "gain": gain, "dial": {"audit": harm}}, None, None)]}
    of = lh.at_equal_loss(parts)
    assert of["typed"]["audit"] == pytest.approx(0.03, abs=1e-9) and of["typed"][lh.SPELLER_EEG] == pytest.approx(0.03, abs=1e-9)
    assert of["further"][lh.SPELLER_EEG] == of["further"]["audit"]


@pytest.fixture(scope="module")
def digest():
    path = DIGESTS / "limit_on_harm_digest.json"
    if not path.exists():
        pytest.skip("the digest is not there")
    return json.loads(path.read_text())


@pytest.fixture(scope="module")
def stored():
    return json.loads((DIGESTS / "audit_weight_digest.json").read_text())["settings"]


def test_letters_lost_are_those_of_the_weight_analysis(digest, stored):
    assert digest["settings"] == list(lh.SETTINGS) and len(lh.SETTINGS) == 7
    for s in lh.SETTINGS:
        for rule in digest["rules"]:
            for aim in AIMS:
                for part in ("estimate", "ci_low", "ci_high"):
                    assert digest["lost"][s][rule][aim][part] == pytest.approx(stored[s][rule]["loss"][aim][part], abs=1e-9), (s, rule, aim, part)


def test_distances_follow_from_the_letters_lost(digest, stored):
    for rule in digest["rules"]:
        lost = np.array([[stored[s][rule]["loss"][aim]["estimate"] for aim in AIMS] for s in lh.SETTINGS])
        of = digest["versions"]["all_spellers"][rule]
        gap = np.abs(lost - [0.01, 0.02, 0.03])
        for i, aim in enumerate(AIMS):
            assert of["mean_distance"][aim]["estimate"] == pytest.approx(gap[:, i].mean(), abs=1e-9)
            assert of["largest_distance"][aim]["estimate"] == pytest.approx(gap[:, i].max(), abs=1e-9)


def test_the_calibration_of_the_forecast_changes_the_forecast_only(digest):
    everybody, other = digest["versions"]["all_spellers"], digest["versions"]["speller_eeg"]
    same_eeg = json.loads((DIGESTS / "same_eeg_digest.json").read_text())["settings"]
    lost = np.array([[same_eeg[s]["speller_eeg"]["loss"][aim]["estimate"] if s in same_eeg else digest["lost"][s]["audit"][aim]["estimate"] for aim in AIMS] for s in lh.SETTINGS])
    for i, aim in enumerate(AIMS):
        assert other["audit"]["mean_distance"][aim]["estimate"] == pytest.approx(np.abs(lost[:, i] - (0.01, 0.02, 0.03)[i]).mean(), abs=1e-6)
    for rule in digest["rules"]:
        if rule != "audit":
            assert other[rule]["mean_distance"] == everybody[rule]["mean_distance"], rule
    assert digest["spellers"]["without_development_spellers"] == {s: n - 10 if s in ("first_cohort", "names|own_letters", "random|own_letters", "digits|own_letters") else n
                                                                  for s, n in digest["spellers"]["all_spellers"].items()}


def test_the_two_kinds_of_setting_make_up_the_mean(digest):
    for version in digest["versions"].values():
        for rule, of in version.items():
            for x in (of, *((of["forecast_minus"],) if rule != "audit" else ())):
                for aim in (*AIMS, "all"):
                    learned, other = (x[f"mean_distance_{k}"][aim]["estimate"] for k in lh.KIND)
                    assert (3 * learned + 4 * other) / 7 == pytest.approx(x["mean_distance"][aim]["estimate"], abs=1e-12), (rule, aim)


def test_the_most_lost_by_one_speller_is_that_of_the_weight_analysis(digest, stored):
    for rule in digest["rules"]:
        for aim in AIMS:
            assert digest["most_lost_by_one_speller"][rule][aim] == pytest.approx(max(stored[s][rule]["worst_loss"][aim] for s in lh.SETTINGS), abs=1e-9), (rule, aim)
    assert digest["most_lost_by_one_speller"][lh.SPELLER_EEG]["2%"] > digest["most_lost_by_one_speller"]["audit"]["2%"]


def test_gain_at_an_equal_loss_with_either_calibration(digest, stored):
    assert set(digest["gain_at_equal_loss"]) == set(lh.SETTINGS)
    for s, of in digest["gain_at_equal_loss"].items():
        assert of["audit"] == pytest.approx(stored[s]["audit"]["gain_at_equal_loss"]["estimate"], abs=1e-9), s
        assert (of[lh.SPELLER_EEG] == of["audit"]) == (s in lh.FURTHER), s


def test_recordings_that_return_are_counted_in_every_setting(digest):
    of = digest["counted_letters_from_recordings_that_set_the_weight"]
    assert set(of) == set(lh.SETTINGS) and all(0 < v <= 1 for v in of.values())


def test_letters_lost_on_other_recordings_follow_the_weight_analysis(digest):
    """With the weight from the half of the messages that sets it, all counted letters give the letters lost above; on other recordings there are fewer letters."""
    for s in ("first_cohort", "unseen_models"):
        of = digest["weights_from_first_letters"][s]
        assert set(of) == {"25", "50", "100", "200", "half"}
        for rule in digest["rules"]:
            assert of["half"]["all_counted"]["lost"][rule] == pytest.approx({aim: digest["lost"][s][rule][aim]["estimate"] for aim in AIMS}, abs=1e-9), (s, rule)
        letters = [of[n]["other_recordings"]["letters"] for n in ("25", "50", "100", "200")]
        assert letters == sorted(letters, reverse=True) and letters[0] < of["25"]["all_counted"]["letters"] and "other_recordings" not in of["half"]
