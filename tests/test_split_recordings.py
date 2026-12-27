"""The weight rule when no recording serves both the letters that set the weight and those that count."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT), str(PROJECT / "scripts")]

import split_recordings as sr  # noqa: E402
from authorship.message_cells import STORED  # noqa: E402

DIGESTS, AIMS = PROJECT / "results" / "digests", ("1%", "2%", "3%")
needs_letters = pytest.mark.skipif(not STORED.exists(), reason="the letters of the simulated messages are not there")


def test_a_speller_s_loss_is_the_mean_of_both_directions():
    """Two halves with two and one spellers; in the second direction everybody loses 0.02 more."""
    lost = [np.array([[0.01, 0.02], [0.03, 0.04]]), np.array([[0.05, 0.06]])]
    parts = [np.stack([x + 0.02 * d, 2 * x]) for x in lost for d in (0, 1)]
    of = sr.both_directions(parts)
    assert of.shape == (2, 3, 2)
    np.testing.assert_allclose(of[0], [[0.02, 0.03], [0.04, 0.05], [0.06, 0.07]])
    np.testing.assert_allclose(of[1], 2 * np.concatenate(lost))


@needs_letters
@pytest.mark.parametrize("group", ["ngram", "low"])
def test_letters_that_set_and_that_count_share_no_recording(group):
    first, second = (sr.divided(group, d) for d in sr.DIRECTIONS)
    for cells, sets in (first, second):
        assert (sets.sum(0) == 1).all()  # every letter either sets the weight or counts
        assert not set(cells.rows[sets[0]]) & set(cells.rows[sets[1]])
    assert not set(first[0].rows[first[1][0]]) & set(second[0].rows[second[1][0]])  # the halves change places
    assert (first[0].targets == second[0].targets).all() and (first[1] == second[1]).all()


@needs_letters
def test_with_the_letters_of_the_main_analysis_the_forecast_is_the_stored_one():
    """SWLDA with 3-grams and five amounts of EEG at weight 0.3, calibrated in half A: letters typed and both forecasts."""
    from audit_typed import SETTING
    from share_level import PASSES, WEIGHTS, letter_sets
    folder = PROJECT / "output" / "intermediate"
    if not (folder / "same_eeg_ngram_A.npz").exists():
        pytest.skip("the typed letters are not there")
    cells = sr.stored_cells("everyday", PASSES, sr.selections("swlda8"))
    sets = letter_sets(cells, np.random.default_rng(sr.SEED))[:2]
    found = sr.forecasts("ngram", "swlda8", "A", cells, sets, models=(3,), weights=WEIGHTS[[5]])
    with np.load(folder / "audit_typed_ngram_A.npz") as main, np.load(folder / "same_eeg_ngram_A.npz") as other:
        at = list(main["apply|everyday|read_sets"]).index(SETTING)
        np.testing.assert_allclose(found["rates"], main["apply|everyday|rates"][:5, 5:6, :2], atol=1e-12)
        np.testing.assert_allclose(found["audit"], main["apply|everyday|follows"][:5, 5:6, at, 0], atol=1e-6)
        np.testing.assert_allclose(found["audit_speller_eeg"], other["apply|everyday|follows"][:5, 5:6], atol=1e-6)


@pytest.fixture(scope="module")
def digest():
    path = DIGESTS / "split_recordings_digest.json"
    if not path.exists():
        pytest.skip("the digest is not there")
    return json.loads(path.read_text())


def test_digest(digest):
    assert digest["people"] == 47 and sum(digest["letters"][k] for k in ("setting", "counting")) == 41714
    assert digest["recordings"] == {"least": 4, "median": 84, "most": 154}
    assert digest["shared_recordings"]["divided"] == {"ngram": 0, "low": 0} and min(digest["shared_recordings"]["main"].values()) > 0.9
    assert digest["letters"]["same_symbol"]["divided"] < digest["letters"]["same_symbol"]["main"]
    assert digest["spellers"] == {"ngram": 180, "low": 40}
    for what in ("lost", "gained", "lost_minus_main", "gained_minus_main"):
        for group in ("ngram", "low"):
            assert set(digest[what][group]) == set(sr.RULES) and len(sr.RULES) == 8
            assert all(set(of) == set(AIMS) and all(x["ci_low"] <= x["estimate"] <= x["ci_high"] for x in of.values()) for of in digest[what][group].values())
    for key in ("sign_and_size", "sign_and_size_main"):
        assert set(digest[key]) >= set(sr.RULES) and all(x["of"] == 6 for x in digest[key].values())
    assert set(digest["both_readings"]) == set(digest["exact_weight"]) == set(digest["most_lost_by_one_speller"]) == {"ngram", "low"}


def test_the_same_spellers_in_the_main_analysis_are_those_of_the_paper(digest):
    stored = json.loads((DIGESTS / "limit_on_harm_digest.json").read_text())["lost"]["first_cohort"]
    for rule in sr.RULES:
        if rule != "audit_speller_eeg":
            for a in AIMS:
                for part in ("estimate", "ci_low", "ci_high"):
                    assert digest["same_spellers_main"]["ngram"][rule][a]["lost"][part] == pytest.approx(stored[rule][a][part], abs=1e-9)
