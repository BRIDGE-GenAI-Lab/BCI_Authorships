"""NCF read in bits and in letters against ablation in the same unit."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT = Path(__file__).resolve().parents[1]
for entry in (PROJECT, PROJECT / "scripts"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

import ncf_in_letters as script  # noqa: E402
from authorship import audit, audit_text  # noqa: E402

DIGESTS = PROJECT / "results" / "digests"
DIGEST = DIGESTS / "ncf_in_letters_digest.json"
COPY, TYPED = ("right_context", "wrong_context"), ("everyday", "names", "random", "digits")


@pytest.fixture(scope="module")
def digest():
    return json.loads(DIGEST.read_text())


def _stored(name):
    return json.loads((DIGESTS / name).read_text())


@pytest.fixture(scope="module")
def text():
    """Seven messages of different lengths: EEG posteriors, base-2 logarithms of the priors, output and reading order."""
    rng = np.random.default_rng(5)
    ends = np.cumsum([9, 4, 17, 1, 12, 9, 6])
    messages = [np.arange(b - n, b) for b, n in zip(ends, np.diff([0, *ends]))]
    q, p = (rng.dirichlet(np.full(36, 0.2), ends[-1]) + 1e-6 for _ in range(2))
    q, p = q / q.sum(1, keepdims=True), p / p.sum(1, keepdims=True)
    return messages, q, np.log2(p), (q * p).argmax(1)


@pytest.mark.parametrize("trust", [0, 3, audit.FACE_VALUE, len(audit.GRID) - 1])
def test_the_trusted_prior_is_that_of_the_forecast(text, trust):
    _, _, log_prior, _ = text
    exponent, share = audit.GRID[trust]
    expected = np.full(log_prior.shape, 1 / 36) if trust == 0 else share * audit.powered(log_prior)[:, audit.EXPONENTS.index(exponent)] + (1 - share) / 36
    assert np.allclose(script.trusted_prior(log_prior, trust), expected)


@pytest.mark.parametrize("fit", [(audit.FACE_VALUE, 17, 2), (30, 0, 4), (64, 8, 0)])
def test_the_chances_in_a_text_are_those_of_the_forecast(text, fit):
    """Also with the language model's own choice in place of the EEG's, which is how the neural part is read."""
    messages, q, log_prior, output = text
    order, letter = audit_text.order_of(messages), np.arange(len(q))
    g = script.chances_in_text(q, log_prior, output, order, fit)
    assert np.allclose(g.sum(1), 1)
    for own in (q.argmax(1), log_prior.argmax(1)):
        table = audit_text.tables(audit_text.letters_of(q, audit.powered(log_prior), output, own), 36, order)
        _, gained, lost = audit_text.followed(table, *fit, changes=True)
        assert np.allclose((g[letter, output] - g[letter, own])[order.letters], (gained - lost)[:, 0], atol=1e-5)


def test_the_scores_in_bits_are_not_cut_at_a_floor():
    """A letter that the language model all but excludes costs all of its bits."""
    q, log_prior = np.array([[0.5, 0.5]]), np.array([[-60.0, 0.0]])
    fused, of = script.scores(q, log_prior - np.log2(np.exp2(log_prior).sum()))
    both, eeg, _ = of["bits"]
    assert both[0, 0] - eeg[0, 0] == pytest.approx(-59, abs=1e-6) and fused[0, 1] == pytest.approx(1)


def test_the_letters_are_those_of_the_stored_forecasts(digest):
    for name in COPY + TYPED:
        assert digest["settings"][name]["largest_difference_from_the_stored_forecast"] < 2e-4


def test_the_net_losses_are_the_published_ones(digest):
    archive, typed = _stored("audit_archive_digest.json")["full_weight"], _stored("audit_typed_digest.json")["full_weight"]
    places = {"right_context": archive["other_people"], "wrong_context": archive["wrong_context"], "everyday": typed["other_people"]["averages"],
              **{k: typed[f"{k}|ngram"]["averages"] for k in TYPED[1:]}}
    for name, of in places.items():
        for ours, theirs in (("letters_forecast", "audit"), ("letters_speller_eeg", "audit_speller_eeg")):
            assert digest["settings"][name]["took_away"][ours] == of["net"]["readings"][theirs]["net_losses"], (name, ours)


def test_the_named_speller_is_the_published_one(digest):
    published = _stored("hidden_message_digest.json")["first_cohort"]["swlda8"]
    for kind in TYPED:
        of, bits = digest["one_speller"][kind], published[kind]["bits"]["usual_fusion"]
        assert (of["participants"], of["letters_typed"]) == (published[kind]["people"], published[kind]["letters"])
        assert of["bits"]["output"]["fraction"]["estimate"] == pytest.approx(bits["share"]["estimate"], abs=1e-4)
        assert of["bits"]["known"]["fraction"]["estimate"] == pytest.approx(bits["share_with_true_text"]["estimate"], abs=1e-4)
        gained = [published[kind]["outcomes"][way]["letters"]["estimate"] for way in ("usual_fusion", "eeg_alone")]
        assert 100 * of["letters"]["known"]["model"]["estimate"] == pytest.approx(gained[0] - gained[1], abs=1e-3)


def test_the_named_speller_is_given_by_split_too(digest):
    """The form of the forecast was worked out on ten spellers of split B, this one among them; split A had no part in it."""
    for kind in TYPED:
        of = digest["one_speller"][kind]
        assert set(of["by_split"]) == {"A", "B"} and sum(x["participants"] for x in of["by_split"].values()) == of["participants"]
        for unit in script.UNITS:
            for chance in script.CHANCES:
                whole, halves = of[unit][chance], [of["by_split"][h] for h in "AB"]
                for part in script.PARTS:  # every participant counts the same
                    assert sum(x["participants"] * x[unit][chance][part]["estimate"] for x in halves) == pytest.approx(of["participants"] * whole[part]["estimate"], abs=1e-9)
                assert all(x[unit][chance]["fraction"]["ci_low"] <= x[unit][chance]["fraction"]["ci_high"] for x in halves)
    first = digest["one_speller"]["everyday"]["by_split"]["A"]
    assert first["letters"]["forecast"]["fraction"]["estimate"] < 0 and first["letters"]["known"]["fraction"]["estimate"] < 0 < first["bits"]["output"]["fraction"]["estimate"]


def test_every_loss_is_reported_with_its_false_alarms(digest):
    for name in COPY + TYPED:
        of = digest["settings"][name]
        assert set(of["took_away"]) == set(script.READINGS)
        for found in of["took_away"].values():
            assert found["found"] <= found["counted"] and found["called_wrongly"] <= found["spellers"] - found["counted"]
            assert found["spellers"] == 2 * of["spellers"]


def test_the_outputs_own_chances_show_no_loss_in_either_unit(digest):
    for name in COPY + TYPED:
        for unit in script.UNITS:
            found = digest["settings"][name]["took_away"][f"{unit}_output"]
            assert found["found"] == found["called_wrongly"] == 0


def test_what_the_text_says_about_the_unit_of_letters(digest):
    """For the 5-gram in everyday messages NCF in bits has the wrong sign and NCF in letters the right one."""
    of = digest["one_speller"]["everyday"]
    assert of["bits"]["output"]["model"]["ci_low"] > 0 > of["bits"]["known"]["model"]["ci_high"]
    assert of["letters"]["forecast"]["model"]["estimate"] < 0 and of["letters"]["known"]["model"]["ci_high"] < 0
    everyday = digest["settings"]["everyday"]["read_in"]
    for of in everyday.values():
        assert of["letters_forecast"]["fraction"]["median_error"] < of["bits_forecast"]["fraction"]["median_error"] < of["bits_output"]["fraction"]["median_error"]


def test_the_digest_comes_from_committed_code_and_the_usual_draws(digest):
    assert digest["code_dirty"] is False
    assert (digest["replicates"], digest["seed"], digest["exchanges"]) == (2000, 20260726, 20)
    assert digest["settings"]["wrong_context"]["spellers"] == 720 and digest["settings"]["everyday"]["spellers"] == 90
